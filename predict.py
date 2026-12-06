#!/usr/bin/env python3
"""Baseline for the QE_interface ML Challenge open Tc tracks (kelvin round, random split).

Method: histogram gradient boosting on the 30 per-entry features of the ML board bundle.
Two models per fold, averaged in kelvin space (50/50):
  (a) trained directly on Tc in kelvin (squared loss; entries below 0.1 K are set to the 0.1 K floor),
  (b) trained on log10 Tc and exponentiated.
Out-of-fold only: for every repeat and fold, train on the other four folds of that repeat, predict the held-out ids.
Each entry's value is the mean of its two held-out predictions, clamped to 0 K or above.

Inputs you supply (none are included in this repository):
  --bundle DIR    folder with entries.csv and features.csv from the ML board bundle
  --inputs FILE   the round's GET .../rounds/<id>/inputs JSON (ids + folds); or set QEI_URL, QEI_KEY and --round to fetch it
Output: submission.json in the qei-ml-submission/1 format (dry-run it before sending a scored one).
"""
import argparse, json, os, subprocess, sys, urllib.request
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

SEEDS = (0, 1, 2, 3, 4)
PARAMS = dict(max_iter=400, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.0)


def load_inputs(a):
    if a.inputs:
        return json.load(open(a.inputs))
    req = urllib.request.Request(f"{os.environ['QEI_URL']}/api/v1/ml/challenge/rounds/{a.round}/inputs",
                                 headers={"Authorization": f"Bearer {os.environ['QEI_KEY']}"})
    return json.load(urllib.request.urlopen(req))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--inputs")
    ap.add_argument("--round", default="tc-k-random-1")
    ap.add_argument("--out", default="submission.json")
    ap.add_argument("--commit", default="")
    ap.add_argument("--code-url", default="https://github.com/faridf/qe-interface-challenge-baseline")
    ap.add_argument("--cv-report", default="")
    a = ap.parse_args()

    inp = load_inputs(a)
    ids, folds = inp["ids"], inp["folds"]
    e = pd.read_csv(os.path.join(a.bundle, "entries.csv")).set_index("entry_id")
    x = pd.read_csv(os.path.join(a.bundle, "features.csv")).set_index("entry_id")
    feat = [c for c in x.columns if c != "formula"]
    X = x.loc[ids, feat]
    floor = e.loc[ids, "tc_at_floor"].values == 1
    tc_k = np.where(floor, 0.1, 10.0 ** e.loc[ids, "y_log10_tc"].values)       # the board's kelvin labels
    ylog = np.log10(np.maximum(tc_k, 0.1))
    pos = {i: n for n, i in enumerate(ids)}

    pk = {i: [] for i in ids}; pl = {i: [] for i in ids}
    for rep, by_fold in folds.items():
        for f, test in by_fold.items():
            te = np.array([pos[i] for i in test])
            tr = np.array([pos[i] for g, mem in by_fold.items() if g != f for i in mem])
            ak = np.mean([HGB(random_state=s, **PARAMS).fit(X.iloc[tr], tc_k[tr]).predict(X.iloc[te]) for s in SEEDS], 0)
            al = np.mean([HGB(random_state=s, **PARAMS).fit(X.iloc[tr], ylog[tr]).predict(X.iloc[te]) for s in SEEDS], 0)
            for j, i in enumerate(test):
                pk[i].append(max(0.0, float(ak[j]))); pl[i].append(float(10.0 ** np.clip(al[j], -3, 3)))
    val = {i: max(0.0, 0.5 * np.mean(pk[i]) + 0.5 * np.mean(pl[i])) for i in ids}

    if a.cv_report:   # local self-check against the board labels (uncensored entries only), same R2(K) definition as the board
        y = tc_k[~floor]; p = np.array([val[i] for i in ids])[~floor]
        r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        json.dump({"r2_k_uncensored": r2, "rmse_k": float(np.sqrt(((y - p) ** 2).mean())), "mae_k": float(np.abs(y - p).mean()), "n": int(len(y))}, open(a.cv_report, "w"), indent=1)
        print("local out-of-fold R2 (K), uncensored:", round(r2, 4))

    sub = {"schema": "qei-ml-submission/1", "round_id": a.round, "target": "tc", "unit": "K",
           "predictions": [{"id": i, "value": round(float(val[i]), 4)} for i in ids],
           "model_card": {
               "name": "HGB-K+log-blend", "team": "Farid Fattahpour (AI-assisted)",
               "summary": "Histogram gradient boosting on the 30 public per-entry features of the board bundle. Two models per fold, one trained on Tc in kelvin and one on log10 Tc, averaged 50/50 in kelvin. Out-of-fold on the round's own folds, 5 seeds, mean of the two repeats, clamped at 0 K.",
               "model_class": "tabular", "inputs_used": ["structure", "pressure", "composition", "DOS summary"],
               "training_data": {"description": "ML board bundle only (entries, features) and the round's folds; no outside data, no pretrained models", "outside_data": False, "overlap_rule": "n/a"},
               "settings": {**PARAMS, "blend": "0.5 kelvin + 0.5 exp(log)", "censored": "trained at the 0.1 K floor"},
               "seeds": list(SEEDS), "training_scale": "kelvin",
               "ai_assistance": "Grok Bot (an AI agent) wrote and ran the code and prepared the submission for the lab owner, who reviewed the plan.",
               "known_limits": "Squared loss in kelvin favours high-Tc entries; weak below 10 K and on entries below 0.1 K; underpredicts the highest Tc; random split scores overstate performance on new chemistry."},
           "reproduce": {"code_url": a.code_url, "predict_command": "python predict.py --bundle <bundle dir> --inputs <round inputs json>"}}
    if a.commit:
        sub["reproduce"]["commit"] = a.commit
    json.dump(sub, open(a.out, "w"))
    print("wrote", a.out, len(sub["predictions"]), "predictions")


if __name__ == "__main__":
    main()
