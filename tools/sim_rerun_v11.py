"""Fold-by-fold run of bundle_v11 under the pinned venv, simulating the sandbox run contract; writes per-fold preds and the averaged vector.
usage: sim_rerun_v11.py OUTDIR   (run twice into different OUTDIRs and compare)"""
import json, os, subprocess, sys, tempfile, shutil, numpy as np, pandas as pd
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
PY = "/workspace/qe/mlboard/venv_img/bin/python"; B = "/workspace/qe/mlboard/bundle_v11"
inp = json.load(open("/workspace/qe/mlpdf/live3/inputs_k.json")); ids, folds = inp["ids"], inp["folds"]
repro = json.load(open("/workspace/qe/mlpdf/live5/repro.json")); order = repro["canonical_train_order"]; cols = repro["input_columns"]
e = pd.read_csv("/workspace/qe/mlboard/challenge_model/bundle/entries.csv").set_index("entry_id")
x = pd.read_csv("/workspace/qe/mlboard/challenge_model/bundle/features.csv").set_index("entry_id")
d = pd.concat([e.loc[ids, ["formula", "pressure_gpa", "space_group", "chemical_system", "family"]], x.loc[ids].drop(columns=["formula"])], axis=1)[cols]
fl = e.loc[ids, "tc_at_floor"].values == 1
d["y"] = np.where(fl, 0.1, 10.0 ** e.loc[ids, "y_log10_tc"].values); d["y_censored"] = fl.astype(int)
seeds = [0, 1]; rng = np.random.default_rng(0)
per = {"0": {}, "1": {}}
for rep in ("0", "1"):
    for f, test in folds[rep].items():
        tr_ids = [i for g, m in folds[rep].items() if g != f for i in m]
        tr = d.loc[tr_ids].sort_values(order, kind="mergesort", na_position="first").reset_index()
        te = d.loc[test].drop(columns=["y", "y_censored"]).sample(frac=1, random_state=int(rng.integers(1e9))).reset_index()
        tmp = tempfile.mkdtemp(); [os.makedirs(f"{tmp}/{s}") for s in ("in", "model", "out", "tmp")]
        t2 = tr.drop(columns=["entry_id"]); t2.insert(0, "row_id", [f"t{n+1:05d}" for n in range(len(tr))]); t2.to_csv(tmp + "/in/train.csv", index=False)
        s2 = te.drop(columns=["entry_id"]); s2.insert(0, "row_id", [f"r{n+1:05d}" for n in range(len(te))]); s2.to_csv(tmp + "/in/test.csv", index=False)
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": tmp + "/tmp", "TMPDIR": tmp + "/tmp", "PYTHONPATH": B, "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "4",
               "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4", "QEI_FOLD_SEED": str(seeds[int(rep)]), "QEI_TARGET_UNIT": "K", "QEI_MODEL_DIR": tmp + "/model"}
        subprocess.run([PY, "-s", B + "/train.py"], env={**env, "QEI_TRAIN_CSV": tmp + "/in/train.csv"}, check=True, cwd="/tmp")
        subprocess.run([PY, "-s", B + "/predict.py"], env={**env, "QEI_TEST_CSV": tmp + "/in/test.csv", "QEI_PRED_CSV": tmp + "/out/preds.csv"}, check=True, cwd="/tmp")
        raw = open(tmp + "/out/preds.csv").read(); assert raw.split("\n")[0] == "row_id,pred"
        p = pd.read_csv(tmp + "/out/preds.csv"); assert len(p) == len(te) and np.isfinite(p.pred).all() and set(p.row_id) == set(s2.row_id)
        mp = dict(zip(s2.row_id, te.entry_id)); per[rep][f] = {mp[r]: float(v) for r, v in zip(p.row_id, p.pred)}
        shutil.rmtree(tmp); print("rep", rep, "fold", f, "done", flush=True)
val = {i: (per["0"][f0][i] + per["1"][f1][i]) / 2.0 for f0 in per["0"] for i in per["0"][f0] for f1 in per["1"] if i in per["1"][f1]}
assert set(val) == set(ids)
json.dump({"ids": ids, "values": [val[i] for i in ids], "per_fold": per}, open(OUT + "/preds.json", "w"))
K = np.where(fl, 0.1, 10.0 ** e.loc[ids, "y_log10_tc"].values); p = np.array([val[i] for i in ids]); u = ~fl
r2 = lambda a, b: 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()
dp = (e.loc[ids, "label_source"] == "DFT_primary").values
print("local OOF R2(K) all %.5f dft %.5f  RMSE %.3f MAE %.3f" % (r2(K[u], p[u]), r2(K[u & dp], p[u & dp]), np.sqrt(((K[u] - p[u]) ** 2).mean()), np.abs(K[u] - p[u]).mean()))
