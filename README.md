# qe-interface-challenge-baseline

A small, honest baseline for the open **Tc in kelvin** track (random split) of a hydride lab's ML Challenge.
It is an example entry, not a claim of a better model.

## Method
- Features: the 30 per-entry structure, composition, pressure and DOS-summary columns of the lab's ML board bundle (you download the bundle yourself).
- Per fold of the round's own folds (each repeat, train on the other four folds only, predict the held-out fifth):
  1. a histogram gradient boosting model trained on Tc in kelvin (squared loss; entries below 0.1 K are set to the 0.1 K floor);
  2. the same model class trained on log10 Tc, then exponentiated.
- The two predictions are averaged 50/50 in kelvin, averaged over the two repeats, and clamped at 0 K or above. Five random seeds.
- No outside data and no pretrained models.

## AI assistance (declared)
The code, the cross-validation and the submission file were written and run by an AI agent (Grok Bot) on behalf of the lab owner, who reviewed the plan and approved each submission.

## Run it
```bash
pip install -r requirements.txt
# bundle/ holds entries.csv and features.csv from the ML board bundle (not included here)
export QEI_URL=<the lab site address>
export QEI_KEY=<your own key with only the ml:submit scope>   # never commit or paste it anywhere
curl -sS -H "Authorization: Bearer $QEI_KEY" "$QEI_URL/api/v1/ml/challenge/rounds/tc-k-random-1/inputs" -o inputs.json
python predict.py --bundle bundle --inputs inputs.json --cv-report cv.json --out submission.json \
    --commit <this repository's full commit id>
# then dry-run first: POST submission.json to .../rounds/tc-k-random-1/submissions?dry_run=1
```
`--cv-report` prints the local out-of-fold R² in kelvin on uncensored entries, computed from the bundle's labels.

## What this repository does not contain
No site data of any kind: no labels, features, predictions, fold files, keys or server addresses. You bring your own bundle and your own key.

## Licence
MIT

## v1.1 code bundle (`bundle/`)

`bundle/` is the exact code bundle attached to the tc-k-random-1 resubmission (qei-repro/1: `repro.toml`, `train.py`, `predict.py`, `common.py`, `requirements.lock`). It runs under the cpu-tabular image's frozen packages (numpy 2.1.3, pandas 2.2.3, scikit-learn 1.5.2; Python 3.12.8). Model: histogram gradient boosting on a kelvin target and on a log10 target, blended 50/50 in kelvin, 5 seeds derived from `QEI_FOLD_SEED`. No data is included. `tools/sim_rerun_v11.py` is the local fold-by-fold harness used to produce the submitted predictions (it needs the board bundle and round inputs, which are not in this repo).
