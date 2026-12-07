import os, pickle
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from common import FEATURES, PARAMS, FLOOR_K, seeds

df = pd.read_csv(os.environ["QEI_TRAIN_CSV"])            # rows in the order given; never re-sorted
X = df[FEATURES]
y = df["y"].to_numpy(dtype=float)                        # label in the round's unit (K)
assert os.environ.get("QEI_TARGET_UNIT", "K") == "K"
yk = np.where(df["y_censored"].to_numpy() == 1, FLOOR_K, np.maximum(y, FLOOR_K))   # censored entries at the 0.1 K floor
ylog = np.log10(yk)
models = {"k": [], "log": []}
for s in seeds():
    models["k"].append(HGB(random_state=s, **PARAMS).fit(X, yk))
    models["log"].append(HGB(random_state=s, **PARAMS).fit(X, ylog))
with open(os.path.join(os.environ["QEI_MODEL_DIR"], "model.pkl"), "wb") as f:
    pickle.dump(models, f)
