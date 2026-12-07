import os, pickle
import numpy as np, pandas as pd
from common import FEATURES

df = pd.read_csv(os.environ["QEI_TEST_CSV"])
X = df[FEATURES]
with open(os.path.join(os.environ["QEI_MODEL_DIR"], "model.pkl"), "rb") as f:
    models = pickle.load(f)
pk = np.mean([m.predict(X) for m in models["k"]], axis=0)
pl = np.mean([m.predict(X) for m in models["log"]], axis=0)
pred = 0.5 * np.maximum(0.0, pk) + 0.5 * 10.0 ** np.clip(pl, -3, 3)     # 50/50 blend in kelvin, never below 0 K
pd.DataFrame({"row_id": df["row_id"], "pred": np.maximum(0.0, pred)}).to_csv(os.environ["QEI_PRED_CSV"], index=False)
