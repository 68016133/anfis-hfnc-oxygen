"""Baseline comparison on the estimation task.

The manuscript states that "simpler baselines (linear regression, random forest,
small MLP) would likely match ANFIS on the present synthetic data". That was an
expectation, not a measurement. This script measures it, so the claim in the
Discussion can be replaced by a number either way.

Identical protocol to retrain_mimic.py: same dataset, same seeded 70/15/15
split, same held-out test set, so the ANFIS numbers already reported are
directly comparable and are re-evaluated here from their checkpoints rather
than copied.

    python baselines.py
"""
import json
import pathlib
import time
import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from anfis_model import MyANFIS

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent / "mimic_kde_dataset_100000.csv"
OUT = ROOT / "baselines"
OUT.mkdir(exist_ok=True)
SEED = 42

rng = np.random.default_rng(SEED)
raw = np.genfromtxt(DATA, delimiter=",", names=True)
X = np.column_stack([raw["SpO2"], raw["RR"]]).astype(np.float32)
Y = {"flow": raw["Flow"].astype(np.float32), "fio2": raw["FiO2"].astype(np.float32)}
n = len(X)
perm = rng.permutation(n)
ntr, nva = int(0.70 * n), int(0.15 * n)
itr, iva, ite = perm[:ntr], perm[ntr:ntr + nva], perm[ntr + nva:]
print(f"{DATA.name}: {n} rows -> train {len(itr)} / val {len(iva)} / test {len(ite)}")


def metrics(pred, true):
    err = pred - true
    return {"rmse": float(np.sqrt((err ** 2).mean())),
            "mae": float(np.abs(err).mean()),
            "r2": 1.0 - float((err ** 2).sum()) /
                  float(((true - true.mean()) ** 2).sum())}


def anfis_pred(target):
    m = MyANFIS()
    m.load_state_dict(torch.load(ROOT / "retrained" / f"anfis_{target}_n70000.pt",
                                 map_location="cpu"))
    m.eval()
    with torch.no_grad():
        return m(torch.tensor(X[ite])).squeeze(1).numpy()


results = {}
for target in ("flow", "fio2"):
    ytr, yte = Y[target][itr], Y[target][ite]
    row = {}

    t0 = time.time()
    lr = LinearRegression().fit(X[itr], ytr)
    row["Linear regression"] = metrics(lr.predict(X[ite]), yte)
    row["Linear regression"]["fit_s"] = round(time.time() - t0, 1)
    row["Linear regression"]["params"] = int(X.shape[1] + 1)

    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                               random_state=SEED, n_jobs=-1).fit(X[itr], ytr)
    row["Random forest"] = metrics(rf.predict(X[ite]), yte)
    row["Random forest"]["fit_s"] = round(time.time() - t0, 1)
    row["Random forest"]["params"] = int(sum(t.tree_.node_count for t in rf.estimators_))

    t0 = time.time()
    mlp = MLPRegressor(hidden_layer_sizes=(16, 16), max_iter=600,
                       early_stopping=True, n_iter_no_change=20,
                       random_state=SEED).fit(X[itr], ytr)
    row["MLP (16-16)"] = metrics(mlp.predict(X[ite]), yte)
    row["MLP (16-16)"]["fit_s"] = round(time.time() - t0, 1)
    row["MLP (16-16)"]["params"] = int(sum(c.size for c in mlp.coefs_) +
                                       sum(b.size for b in mlp.intercepts_))

    row["ANFIS (proposed)"] = metrics(anfis_pred(target), yte)
    row["ANFIS (proposed)"]["fit_s"] = None
    # 2 inputs x 2 Gaussian MFs (2 params each) + 4 rules x 3 consequent params
    row["ANFIS (proposed)"]["params"] = 2 * 2 * 2 + 4 * 3

    results[target] = row

unit = {"flow": "L/min", "fio2": "%"}
for target, row in results.items():
    print(f"\n=== {target} ({unit[target]}) ===")
    print(f"{'model':<20}{'RMSE':>8}{'MAE':>8}{'R2':>8}{'params':>9}")
    for name, m in row.items():
        print(f"{name:<20}{m['rmse']:>8.3f}{m['mae']:>8.3f}{m['r2']:>8.3f}{m['params']:>9}")

(OUT / "results.json").write_text(json.dumps(
    {"dataset": DATA.name, "seed": SEED, "split": [len(itr), len(iva), len(ite)],
     "results": results}, indent=2))

print("\n% LaTeX rows (flow RMSE/MAE/R2, fio2 RMSE/MAE/R2)")
for name in ("Linear regression", "Random forest", "MLP (16-16)", "ANFIS (proposed)"):
    f, o = results["flow"][name], results["fio2"][name]
    print(f"{name:<20} & {f['rmse']:.2f} & {f['mae']:.2f} & {f['r2']:.3f} & "
          f"{o['rmse']:.2f} & {o['mae']:.2f} & {o['r2']:.3f} \\\\")
print(f"\nwrote {OUT}/results.json")
