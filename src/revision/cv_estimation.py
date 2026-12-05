"""Revision experiments for the estimation task (OJEMB-00161-2026, major revision).

R1-6   k-fold cross-validation instead of a single split, and a learning curve
       whose every point is repeated over several random draws (mean +/- SD),
       with the subset-drawing procedure stated explicitly.
R2-4 / R3-5
       benchmark against a wider set of baselines under the SAME folds:
       linear, polynomial (deg 2, 3), k-NN, decision tree, random forest,
       histogram gradient boosting, MLP -- and ANFIS.
R3-2   errors stratified by SpO2 range, with the hypoxaemic 85-90% range
       reported on its own.

Protocol (identical for every model):
  dataset  mimic_kde_dataset_100000.csv
  folds    10-fold KFold(shuffle=True, random_state=42) over all 100,000 rows
  inside each fold, 15% of the training part is held out for early stopping
  (ANFIS, MLP) -- the test fold is never seen during training or selection.

    python revision/cv_estimation.py [--quick]
"""
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.optim as optim
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from anfis_model import MyANFIS  # noqa: E402

DATA = ROOT.parent / "mimic_kde_dataset_100000.csv"
OUT = ROOT / "revision"
QUICK = "--quick" in sys.argv
SEED, K = 42, (3 if QUICK else 10)
MAX_EPOCHS, PATIENCE, LR = (300 if QUICK else 3000), 150, 0.01
LC_SIZES = [100, 500, 1000, 5000, 10000, 50000, 70000]
LC_REPEATS = 2 if QUICK else 5
STRATA = [(85, 88), (88, 90), (90, 92), (92, 96), (96, 100.01)]

raw = np.genfromtxt(DATA, delimiter=",", names=True)
X = np.column_stack([raw["SpO2"], raw["RR"]]).astype(np.float32)
Y = {"flow": raw["Flow"].astype(np.float32), "fio2": raw["FiO2"].astype(np.float32)}
N = len(X)


def metrics(pred, true):
    err = pred - true
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean()),
            "r2": 1.0 - float((err ** 2).sum()) / float(((true - true.mean()) ** 2).sum())}


def fit_anfis(Xtr, ytr, Xva, yva):
    torch.manual_seed(SEED)
    m = MyANFIS()
    opt = optim.Adam(m.parameters(), lr=LR)
    lossf = torch.nn.MSELoss()
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr).unsqueeze(1)
    Xva_t, yva_t = torch.tensor(Xva), torch.tensor(yva).unsqueeze(1)
    best, state, bad = float("inf"), None, 0
    for _ in range(MAX_EPOCHS):
        m.train(); opt.zero_grad()
        lossf(m(Xtr_t), ytr_t).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(lossf(m(Xva_t), yva_t))
        if v < best - 1e-6:
            best, bad = v, 0
            state = {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    m.load_state_dict(state); m.eval()
    return lambda Z: m(torch.tensor(Z)).detach().squeeze(1).numpy()


def sk(model):
    return lambda Xtr, ytr, Xva, yva: model().fit(Xtr, ytr).predict


MODELS = {
    "Linear regression": sk(LinearRegression),
    "Polynomial (deg 2)": sk(lambda: make_pipeline(PolynomialFeatures(2), LinearRegression())),
    "Polynomial (deg 3)": sk(lambda: make_pipeline(PolynomialFeatures(3), LinearRegression())),
    "k-NN (k=25)": sk(lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=25))),
    "Decision tree": sk(lambda: DecisionTreeRegressor(min_samples_leaf=20, random_state=SEED)),
    "Random forest": sk(lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                                      random_state=SEED, n_jobs=-1)),
    "Gradient boosting": sk(lambda: HistGradientBoostingRegressor(random_state=SEED)),
    "MLP (16-16)": sk(lambda: make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(16, 16), max_iter=600, early_stopping=True, n_iter_no_change=20, random_state=SEED))),
    "ANFIS (proposed)": fit_anfis,
}
N_PARAMS = {"Linear regression": 3, "Polynomial (deg 2)": 6, "Polynomial (deg 3)": 10,
            "MLP (16-16)": 2 * 16 + 16 + 16 * 16 + 16 + 16 + 1, "ANFIS (proposed)": 20}


def split_val(idx, rng):
    idx = rng.permutation(idx)
    nv = int(0.15 * len(idx))
    return idx[nv:], idx[:nv]


# ---------------------------------------------------------------- k-fold CV --
kf = KFold(K, shuffle=True, random_state=SEED)
folds = list(kf.split(X))
cv = {t: {m: [] for m in MODELS} for t in Y}
oof = {t: {m: np.zeros(N, np.float32) for m in MODELS} for t in Y}
t0 = time.time()
for fi, (tr, te) in enumerate(folds):
    tr_, va_ = split_val(tr, np.random.default_rng(SEED + fi))
    for t in Y:
        for name, fit in MODELS.items():
            pred = fit(X[tr_], Y[t][tr_], X[va_], Y[t][va_])
            p = pred(X[te]).astype(np.float32)
            oof[t][name][te] = p
            cv[t][name].append(metrics(p, Y[t][te]))
    print(f"fold {fi + 1}/{K} done ({time.time() - t0:.0f} s)", flush=True)

cv_summary = {}
for t in Y:
    cv_summary[t] = {}
    a_err = np.abs(oof[t]["ANFIS (proposed)"] - Y[t])
    for name in MODELS:
        r = cv[t][name]
        s = {k: [float(np.mean([f[k] for f in r])), float(np.std([f[k] for f in r], ddof=1))]
             for k in ("rmse", "mae", "r2")}
        s["params"] = N_PARAMS.get(name)
        if name != "ANFIS (proposed)":
            # paired test over the 10 fold RMSEs (fold-level, conservative)
            fa = [f["rmse"] for f in cv[t]["ANFIS (proposed)"]]
            fb = [f["rmse"] for f in r]
            s["wilcoxon_fold_rmse_p"] = float(wilcoxon(fa, fb).pvalue)
            s["mean_abs_err_diff_vs_anfis"] = float(np.mean(np.abs(oof[t][name] - Y[t]) - a_err))
        cv_summary[t][name] = s

# ------------------------------------------------------ stratified by SpO2 --
strat = {}
for t in Y:
    strat[t] = []
    for lo, hi in STRATA:
        msk = (X[:, 0] >= lo) & (X[:, 0] < hi)
        row = {"range": f"{lo}-{min(hi, 100):g}", "n": int(msk.sum())}
        for name in ("ANFIS (proposed)", "Random forest", "Linear regression"):
            row[name] = metrics(oof[t][name][msk], Y[t][msk])
        strat[t].append(row)

# -------------------------------------------- repeated learning curve (R1-6) --
# Each repeat r draws a fresh random 70/15/15 partition (seed 42+r), and the
# nested subsets are the FIRST n rows of that partition's shuffled training
# split -- i.e. simple random sampling without replacement, nested across n.
lc = {t: {n: [] for n in LC_SIZES} for t in Y}
for rep in range(LC_REPEATS):
    perm = np.random.default_rng(SEED + rep).permutation(N)
    itr, iva, ite = perm[:70000], perm[70000:85000], perm[85000:]
    for t in Y:
        for n in LC_SIZES:
            sub = itr[:n]
            p = fit_anfis(X[sub], Y[t][sub], X[iva], Y[t][iva])(X[ite])
            lc[t][n].append(metrics(p, Y[t][ite]))
    print(f"learning-curve repeat {rep + 1}/{LC_REPEATS} done ({time.time() - t0:.0f} s)", flush=True)
lc_summary = {t: {str(n): {k: [float(np.mean([m[k] for m in lc[t][n]])),
                                float(np.std([m[k] for m in lc[t][n]], ddof=1))]
                           for k in ("rmse", "mae", "r2")} for n in LC_SIZES} for t in Y}

res = {"dataset": DATA.name, "k": K, "seed": SEED, "quick": QUICK,
       "cv": cv_summary, "stratified_oof": strat,
       "learning_curve": {"repeats": LC_REPEATS, "sizes": LC_SIZES, "summary": lc_summary}}
name = "cv_estimation_quick.json" if QUICK else "cv_estimation.json"
(OUT / name).write_text(json.dumps(res, indent=2))

unit = {"flow": "L/min", "fio2": "%"}
for t in Y:
    print(f"\n=== {t} ({unit[t]}), {K}-fold CV, mean (SD) ===")
    for m, s in cv_summary[t].items():
        p = s.get("wilcoxon_fold_rmse_p")
        print(f"{m:<20} RMSE {s['rmse'][0]:.3f} ({s['rmse'][1]:.3f})  MAE {s['mae'][0]:.3f}"
              f"  R2 {s['r2'][0]:.3f}" + (f"   p={p:.3g}" if p is not None else ""))
    print("  by SpO2 stratum (ANFIS RMSE / RF RMSE / n):")
    for r in strat[t]:
        print(f"   {r['range']:>8}: {r['ANFIS (proposed)']['rmse']:.3f} / "
              f"{r['Random forest']['rmse']:.3f}   n={r['n']}")
    print("  learning curve RMSE mean (SD):",
          {n: f"{v['rmse'][0]:.3f}({v['rmse'][1]:.3f})" for n, v in lc_summary[t].items()})
print(f"\nwrote {OUT / name}")
