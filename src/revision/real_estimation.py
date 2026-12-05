"""Phase 2 of path B: the estimation task on REAL clinician settings.

R1-7  external validation: the models of the paper (trained on KDE-synthetic
      inputs + rule-based targets) are scored, unchanged, on real HFNC hours of
      held-out MIMIC-IV patients.
R3-1  targets are the FiO2 and flow actually set at the bedside, not a rule.
R3-3  errors per diagnosis group.
R2-4  same baselines as cv_estimation.py, same patient-level split.

Inputs (SpO2, RR) -> each setting, one model per output, exactly the paper's
estimation task. Uncertainty: 95% CI by bootstrap over TEST PATIENTS (hours of
one patient are not independent).

    python revision/real_estimation.py
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from anfis_model import MyANFIS  # noqa: E402

OUT = ROOT / "revision"
SEED = 42
GROUPS = ["pneumonia", "covid19", "copd", "heart_failure", "sepsis", "ards"]

h = pd.read_csv(OUT / "mimic" / "hfnc_hourly.csv.gz")
h = h.dropna(subset=["spo2", "rr", "fio2", "flow"])
tr, va, te = (h[h.split == s] for s in ("train", "val", "test"))
X = {k: d[["spo2", "rr"]].to_numpy(np.float32) for k, d in (("tr", tr), ("va", va), ("te", te))}
print(f"hours: train {len(tr)}, val {len(va)}, test {len(te)}; "
      f"test patients {te.subject_id.nunique()}")


def met(p, y):
    e = p - y
    return {"rmse": float(np.sqrt((e ** 2).mean())), "mae": float(np.abs(e).mean()),
            "r2": 1 - float((e ** 2).sum()) / float(((y - y.mean()) ** 2).sum())}


rng = np.random.default_rng(SEED)
te_subj = te.subject_id.to_numpy()
uniq = np.unique(te_subj)
idx_by = {s: np.where(te_subj == s)[0] for s in uniq}
BOOT = [np.concatenate([idx_by[s] for s in rng.choice(uniq, len(uniq))]) for _ in range(500)]


def ci(p, y, key="rmse"):
    v = [met(p[b], y[b])[key] for b in BOOT]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def fit_anfis(Xtr, ytr, Xva, yva, epochs=3000, patience=150):
    torch.manual_seed(SEED)
    m = MyANFIS(); opt = torch.optim.Adam(m.parameters(), lr=0.01); lf = torch.nn.MSELoss()
    a, b = torch.tensor(Xtr), torch.tensor(ytr).unsqueeze(1)
    c, d = torch.tensor(Xva), torch.tensor(yva).unsqueeze(1)
    best, state, bad = 1e18, None, 0
    for _ in range(epochs):
        m.train(); opt.zero_grad(); lf(m(a), b).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(lf(m(c), d))
        if v < best - 1e-6:
            best, bad, state = v, 0, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state); m.eval()
    return lambda Z: m(torch.tensor(Z)).detach().squeeze(1).numpy()


def sk(f):
    return lambda Xtr, ytr, Xva, yva: f().fit(Xtr, ytr).predict


MODELS = {
    "Training-set mean": lambda Xtr, ytr, Xva, yva: (lambda Z, m=float(ytr.mean()): np.full(len(Z), m)),
    "Linear regression": sk(LinearRegression),
    "Polynomial (deg 2)": sk(lambda: make_pipeline(PolynomialFeatures(2), LinearRegression())),
    "k-NN (k=25)": sk(lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=25))),
    "Decision tree": sk(lambda: DecisionTreeRegressor(min_samples_leaf=50, random_state=SEED)),
    "Random forest": sk(lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=20,
                                                      random_state=SEED, n_jobs=-1)),
    "Gradient boosting": sk(lambda: HistGradientBoostingRegressor(random_state=SEED)),
    "MLP (16-16)": sk(lambda: make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(16, 16), max_iter=600, early_stopping=True, random_state=SEED))),
    "ANFIS (retrained on MIMIC)": fit_anfis,
}


def paper_model(t):
    m = MyANFIS()
    m.load_state_dict(torch.load(ROOT / "retrained" / f"anfis_{t}_n70000.pt", map_location="cpu"))
    m.eval()
    return lambda Z: m(torch.tensor(Z)).detach().squeeze(1).numpy()


res = {"n_hours": {"train": len(tr), "val": len(va), "test": len(te)},
       "n_test_patients": int(len(uniq)), "results": {}, "groups": {}}
preds = {}
for t in ("flow", "fio2"):
    ytr, yva, yte = (d[t].to_numpy(np.float32) for d in (tr, va, te))
    res["results"][t] = {}
    p_ext = paper_model(t)(X["te"])
    preds[(t, "ANFIS (paper, synthetic-trained) - external")] = p_ext
    for name, fit in MODELS.items():
        preds[(t, name)] = fit(X["tr"], ytr, X["va"], yva)(X["te"])
    for (tt, name), p in preds.items():
        if tt != t:
            continue
        m = met(p, yte); m["rmse_ci95"] = ci(p, yte)
        res["results"][t][name] = m
    res["groups"][t] = {}
    for g in GROUPS:
        msk = te[g].to_numpy() == 1
        res["groups"][t][g] = {"n_hours": int(msk.sum()),
                               "n_patients": int(te.loc[msk, "subject_id"].nunique()),
                               **{n: met(preds[(t, n)][msk], yte[msk])["rmse"]
                                  for n in ("ANFIS (retrained on MIMIC)", "Gradient boosting",
                                            "Training-set mean")}}
    lo = te.spo2.between(85, 90, inclusive="left").to_numpy()
    res["groups"][t]["spo2_85_90"] = {"n_hours": int(lo.sum()),
                                      **{n: met(preds[(t, n)][lo], yte[lo])["rmse"]
                                         for n in ("ANFIS (retrained on MIMIC)", "Gradient boosting",
                                                   "Training-set mean")}}

(OUT / "real_estimation.json").write_text(json.dumps(res, indent=2))
for t in ("flow", "fio2"):
    print(f"\n=== {t} on held-out MIMIC-IV patients (RMSE [95% CI], MAE, R2) ===")
    for n, m in res["results"][t].items():
        print(f"{n:<45} {m['rmse']:6.2f} [{m['rmse_ci95'][0]:.2f}-{m['rmse_ci95'][1]:.2f}]"
              f"  {m['mae']:6.2f}  {m['r2']:+.3f}")
    print("  by group (ANFIS-MIMIC / GBM / mean):")
    for g, v in res["groups"][t].items():
        print(f"   {g:<14} n_h={v['n_hours']:>6}  {v['ANFIS (retrained on MIMIC)']:.2f} / "
              f"{v['Gradient boosting']:.2f} / {v['Training-set mean']:.2f}")
