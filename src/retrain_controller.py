"""Train the error-driven ANFIS controller: (SpO2, RR, FiO2cur) -> adjustment rate.

Same protocol as retrain_mimic.py: seeded 70/15/15 split, early stopping on the
validation loss, held-out test set never used for training or model selection.

    python retrain_controller.py
"""
import json
import pathlib
import numpy as np
import torch
import torch.optim as optim
from anfis_model3 import MyANFIS3

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "control_dataset_100000.csv"
OUTDIR = ROOT / "controller"
OUTDIR.mkdir(exist_ok=True)

SEED, MAX_EPOCHS, PATIENCE, LR = 42, 3000, 150, 0.01
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)

raw = np.genfromtxt(DATA, delimiter=",", names=True)
X = np.column_stack([raw["SpO2"], raw["RR"], raw["FiO2cur"]]).astype(np.float32)
Y = {"fio2": raw["rate_fio2"].astype(np.float32),
     "flow": raw["rate_flow"].astype(np.float32)}
n = len(X)
perm = rng.permutation(n)
ntr, nva = int(0.70 * n), int(0.15 * n)
itr, iva, ite = perm[:ntr], perm[ntr:ntr + nva], perm[ntr + nva:]
print(f"{DATA.name}: {n} rows -> train {len(itr)} / val {len(iva)} / test {len(ite)}")


def metrics(pred, true):
    err = pred - true
    ss_tot = float(((true - true.mean()) ** 2).sum())
    return {"rmse": float(np.sqrt((err ** 2).mean())),
            "mae": float(np.abs(err).mean()),
            "r2": 1.0 - float((err ** 2).sum()) / ss_tot}


def train(target):
    Xtr = torch.tensor(X[itr]); ytr = torch.tensor(Y[target][itr]).unsqueeze(1)
    Xva = torch.tensor(X[iva]); yva = torch.tensor(Y[target][iva]).unsqueeze(1)
    torch.manual_seed(SEED)
    model = MyANFIS3(outname=f"rate_{target}")
    opt = optim.Adam(model.parameters(), lr=LR)
    lossf = torch.nn.MSELoss()
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        model.train(); opt.zero_grad()
        lossf(model(Xtr), ytr).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = float(lossf(model(Xva), yva))
        if v < best - 1e-8:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X[ite])).squeeze(1).numpy()
    m = metrics(pred, Y[target][ite]); m["epochs"] = epoch + 1
    torch.save(model.state_dict(), OUTDIR / f"ctrl_{target}.pt")
    unit = "%/min" if target == "fio2" else "(L/min)/min"
    print(f"  rate_{target:<5}: RMSE {m['rmse']:.4f} {unit}  MAE {m['mae']:.4f}  "
          f"R2 {m['r2']:.4f}  (stopped at epoch {m['epochs']})")
    return m


res = {t: train(t) for t in ("fio2", "flow")}
(OUTDIR / "results.json").write_text(json.dumps(
    {"dataset": DATA.name, "n": n, "seed": SEED,
     "split": [len(itr), len(iva), len(ite)], "results": res}, indent=2))
print(f"\nwrote {OUTDIR}/results.json")
