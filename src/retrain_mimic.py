"""Retrain the Flow and FiO2 ANFIS models on the MIMIC-KDE dataset that the
manuscript actually describes.

Background: the checkpoints previously reported in the paper (trained_anfis_*_*.pt,
13 Jul 2025) were fitted by train_flow.py / train_fio2.py on data_flow.csv /
data_fio2.csv -- 50 rows, no train/val/test split, and the numeric suffix was the
EPOCH count, not the sample count. Three rows of data_fio2.csv carry FiO2 of
3-4%, below room air, which drove the FiO2 response surface to 0%.

This script instead uses mimic_kde_dataset_100000.csv (SpO2/RR resampled by KDE
from real MIMIC-IV pairs, Flow/FiO2 from the rule-based HFNC mapping) with a
proper seeded 70/15/15 split, and sweeps the training-subset size so the
learning curve reports sample size rather than epochs.

    python retrain_mimic.py
"""
import json
import pathlib
import numpy as np
import torch
import torch.optim as optim
from anfis_model import MyANFIS

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent / "mimic_kde_dataset_100000.csv"
OUTDIR = ROOT / "retrained"
OUTDIR.mkdir(exist_ok=True)

SEED = 42
SIZES = [100, 500, 1000, 5000, 10000, 50000, 70000]
MAX_EPOCHS = 3000
PATIENCE = 150
LR = 0.01

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)

raw = np.genfromtxt(DATA, delimiter=",", names=True)
X_all = np.column_stack([raw["SpO2"], raw["RR"]]).astype(np.float32)
Y_all = {"flow": raw["Flow"].astype(np.float32),
         "fio2": raw["FiO2"].astype(np.float32)}
n = len(X_all)

perm = rng.permutation(n)
n_tr, n_va = int(0.70 * n), int(0.15 * n)
idx_tr, idx_va, idx_te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
print(f"dataset {DATA.name}: {n} samples -> train {len(idx_tr)} / val {len(idx_va)} / test {len(idx_te)}")


def metrics(pred, true):
    err = pred - true
    rmse = float(np.sqrt((err ** 2).mean()))
    mae = float(np.abs(err).mean())
    ss_res = float((err ** 2).sum())
    ss_tot = float(((true - true.mean()) ** 2).sum())
    return {"rmse": rmse, "mae": mae, "r2": 1.0 - ss_res / ss_tot}


def train_one(target, size):
    """Train on the first `size` rows of the training split; early-stop on val."""
    sub = idx_tr[:size]
    Xtr = torch.tensor(X_all[sub])
    ytr = torch.tensor(Y_all[target][sub]).unsqueeze(1)
    Xva = torch.tensor(X_all[idx_va])
    yva = torch.tensor(Y_all[target][idx_va]).unsqueeze(1)

    torch.manual_seed(SEED)
    model = MyANFIS()
    opt = optim.Adam(model.parameters(), lr=LR)
    lossf = torch.nn.MSELoss()

    best_val, best_state, bad = float("inf"), None, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        opt.zero_grad()
        loss = lossf(model(Xtr), ytr)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val = float(lossf(model(Xva), yva))
        if val < best_val - 1e-6:
            best_val, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_te = model(torch.tensor(X_all[idx_te])).squeeze(1).numpy()
    m = metrics(pred_te, Y_all[target][idx_te])
    m.update(size=size, epochs_run=epoch + 1, val_mse=best_val)
    torch.save(model.state_dict(), OUTDIR / f"anfis_{target}_n{size}.pt")
    print(f"  {target} n={size:6d}: RMSE {m['rmse']:6.3f}  MAE {m['mae']:6.3f}  "
          f"R2 {m['r2']:6.3f}  (stopped at epoch {epoch + 1})")
    return m


results = {}
for target in ("flow", "fio2"):
    print(f"\n=== {target} ===")
    results[target] = [train_one(target, s) for s in SIZES]

# predictions of the largest model, kept for Bland-Altman and the surfaces
preds = {}
for target in ("flow", "fio2"):
    model = MyANFIS()
    model.load_state_dict(torch.load(OUTDIR / f"anfis_{target}_n{SIZES[-1]}.pt"))
    model.eval()
    with torch.no_grad():
        preds[target] = model(torch.tensor(X_all[idx_te])).squeeze(1).numpy()

np.savez(OUTDIR / "test_predictions.npz",
         X=X_all[idx_te], flow_true=Y_all["flow"][idx_te], flow_pred=preds["flow"],
         fio2_true=Y_all["fio2"][idx_te], fio2_pred=preds["fio2"])
(OUTDIR / "results.json").write_text(json.dumps(
    {"dataset": DATA.name, "n": n, "seed": SEED, "split": [len(idx_tr), len(idx_va), len(idx_te)],
     "sizes": SIZES, "results": results}, indent=2))
print(f"\nwrote {OUTDIR}/results.json and test_predictions.npz")
