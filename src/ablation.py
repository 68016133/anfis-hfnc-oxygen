"""Ablation of the adjustment controller.

Which part of the design carries the performance? Four variants are trained from
scratch on the same control dataset, with the same seed and split, and each is
then run through the same twelve-patient closed-loop cohort:

  A  proposed        (SpO2, RR, FiO2cur), two MFs on SpO2
  B  no FiO2cur      (SpO2, RR),          two MFs on SpO2
  C  no RR           (SpO2, FiO2cur),     two MFs on SpO2
  D  three MFs       (SpO2, RR, FiO2cur), three MFs on SpO2

B answers whether conditioning on the current setting is what makes the loop
work. C answers whether respiratory rate contributes. D adds a membership function centred on the target band, which lets the
network reproduce the rule's dead band faithfully.

Conditioning on the current flow was not ablated: the reference titration rule
does not depend on it, so an input for it could only be inert by construction.

    python ablation.py
"""
import json
import pathlib
from collections import OrderedDict
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import patient_model as pm
from anfis_pytorch.anfis import AnfisNet

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "control_dataset_100000.csv"
OUT = ROOT / "ablation"
OUT.mkdir(exist_ok=True)

SEED, MAX_EPOCHS, PATIENCE, LR = 42, 3000, 150, 0.01
DT, DURATION, BAND = 10.0 / 60.0, 120.0, (92.0, 96.0)
SHUNTS, TAUS = (0.25, 0.30, 0.36, 0.42), (12.0, 20.0, 35.0)
MANUAL_INTERVALS = (5.0, 15.0, 30.0, 60.0)


class GaussianMF(nn.Module):
    def __init__(self, mu, sigma):
        super().__init__()
        self.mu = nn.Parameter(torch.tensor([mu], dtype=torch.float32))
        self.sigma = nn.Parameter(torch.tensor([sigma], dtype=torch.float32))

    def forward(self, x):
        return torch.exp(-0.5 * ((x - self.mu) / self.sigma) ** 2)


SPO2_MF3 = OrderedDict({"low": (88.0, 3.0), "target": (94.0, 2.0), "high": (98.0, 3.0)})
SPO2_MF2 = OrderedDict({"low": (88.0, 4.0), "normal": (96.0, 4.0)})
RR_MF = OrderedDict({"low": (15.0, 5.0), "high": (26.0, 5.0)})
FIO2_MF = OrderedDict({"low": (35.0, 15.0), "high": (75.0, 15.0)})

VARIANTS = {
    "A. proposed (SpO2, RR, FiO2cur; 2 MF)": (["SpO2", "RR", "FiO2cur"], SPO2_MF2),
    "B. without current FiO2":               (["SpO2", "RR"],             SPO2_MF2),
    "C. without RR":                         (["SpO2", "FiO2cur"],        SPO2_MF2),
    "D. three MFs on SpO2 (dead band)":      (["SpO2", "RR", "FiO2cur"],  SPO2_MF3),
}
MFS = {"SpO2": None, "RR": RR_MF, "FiO2cur": FIO2_MF}


class Net(nn.Module):
    def __init__(self, inputs, spo2_mf, outname):
        super().__init__()
        defs = []
        for name in inputs:
            spec = spo2_mf if name == "SpO2" else MFS[name]
            defs.append((name, OrderedDict({k: GaussianMF(*v) for k, v in spec.items()})))
        self.model = AnfisNet(description=outname, invardefs=defs,
                              outvarnames=[outname], hybrid=False)

    def forward(self, x):
        return self.model(x)


raw = np.genfromtxt(DATA, delimiter=",", names=True)
COL = {"SpO2": raw["SpO2"], "RR": raw["RR"], "FiO2cur": raw["FiO2cur"]}
Y = {"fio2": raw["rate_fio2"].astype(np.float32), "flow": raw["rate_flow"].astype(np.float32)}
n = len(raw["SpO2"])
perm = np.random.default_rng(SEED).permutation(n)
ntr, nva = int(0.70 * n), int(0.15 * n)
itr, iva, ite = perm[:ntr], perm[ntr:ntr + nva], perm[ntr + nva:]


def train(inputs, spo2_mf, target):
    X = np.column_stack([COL[c] for c in inputs]).astype(np.float32)
    Xtr, ytr = torch.tensor(X[itr]), torch.tensor(Y[target][itr]).unsqueeze(1)
    Xva, yva = torch.tensor(X[iva]), torch.tensor(Y[target][iva]).unsqueeze(1)
    torch.manual_seed(SEED)
    m = Net(inputs, spo2_mf, f"rate_{target}")
    opt, lossf = optim.Adam(m.parameters(), lr=LR), nn.MSELoss()
    best, state, bad = float("inf"), None, 0
    for _ in range(MAX_EPOCHS):
        m.train(); opt.zero_grad(); lossf(m(Xtr), ytr).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(lossf(m(Xva), yva))
        if v < best - 1e-8:
            best, bad, state = v, 0, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        pred = m(torch.tensor(X[ite])).squeeze(1).numpy()
    true = Y[target][ite]
    r2 = 1.0 - float(((pred - true) ** 2).sum()) / float(((true - true.mean()) ** 2).sum())
    return m, float(np.sqrt(((pred - true) ** 2).mean())), r2


def cohort(models, inputs):
    mf, mq = models
    def cmd(spo2, rr, fio2):
        vals = {"SpO2": spo2, "RR": rr, "FiO2cur": fio2}
        x = torch.tensor([[float(vals[c]) for c in inputs]], dtype=torch.float32)
        with torch.no_grad():
            return float(mf(x).item()), float(mq(x).item())
    scores = []
    for shunt0 in SHUNTS:
        for tau in TAUS:
            steps = int(DURATION / DT) + 1
            d = max(int(round(pm.SENSOR_DELAY / DT)), 1)
            spo2 = np.zeros(steps); fio2 = np.zeros(steps); q = np.zeros(steps)
            st = (pm.spo2_inf(pm.FIO2_BASELINE, shunt0), pm.RR0, shunt0)
            spo2[0], fio2[0], q[0] = st[0], pm.FIO2_BASELINE, pm.Q0
            hs, hr = [st[0]] * d, [pm.RR0] * d
            smin = shunt0 * pm.SHUNT_FLOOR_FRACTION
            for k in range(1, steps):
                rf, rq = cmd(hs[-d], hr[-d], fio2[k - 1])
                fio2[k] = np.clip(fio2[k - 1] + rf * DT, 21.0, 100.0)
                q[k] = np.clip(q[k - 1] + rq * DT, 30.0, 60.0)
                s, r, sh = st
                sh = sh - DT / tau * (sh - smin) * pm.washout(q[k])
                s = s + DT / pm.TAU_SPO2 * (pm.spo2_inf(fio2[k], sh) - s)
                r = r + DT / pm.TAU_RR * (pm.rr_inf(s) - r)
                st = (s, r, sh); spo2[k] = s; hs.append(s); hr.append(r)
            scores.append((float(((spo2 >= BAND[0]) & (spo2 <= BAND[1])).mean() * 100),
                           float((spo2 < BAND[0]).mean() * 100)))
    a = np.array(scores)
    return float(a[:, 0].mean()), float(a[:, 0].std()), float(a[:, 1].mean())


results = {}
print(f"{'variant':<38}{'RMSE fio2':>10}{'RMSE flow':>10}{'in band':>16}{'hypox':>8}")
print("-" * 82)
for label, (inputs, spo2_mf) in VARIANTS.items():
    mf, rf_rmse, rf_r2 = train(inputs, spo2_mf, "fio2")
    mq, rq_rmse, rq_r2 = train(inputs, spo2_mf, "flow")
    inb, sd, hyp = cohort((mf, mq), inputs)
    results[label] = {"inputs": inputs, "spo2_mfs": len(spo2_mf),
                      "rate_fio2_rmse": round(rf_rmse, 4), "rate_fio2_r2": round(rf_r2, 4),
                      "rate_flow_rmse": round(rq_rmse, 4), "rate_flow_r2": round(rq_r2, 4),
                      "in_band_pct": round(inb, 1), "in_band_sd": round(sd, 1),
                      "hypoxaemia_pct": round(hyp, 1)}
    print(f"{label:<38}{rf_rmse:>10.3f}{rq_rmse:>10.3f}"
          f"{inb:>10.1f} ± {sd:<4.1f}{hyp:>8.1f}")

(OUT / "results.json").write_text(json.dumps(
    {"dataset": DATA.name, "seed": SEED, "duration_min": DURATION,
     "band": BAND, "cohort": len(SHUNTS) * len(TAUS), "results": results}, indent=2))
print(f"\nwrote {OUT}/results.json")
