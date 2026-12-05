"""Scrutinise ablation variant D (two membership functions on SpO2).

D fits the reference titration rule worse than the proposed variant A yet holds
the target band far better in closed loop. Before acting on that, three things
need checking:

  1. is the advantage present per patient, or driven by a few cases?
  2. does it survive the recruitment assumption, as A's does?
  3. what does D actually do inside the target band, where the rule says hold?

    python check_variant_d.py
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
import make_control_dataset as G

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "ablation"
OUT.mkdir(exist_ok=True)
SEED, MAX_EPOCHS, PATIENCE, LR = 42, 3000, 150, 0.01
DT, DURATION, BAND = 10.0 / 60.0, 120.0, (92.0, 96.0)
SHUNTS, TAUS = (0.25, 0.30, 0.36, 0.42), (12.0, 20.0, 35.0)
FLOORS = (0.40, 0.60, 0.80, 1.00)


class GaussianMF(nn.Module):
    def __init__(self, mu, sigma):
        super().__init__()
        self.mu = nn.Parameter(torch.tensor([mu], dtype=torch.float32))
        self.sigma = nn.Parameter(torch.tensor([sigma], dtype=torch.float32))

    def forward(self, x):
        return torch.exp(-0.5 * ((x - self.mu) / self.sigma) ** 2)


SPO2 = {"A": OrderedDict({"low": (88.0, 3.0), "target": (94.0, 2.0), "high": (98.0, 3.0)}),
        "D": OrderedDict({"low": (88.0, 4.0), "normal": (96.0, 4.0)})}
RR_MF = OrderedDict({"low": (15.0, 5.0), "high": (26.0, 5.0)})
FIO2_MF = OrderedDict({"low": (35.0, 15.0), "high": (75.0, 15.0)})


class Net(nn.Module):
    def __init__(self, spo2_mf, outname):
        super().__init__()
        defs = [("SpO2", OrderedDict({k: GaussianMF(*v) for k, v in spo2_mf.items()})),
                ("RR", OrderedDict({k: GaussianMF(*v) for k, v in RR_MF.items()})),
                ("FiO2cur", OrderedDict({k: GaussianMF(*v) for k, v in FIO2_MF.items()}))]
        self.model = AnfisNet(description=outname, invardefs=defs,
                              outvarnames=[outname], hybrid=False)

    def forward(self, x):
        return self.model(x)


raw = np.genfromtxt(ROOT / "control_dataset_100000.csv", delimiter=",", names=True)
X = np.column_stack([raw["SpO2"], raw["RR"], raw["FiO2cur"]]).astype(np.float32)
Y = {"fio2": raw["rate_fio2"].astype(np.float32), "flow": raw["rate_flow"].astype(np.float32)}
n = len(X)
perm = np.random.default_rng(SEED).permutation(n)
ntr, nva = int(0.70 * n), int(0.15 * n)
itr, iva = perm[:ntr], perm[ntr:ntr + nva]


def train(variant, target):
    Xtr, ytr = torch.tensor(X[itr]), torch.tensor(Y[target][itr]).unsqueeze(1)
    Xva, yva = torch.tensor(X[iva]), torch.tensor(Y[target][iva]).unsqueeze(1)
    torch.manual_seed(SEED)
    m = Net(SPO2[variant], f"rate_{target}")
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
    return m


MODELS = {v: (train(v, "fio2"), train(v, "flow")) for v in ("A", "D")}
for v, (mf, mq) in MODELS.items():
    torch.save(mf.state_dict(), OUT / f"variant{v}_fio2.pt")
    torch.save(mq.state_dict(), OUT / f"variant{v}_flow.pt")


def cmd(variant, spo2, rr, fio2):
    mf, mq = MODELS[variant]
    x = torch.tensor([[float(spo2), float(rr), float(fio2)]], dtype=torch.float32)
    with torch.no_grad():
        return float(mf(x).item()), float(mq(x).item())


def run(variant, shunt0, tau, floor=pm.SHUNT_FLOOR_FRACTION):
    steps = int(DURATION / DT) + 1
    d = max(int(round(pm.SENSOR_DELAY / DT)), 1)
    spo2 = np.zeros(steps); fio2 = np.zeros(steps); q = np.zeros(steps)
    st = (pm.spo2_inf(pm.FIO2_BASELINE, shunt0), pm.RR0, shunt0)
    spo2[0], fio2[0], q[0] = st[0], pm.FIO2_BASELINE, pm.Q0
    hs, hr = [st[0]] * d, [pm.RR0] * d
    smin = shunt0 * floor
    for k in range(1, steps):
        rf, rq = cmd(variant, hs[-d], hr[-d], fio2[k - 1])
        fio2[k] = np.clip(fio2[k - 1] + rf * DT, 21.0, 100.0)
        q[k] = np.clip(q[k - 1] + rq * DT, 30.0, 60.0)
        s, r, sh = st
        sh = sh - DT / tau * (sh - smin) * pm.washout(q[k])
        s = s + DT / pm.TAU_SPO2 * (pm.spo2_inf(fio2[k], sh) - s)
        r = r + DT / pm.TAU_RR * (pm.rr_inf(s) - r)
        st = (s, r, sh); spo2[k] = s; hs.append(s); hr.append(r)
    return {"in_band": float(((spo2 >= BAND[0]) & (spo2 <= BAND[1])).mean() * 100),
            "hypox": float((spo2 < BAND[0]).mean() * 100),
            "final_fio2": float(fio2[-1]), "final_flow": float(q[-1])}


cases = [(sh, tr) for sh in SHUNTS for tr in TAUS]

print("1) ต่อผู้ป่วยรายคน (in-band %)")
print(f"{'shunt':>6}{'tau':>5}{'A':>8}{'D':>8}{'D-A':>8}")
rows = []
for sh, tr in cases:
    a, d = run("A", sh, tr)["in_band"], run("D", sh, tr)["in_band"]
    rows.append((a, d))
    print(f"{sh*100:>5.0f}%{tr:>5.0f}{a:>8.1f}{d:>8.1f}{d-a:>+8.1f}")
arr = np.array(rows)
wins = int((arr[:, 1] > arr[:, 0]).sum())
print(f"\nD ชนะ A: {wins}/12 ราย   เฉลี่ย A {arr[:,0].mean():.1f} vs D {arr[:,1].mean():.1f}"
      f"   ต่ำสุด A {arr[:,0].min():.1f} vs D {arr[:,1].min():.1f}")

print("\n2) ทนต่อสมมติฐาน recruitment ไหม (in-band %, เฉลี่ย 12 ราย)")
print(f"{'floor':>18}{'A':>8}{'D':>8}{'D-A':>8}")
sens = {}
for fl in FLOORS:
    a = np.mean([run("A", sh, tr, fl)["in_band"] for sh, tr in cases])
    d = np.mean([run("D", sh, tr, fl)["in_band"] for sh, tr in cases])
    sens[fl] = (round(float(a), 1), round(float(d), 1))
    lab = "no recruitment" if fl == 1.0 else f"{fl*100:.0f}% of start"
    print(f"{lab:>18}{a:>8.1f}{d:>8.1f}{d-a:>+8.1f}")

print("\n3) โมเดลสั่งอะไรในช่วงเป้าหมาย (กฎบอกให้หยุด = 0.00)")
print(f"{'SpO2':>5}{'RR':>4}{'FiO2':>6}{'rule':>8}{'A':>8}{'D':>8}")
for s, r, f in [(92, 24, 70), (93, 22, 65), (94, 20, 60), (95, 18, 55), (96, 18, 50)]:
    rule = G.rate_fio2(np.array([s]), np.array([r]), np.array([f]))[0]
    print(f"{s:>5}{r:>4}{f:>6}{rule:>8.2f}{cmd('A',s,r,f)[0]:>8.2f}{cmd('D',s,r,f)[0]:>8.2f}")

(OUT / "variant_d_check.json").write_text(json.dumps(
    {"per_patient": [{"shunt": c[0], "tau": c[1], "A": round(a, 1), "D": round(d, 1)}
                     for c, (a, d) in zip(cases, rows)],
     "D_wins": wins, "sensitivity": {str(k): v for k, v in sens.items()}}, indent=2))
print(f"\nwrote {OUT}/variant_d_check.json")
