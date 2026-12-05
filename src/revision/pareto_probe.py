"""Exploratory, TUNING cohort only (seed 7): does a smoother PI still lose to ANFIS
when stability matters? Noise scenario (sigma 1.5). Reports in-band vs FiO2 total variation."""
import sys, pathlib, numpy as np, torch
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import patient_model as pm
from anfis_model3 import MyANFIS3
DT, DUR, BAND, SD = 10/60, 120.0, (92.0, 96.0), 1.5
def load(t):
    m = MyANFIS3(outname=f"rate_{t}"); m.load_state_dict(torch.load(ROOT/"controller"/f"ctrl_{t}.pt", map_location="cpu")); m.eval(); return m
CF, CQ = load("fio2"), load("flow")
rng0 = np.random.default_rng(7)
pats = [{"shunt": rng0.uniform(.2,.45), "tau_recruit": np.exp(rng0.uniform(np.log(8),np.log(40))),
         "tau_spo2": rng0.uniform(2,5), "delay_min": rng0.uniform(20,60)/60,
         "fio2_0": rng0.uniform(50,80), "flow_0": rng0.uniform(40,60)} for _ in range(100)]
def sim(p, ctrl, rng):
    n = int(DUR/DT)+1; d = max(int(round(p["delay_min"]/DT)),1)
    sh = p["shunt"]; smin = sh*pm.SHUNT_FLOOR_FRACTION
    s = pm.spo2_inf(p["fio2_0"], sh); r = pm.rr_inf(s); f, q = p["fio2_0"], p["flow_0"]
    hs, hr = [s]*d, [r]*d; S = []; F = [f]; st = {"i": 0.0, "filt": None}
    for k in range(1, n):
        ms = float(np.clip(hs[-d] + rng.normal(0, SD), 50, 100))
        f, q = ctrl(ms, hr[-d], f, q, st)
        f = float(np.clip(f, 21, 100)); q = float(np.clip(q, 30, 60))
        sh = sh - DT/p["tau_recruit"]*(sh-smin)*pm.washout(q)
        s = s + DT/p["tau_spo2"]*(pm.spo2_inf(f, sh)-s); r = r + DT/pm.TAU_RR*(pm.rr_inf(s)-r)
        hs.append(s); hr.append(r); S.append(s); F.append(f)
    S = np.array(S); return ((S>=92)&(S<=96)).mean()*100, np.abs(np.diff(F)).sum()
def anfis(ms, mr, f, q, st):
    x = torch.tensor([[ms, mr, f]], dtype=torch.float32)
    with torch.no_grad(): return f + float(CF(x))*DT, q + float(CQ(x))*DT
def pi(kp, tau_f):
    def c(ms, mr, f, q, st):
        a = DT/(tau_f+DT) if tau_f > 0 else 1.0
        st["filt"] = ms if st["filt"] is None else st["filt"] + a*(ms-st["filt"])
        return f + kp*(94-st["filt"])*DT, q
    return c
def run(ctrl):
    rng = np.random.default_rng(8); res = [sim(p, ctrl, rng) for p in pats]
    return np.median([r[0] for r in res]), np.median([r[1] for r in res])
print(f"{'controller':<28}{'in band %':>10}{'FiO2 TV':>10}")
ib, tv = run(anfis); print(f"{'ANFIS (paper)':<28}{ib:>10.1f}{tv:>10.1f}")
for tf in (0.0, 1.0, 2.0, 4.0):
    for kp in (0.1, 0.2, 0.3, 0.5, 1.0, 2.0):
        ib, tv = run(pi(kp, tf)); print(f"{f'PI kp={kp} filter={tf}min':<28}{ib:>10.1f}{tv:>10.1f}")
