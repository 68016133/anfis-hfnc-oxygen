"""Closed-loop comparison on the shared patient model (patient_model.py).

Three controllers are run on identical physiology:
  manual  -- the rule-based baseline of Sec. II-I (5-min stepping, +/-5)
  static  -- the original two-input ANFIS, (SpO2, RR) -> absolute setting
  ai      -- the error-driven three-input ANFIS, (SpO2, RR, FiO2cur) -> rates

    python simulate.py
"""
import json
import pathlib
import numpy as np
import torch
import patient_model as pm
from anfis_model import MyANFIS
from anfis_model3 import MyANFIS3

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "simulation"
OUT.mkdir(exist_ok=True)

DT, DURATION, MANUAL_INTERVAL = 10.0 / 60.0, 120.0, 5.0


def _load2(t):
    m = MyANFIS(); m.load_state_dict(torch.load(ROOT / "retrained" / f"anfis_{t}_n70000.pt",
                                                map_location="cpu")); m.eval(); return m


def _load3(t):
    m = MyANFIS3(outname=f"rate_{t}")
    m.load_state_dict(torch.load(ROOT / "controller" / f"ctrl_{t}.pt", map_location="cpu"))
    m.eval(); return m


S_FLOW, S_FIO2 = _load2("flow"), _load2("fio2")
C_FIO2, C_FLOW = _load3("fio2"), _load3("flow")


def static_cmd(spo2, rr):
    x = torch.tensor([[float(spo2), float(rr)]], dtype=torch.float32)
    with torch.no_grad():
        return float(S_FLOW(x).item()), float(S_FIO2(x).item())


def rate_cmd(spo2, rr, fio2):
    x = torch.tensor([[float(spo2), float(rr), float(fio2)]], dtype=torch.float32)
    with torch.no_grad():
        return float(C_FIO2(x).item()), float(C_FLOW(x).item())


def run(mode):
    n = int(DURATION / DT) + 1
    d = max(int(round(pm.SENSOR_DELAY / DT)), 1)
    t = np.arange(n) * DT
    spo2 = np.zeros(n); rr = np.zeros(n); fio2 = np.zeros(n); q = np.zeros(n); sh = np.zeros(n)
    st = pm.initial_state()
    spo2[0], rr[0], sh[0] = st
    fio2[0], q[0] = pm.FIO2_BASELINE, pm.Q0
    hs, hr = [spo2[0]] * d, [rr[0]] * d
    last = -MANUAL_INTERVAL
    for k in range(1, n):
        ms, mr = hs[-d], hr[-d]
        if mode == "manual":
            if t[k] - last >= MANUAL_INTERVAL - 1e-9:
                u = 1 if ms < 92.0 else (-1 if ms > 96.0 else 0)
                fio2[k] = np.clip(fio2[k - 1] + 5.0 * u, 21.0, 100.0)
                q[k] = np.clip(q[k - 1] + 5.0 * u, 30.0, 60.0)
                last = t[k]
            else:
                fio2[k], q[k] = fio2[k - 1], q[k - 1]
        elif mode == "static":
            qq, ff = static_cmd(ms, mr)
            fio2[k], q[k] = np.clip(ff, 21.0, 100.0), np.clip(qq, 30.0, 60.0)
        else:
            rf, rq = rate_cmd(ms, mr, fio2[k - 1])
            fio2[k] = np.clip(fio2[k - 1] + rf * DT, 21.0, 100.0)
            q[k] = np.clip(q[k - 1] + rq * DT, 30.0, 60.0)
        st = pm.step(st, fio2[k], q[k], DT)
        spo2[k], rr[k], sh[k] = st
        hs.append(spo2[k]); hr.append(rr[k])
    return {"t": t, "spo2": spo2, "rr": rr, "fio2": fio2, "q": q, "shunt": sh}


def first(t, s, f):
    i = np.where(f(s))[0]
    return round(float(t[i[0]]), 1) if len(i) else None


def metrics(r):
    t, s, f = r["t"], r["spo2"], r["fio2"]
    below = np.where(s < 92.0)[0]
    settle = round(float(t[below[-1] + 1]), 1) if len(below) and below[-1] + 1 < len(t) else 0.0
    return {"time_to_92_min": first(t, s, lambda v: v >= 92.0),
            "time_to_96_min": first(t, s, lambda v: v >= 96.0),
            "pct_time_in_92_96": round(float(((s >= 92) & (s <= 96)).mean() * 100), 1),
            "pct_time_spo2_above_96": round(float((s > 96).mean() * 100), 1),
            "peak_fio2": round(float(f.max()), 1),
            "mean_fio2": round(float(f.mean()), 1),
            "final_spo2": round(float(s[-1]), 1),
            "final_fio2": round(float(f[-1]), 1),
            "final_flow": round(float(r["q"][-1]), 1)}


runs = {m: run(m) for m in ("manual", "static", "ai")}
rows = []
for tt in [0, 10, 20, 30, 45, 60, 90, 120]:
    i = int(round(tt / DT))
    row = {"t": tt}
    for m in ("ai", "manual"):
        row[f"spo2_{m}"] = round(float(runs[m]["spo2"][i]), 1)
        row[f"fio2_{m}"] = round(float(runs[m]["fio2"][i]), 1)
        row[f"flow_{m}"] = round(float(runs[m]["q"][i]), 1)
    rows.append(row)

res = {"patient_model": {"tau_spo2_min": pm.TAU_SPO2, "tau_rr_min": pm.TAU_RR,
                         "sensor_delay_min": pm.SENSOR_DELAY,
                         "shunt_initial": round(pm.SHUNT0, 4),
                         "shunt_floor": round(pm.SHUNT_MIN, 4),
                         "tau_recruit_min": pm.TAU_RECRUIT},
       "timeseries": rows,
       **{m: metrics(runs[m]) for m in runs}}
np.savez(OUT / "trajectories.npz",
         **{f"{k}_{m}": runs[m][k] for m in runs for k in ("t", "spo2", "fio2", "q")})
(OUT / "results.json").write_text(json.dumps(res, indent=2))

print(f"shunt {pm.SHUNT0*100:.1f}% -> floor {pm.SHUNT_MIN*100:.1f}% with flow\n")
print(f"{'t':>4} | {'SpO2 AI':>8}{'SpO2 Man':>9} | {'FiO2 AI':>8}{'FiO2 Man':>9} | {'Flow AI':>8}{'Flow Man':>9}")
for r in rows:
    print(f"{r['t']:>4} | {r['spo2_ai']:>8}{r['spo2_manual']:>9} | {r['fio2_ai']:>8}"
          f"{r['fio2_manual']:>9} | {r['flow_ai']:>8}{r['flow_manual']:>9}")
print()
keys = list(metrics(runs["ai"]).keys())
print(f"{'metric':<24}{'AI':>10}{'manual':>10}{'static(old)':>13}")
for k in keys:
    print(f"{k:<24}{str(res['ai'][k]):>10}{str(res['manual'][k]):>10}{str(res['static'][k]):>13}")
print(f"\nwrote {OUT}/results.json")
