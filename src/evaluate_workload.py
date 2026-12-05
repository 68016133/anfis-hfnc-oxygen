"""Cohort evaluation: control quality and clinician workload.

The manuscript's original claim was that the controller reaches target faster
and overshoots less than manual titration. That is not what the simulation
shows, so this script measures what can actually be demonstrated:

  * whether the controller holds saturation in the 92-96% target band as well as
    manual titration does, and
  * how many manual interventions each strategy costs the bedside staff.

The window is 120 minutes. A shorter run cannot separate 30-minute from
60-minute titration at all: within 45 minutes the two differ by a single late
adjustment whose effect does not reach a band boundary, and they returned
identical cohort figures.

Cohort: 12 virtual patients, shunt fraction x recruitment time constant.
Manual titration is run at several intervals: 5 min is the protocolised ideal
described in Sec. II-I, while 15-60 min is closer to what ward-level oxygen
titration achieves in practice.

    python evaluate_workload.py
"""
import json
import pathlib
import numpy as np
import torch
import patient_model as pm
from anfis_model3 import MyANFIS3

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "simulation"
OUT.mkdir(exist_ok=True)

DT, DURATION = 10.0 / 60.0, 120.0
SHUNTS = (0.25, 0.30, 0.36, 0.42)
TAUS = (12.0, 20.0, 35.0)
MANUAL_INTERVALS = (5.0, 15.0, 30.0, 60.0)
BAND = (92.0, 96.0)


def _load(t):
    m = MyANFIS3(outname=f"rate_{t}")
    m.load_state_dict(torch.load(ROOT / "controller" / f"ctrl_{t}.pt", map_location="cpu"))
    m.eval()
    return m


C_FIO2, C_FLOW = _load("fio2"), _load("flow")


def rate_cmd(spo2, rr, fio2):
    x = torch.tensor([[float(spo2), float(rr), float(fio2)]], dtype=torch.float32)
    with torch.no_grad():
        return float(C_FIO2(x).item()), float(C_FLOW(x).item())


def simulate(mode, shunt0, tau_rec, interval=5.0):
    n = int(DURATION / DT) + 1
    d = max(int(round(pm.SENSOR_DELAY / DT)), 1)
    t = np.arange(n) * DT
    spo2 = np.zeros(n); fio2 = np.zeros(n); q = np.zeros(n)
    st = (pm.spo2_inf(pm.FIO2_BASELINE, shunt0), pm.RR0, shunt0)
    spo2[0], fio2[0], q[0] = st[0], pm.FIO2_BASELINE, pm.Q0
    hs, hr = [st[0]] * d, [pm.RR0] * d
    last, n_int = -interval, 0
    smin = shunt0 * pm.SHUNT_FLOOR_FRACTION
    for k in range(1, n):
        ms, mr = hs[-d], hr[-d]
        if mode == "manual":
            if t[k] - last >= interval - 1e-9:
                u = 1 if ms < BAND[0] else (-1 if ms > BAND[1] else 0)
                if u != 0:
                    n_int += 1
                fio2[k] = np.clip(fio2[k - 1] + 5.0 * u, 21.0, 100.0)
                q[k] = np.clip(q[k - 1] + 5.0 * u, 30.0, 60.0)
                last = t[k]
            else:
                fio2[k], q[k] = fio2[k - 1], q[k - 1]
        else:
            rf, rq = rate_cmd(ms, mr, fio2[k - 1])
            fio2[k] = np.clip(fio2[k - 1] + rf * DT, 21.0, 100.0)
            q[k] = np.clip(q[k - 1] + rq * DT, 30.0, 60.0)
        s, r, sh = st
        sh = sh - DT / tau_rec * (sh - smin) * pm.washout(q[k])
        s = s + DT / pm.TAU_SPO2 * (pm.spo2_inf(fio2[k], sh) - s)
        r = r + DT / pm.TAU_RR * (pm.rr_inf(s) - r)
        st = (s, r, sh)
        spo2[k] = s
        hs.append(s); hr.append(r)
    return {"t": t, "spo2": spo2, "fio2": fio2, "q": q, "interventions": n_int}


def score(r):
    s = r["spo2"]
    return {"in_band_pct": float(((s >= BAND[0]) & (s <= BAND[1])).mean() * 100),
            "hypoxaemia_pct": float((s < BAND[0]).mean() * 100),
            "hyperoxaemia_pct": float((s > BAND[1]).mean() * 100),
            "mean_fio2": float(r["fio2"].mean()),
            "interventions": r["interventions"]}


cases = [(sh, tr) for sh in SHUNTS for tr in TAUS]
summary = {}

ai_scores = [score(simulate("ai", sh, tr)) for sh, tr in cases]
summary["ai"] = {k: [round(float(np.mean([s[k] for s in ai_scores])), 1),
                     round(float(np.std([s[k] for s in ai_scores])), 1)]
                 for k in ai_scores[0]}

for iv in MANUAL_INTERVALS:
    sc = [score(simulate("manual", sh, tr, iv)) for sh, tr in cases]
    summary[f"manual_{int(iv)}min"] = {k: [round(float(np.mean([s[k] for s in sc])), 1),
                                           round(float(np.std([s[k] for s in sc])), 1)]
                                       for k in sc[0]}

print(f"cohort: {len(cases)} virtual patients, {DURATION:.0f} min each\n")
hdr = f"{'strategy':<18}{'in band %':>18}{'hypoxaemia %':>18}{'hyperoxaemia %':>18}{'interventions':>16}"
print(hdr); print("-" * len(hdr))
for name, v in summary.items():
    lab = "ANFIS (autonomous)" if name == "ai" else name.replace("manual_", "manual, every ")
    print(f"{lab:<18}{v['in_band_pct'][0]:>10.1f} ± {v['in_band_pct'][1]:<5.1f}"
          f"{v['hypoxaemia_pct'][0]:>10.1f} ± {v['hypoxaemia_pct'][1]:<5.1f}"
          f"{v['hyperoxaemia_pct'][0]:>10.1f} ± {v['hyperoxaemia_pct'][1]:<5.1f}"
          f"{v['interventions'][0]:>9.1f} ± {v['interventions'][1]:<5.1f}")

# representative trajectory for the time-series figure
REP = (0.36, 20.0)
rep = {"ai": simulate("ai", *REP), "manual": simulate("manual", *REP, 30.0)}
np.savez(OUT / "representative.npz",
         t=rep["ai"]["t"], spo2_ai=rep["ai"]["spo2"], spo2_mn=rep["manual"]["spo2"],
         fio2_ai=rep["ai"]["fio2"], fio2_mn=rep["manual"]["fio2"],
         q_ai=rep["ai"]["q"], q_mn=rep["manual"]["q"])

rows = []
for tt in [0, 10, 20, 30, 45, 60, 90, 120]:
    i = int(round(tt / DT))
    rows.append({"t": tt,
                 "spo2_ai": round(float(rep["ai"]["spo2"][i]), 1),
                 "spo2_manual": round(float(rep["manual"]["spo2"][i]), 1),
                 "fio2_ai": round(float(rep["ai"]["fio2"][i]), 1),
                 "fio2_manual": round(float(rep["manual"]["fio2"][i]), 1),
                 "flow_ai": round(float(rep["ai"]["q"][i]), 1),
                 "flow_manual": round(float(rep["manual"]["q"][i]), 1)})

(OUT / "workload_results.json").write_text(json.dumps(
    {"cohort": [{"shunt": s, "tau_recruit_min": t} for s, t in cases],
     "duration_min": DURATION, "band": BAND, "summary": summary,
     "representative_case": {"shunt": REP[0], "tau_recruit_min": REP[1],
                             "manual_interval_min": 30.0},
     "representative_timeseries": rows}, indent=2))

print(f"\nrepresentative case (shunt {REP[0]*100:.0f}%, recruitment {REP[1]:.0f} min, "
      f"manual every 30 min)")
print(f"{'t':>4}{'SpO2 AI':>9}{'SpO2 Man':>10}{'FiO2 AI':>9}{'FiO2 Man':>10}{'Flow AI':>9}{'Flow Man':>10}")
for r in rows:
    print(f"{r['t']:>4}{r['spo2_ai']:>9}{r['spo2_manual']:>10}{r['fio2_ai']:>9}"
          f"{r['fio2_manual']:>10}{r['flow_ai']:>9}{r['flow_manual']:>10}")
print(f"\ninterventions: AI {rep['ai']['interventions']}, manual {rep['manual']['interventions']}")
print(f"wrote {OUT}/workload_results.json and representative.npz")
