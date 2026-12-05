"""Sensitivity of the closed-loop conclusion to the recruitment assumption.

patient_model.py lets the delivered flow reduce the shunt fraction, representing
dead-space washout, a modest PEEP effect and alveolar recruitment. Its time
constant and floor are order-of-magnitude clinical estimates, and every
closed-loop result depends on them. This script asks whether the conclusion --
that autonomous adjustment holds the target band better than manual titration at
routine intervals -- survives across the plausible range, including the limiting
case of no recruitment at all, in which delivered flow is therapeutically inert.

    python sensitivity_recruitment.py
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
BAND = (92.0, 96.0)
# fraction of the initial shunt that recruitment can remove; 1.0 = none at all
FLOORS = (0.40, 0.60, 0.80, 1.00)
MANUAL_INTERVALS = (5.0, 15.0, 30.0, 60.0)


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


def run(mode, shunt0, tau_rec, floor_frac, interval=5.0):
    n = int(DURATION / DT) + 1
    d = max(int(round(pm.SENSOR_DELAY / DT)), 1)
    t = np.arange(n) * DT
    spo2 = np.zeros(n); fio2 = np.zeros(n); q = np.zeros(n)
    st = (pm.spo2_inf(pm.FIO2_BASELINE, shunt0), pm.RR0, shunt0)
    spo2[0], fio2[0], q[0] = st[0], pm.FIO2_BASELINE, pm.Q0
    hs, hr = [st[0]] * d, [pm.RR0] * d
    last = -interval
    smin = shunt0 * floor_frac
    for k in range(1, n):
        ms, mr = hs[-d], hr[-d]
        if mode == "manual":
            if t[k] - last >= interval - 1e-9:
                u = 1 if ms < BAND[0] else (-1 if ms > BAND[1] else 0)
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
    return {"in_band": float(((spo2 >= BAND[0]) & (spo2 <= BAND[1])).mean() * 100),
            "hypox": float((spo2 < BAND[0]).mean() * 100)}


cases = [(sh, tr) for sh in SHUNTS for tr in TAUS]
summary = {}
print(f"cohort {len(cases)} patients x {DURATION:.0f} min, band {BAND[0]}-{BAND[1]}%\n")
hdr = (f"{'recruitment':<26}{'ANFIS':>9}{'man 5':>9}{'man 15':>9}"
       f"{'man 30':>9}{'man 60':>9}{'ANFIS beats 15-60?':>22}")
print(hdr); print("-" * len(hdr))

for floor in FLOORS:
    ai = [run("ai", sh, tr, floor)["in_band"] for sh, tr in cases]
    man = {iv: [run("manual", sh, tr, floor, iv)["in_band"] for sh, tr in cases]
           for iv in MANUAL_INTERVALS}
    ai_hyp = [run("ai", sh, tr, floor)["hypox"] for sh, tr in cases]
    label = ("no recruitment" if floor == 1.0
             else f"shunt falls to {floor*100:.0f}% of start")
    wins = all(np.mean(ai) > np.mean(man[iv]) for iv in (15.0, 30.0, 60.0))
    per_patient = min(sum(a > m for a, m in zip(ai, man[iv])) for iv in (15.0, 30.0, 60.0))
    print(f"{label:<26}{np.mean(ai):>9.1f}{np.mean(man[5.0]):>9.1f}"
          f"{np.mean(man[15.0]):>9.1f}{np.mean(man[30.0]):>9.1f}"
          f"{np.mean(man[60.0]):>9.1f}"
          f"{('yes, ' + str(per_patient) + '/12 patients') if wins else 'NO':>22}")
    summary[label] = {
        "floor_fraction": floor,
        "ai_in_band": round(float(np.mean(ai)), 1),
        "ai_hypoxaemia": round(float(np.mean(ai_hyp)), 1),
        "manual_in_band": {str(int(iv)): round(float(np.mean(man[iv])), 1)
                           for iv in MANUAL_INTERVALS},
        "ai_beats_routine_intervals": bool(wins),
        "worst_case_patients_won": int(per_patient),
    }

(OUT / "sensitivity_recruitment.json").write_text(json.dumps(
    {"duration_min": DURATION, "band": BAND, "cohort": len(cases),
     "baseline_floor_fraction": pm.SHUNT_FLOOR_FRACTION,
     "tau_recruit_baseline_min": pm.TAU_RECRUIT,
     "results": summary}, indent=2))
print(f"\nbaseline used in the paper: floor {pm.SHUNT_FLOOR_FRACTION*100:.0f}%, "
      f"tau {pm.TAU_RECRUIT:.0f} min")
print(f"wrote {OUT}/sensitivity_recruitment.json")
