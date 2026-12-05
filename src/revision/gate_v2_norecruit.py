"""Gate v2, Amendment 2 (requirement E): re-evaluate the gate-v2 ANFIS controllers
and the full PI/split-range family on the validation cohort with flow
recruitment switched OFF (flow has no effect on shunt), as real MIMIC-IV data
suggest (mimic_shunt_dynamics.json). Same criteria A/B and D as gate v2.

    python revision/gate_v2_norecruit.py
"""
import json
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
__file__ = str(HERE / "gate_v2_optimize_anfis.py")      # so ROOT/OUT resolve as in gate v2
src = open(__file__).read()
exec(src[:src.index("t0 = time.time()")])                # definitions only, no training

pm.SHUNT_FLOOR_FRACTION = 1.0                            # recruitment OFF
v2 = json.loads((OUT / "gate_v2_result.json").read_text())
val = cohort(11, N_VAL, det_frac=0.0)
val_det = cohort(11, N_VAL, det_frac=1.0)
VAL_NOISE = 77

grid = list(itertools.product([0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
                              [0.0, 0.02], [0.0, 0.1], [0.0, 1.0, 2.0, 4.0],
                              [0.0, 0.25, 0.5, 1.0]))
grid = [g for g in grid if not (g[2] > 0 and g[4] > 0)]
grid = [g + (None,) for g in grid] + [g + (fth,) for g in grid if g[4] > 0 for fth in (40.0, 50.0)]
pi = []
with torch.no_grad():
    for kp, ki, kq, tf, w, fth in grid:
        S, F, Q = simulate(val, pi_ctrl(kp, ki, kq, tf, w, fth), VAL_NOISE, return_q=True)
        m = metrics(S, F, Q)[0]; m.update(kp=kp, ki=ki, kq=kq, filter_min=tf, wean=w, f_th=fth)
        Sd, Fd, Qd = simulate(val_det, pi_ctrl(kp, ki, kq, tf, w, fth), VAL_NOISE, return_q=True)
        m["det"] = metrics(Sd, Fd, Qd)[0]
        pi.append(m)


def dominated(a, pts):
    return any(p["in_band"] >= a["in_band"] and p["tv"] <= a["tv"] and
               (p["in_band"] > a["in_band"] or p["tv"] < a["tv"]) for p in pts)


rows = []
for a0 in v2["anfis"]:
    lam = a0["lam"]
    d = torch.load(OUT / f"gate_v2_anfis_lam{lam}.pt")
    cf, cq = load_paper("fio2"), load_paper("flow")
    cf.load_state_dict(d["fio2"]); cq.load_state_dict(d["flow"]); cf.eval(); cq.eval()
    with torch.no_grad():
        S, F, Q = simulate(val, anfis_ctrl(cf, cq), VAL_NOISE, return_q=True)
        Sd, Fd, Qd = simulate(val_det, anfis_ctrl(cf, cq), VAL_NOISE, return_q=True)
    a = metrics(S, F, Q)[0]; a["det"] = metrics(Sd, Fd, Qd)[0]
    cand = [p for p in pi if p["tv"] <= a["tv"]]
    near = max(cand, key=lambda p: p["in_band"]) if cand else min(pi, key=lambda p: p["tv"])
    cond_a = a["in_band"] >= near["in_band"] + 2.0
    rel = (near["below_90"] - a["below_90"]) / near["below_90"] if near["below_90"] > 0 else 0.0
    cond_b = a["in_band"] >= near["in_band"] - 1.0 and rel >= 0.25
    cond_d = a["det"]["below_90"] <= near["det"]["below_90"] + 1.0
    v2v = next(v for v in v2["verdicts"] if v["lam"] == lam)
    passes = v2v["passes"] and (not dominated(a, pi)) and (cond_a or cond_b) and cond_d
    rows.append({"lam": lam, "anfis": {k: a[k] for k in ("in_band", "tv", "below_90")},
                 "anfis_det_below90": a["det"]["below_90"],
                 "best_pi": {k: near[k] for k in ("in_band", "tv", "below_90", "kp", "ki", "filter_min",
                                                 "wean", "f_th")},
                 "best_pi_det_below90": near["det"]["below_90"],
                 "v2_original_passes": v2v["passes"], "cond_a": cond_a, "cond_b": cond_b,
                 "cond_d": cond_d, "passes_with_E": passes})
    print(f"lam {lam}: ANFIS {a['in_band']:.1f}% TV {a['tv']:.1f} | best PI {near['in_band']:.1f}% "
          f"TV {near['tv']:.1f} | diff {a['in_band'] - near['in_band']:+.1f} | det<90 "
          f"{a['det']['below_90']:.1f} vs {near['det']['below_90']:.1f} | v2 {v2v['passes']} -> "
          f"with E {passes}")
res = {"rows": rows, "gate_v2_passes_with_E": any(r["passes_with_E"] for r in rows)}
(OUT / "gate_v2_norecruit.json").write_text(json.dumps(res, indent=2))
print("GATE v2 (with amendment 2 / requirement E):", "PASSES" if res["gate_v2_passes_with_E"] else "FAILS")
