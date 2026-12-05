"""GATE v2 for path B (supersedes gate v1, whose "pass" is VOID: the optimised
controllers violated basic clinical rules -- e.g. at SpO2 86 % they LOWERED FiO2
in up to 70 % of the input grid -- because the tuning cohort never visited the
hypoxaemic region; see check_rules.json).

v2 changes, pre-committed 15 Nov 2026 before any v2 result was seen:
  * training loss adds clinical-rule penalties on a grid covering the whole input
    space (SpO2 80-100, RR 10-35, FiO2 21-100):
      R1 SpO2 < 90 -> rate_FiO2 > 0          R2 SpO2 > 97 and FiO2 > 40 -> rate_FiO2 < 0
      R3 rate_FiO2 non-increasing in SpO2     R4 SpO2 < 90 -> rate_flow >= 0
  * half the tuning patients suffer a sudden deterioration (shunt +0.10 at a
    random time 30-90 min) so the hypoxaemic region is visited.
  * ADDITIONAL pass requirements (on top of the v1 criteria, which stand):
      (C) every one of R1-R4 holds on >= 99 % of the check grid (check_rules.py);
      (D) on the validation cohort with the same deterioration applied to every
          patient, the ANFIS point's median time below 90 % is no more than
          1.0 point above that of its comparator PI point.
  v2 AMENDMENT 1 (after the v2 --quick smoke test, BEFORE the full run; harder
  for ANFIS): the conventional family gains SPLIT-RANGE control, the standard
  two-actuator scheme of HFNC weaning protocols -- FiO2 is titrated by the PI
  law, and flow is weaned at w L/min per min only once filtered SpO2 >= 92 % AND
  FiO2 <= F_th (F_th in {40, 50} %), escalated at 1.0 L/min per min below 90 %.
  The validation cohort (seed 11) was used by v1; it remains a validation set.
  The final test cohort is still undrawn.

GATE for path B: can a closed-loop-optimised ANFIS controller get past the
Pareto front of a fairly tuned, filtered PI controller?

PRE-COMMITTED CRITERIA (written before any result of this script was seen,
15 Nov 2026). Evaluation on the VALIDATION cohort (seed 11, 200 patients),
noisy SpO2 (sigma 1.5 points), 2 h, 10 s step, identical actuator range AND
rate limits for every controller (2.2 %/min FiO2, 1.2 L/min per min flow, as in
the manuscript's safety table).

  Front axes : time in 92-96 % band (higher better) vs FiO2 total variation
               (lower better = steadier command).
  PI front   : grid over kp, ki, kq and a first-order SpO2 filter (0/1/2/4 min);
               each PI point is the median over the cohort.
  ANFIS front: one controller per stability weight lambda, trained ONLY on the
               tuning cohort (seed 7).

  GATE PASSES if at least one ANFIS point is NOT dominated by any PI point
  on (in-band, TV) AND, compared with the PI point closest to it in TV, it
  has (a) in-band >= PI + 2.0 points, or (b) equal-or-better in-band (within
  1.0 point) with time below 90 % reduced by >= 25 % relative.
  Otherwise the gate FAILS and path B is abandoned in favour of path A.

  AMENDMENT 1 (15 Nov 2026, after the --quick smoke test and BEFORE the full
  run; both changes make the gate HARDER for ANFIS):
   (i)  "TV" is the total variation of FiO2 PLUS that of flow. The smoke test
        showed the optimised ANFIS moving flow (weaning it to 30 L/min) while
        FiO2-only TV did not count that movement.
   (ii) the PI family gets a protocol-style flow channel in addition to the
        symmetric kq*e term: flow is weaned at w L/min per min while filtered
        SpO2 >= 92 % and escalated at 1.0 L/min per min below 90 %, w in
        {0, 0.25, 0.5, 1.0}. Without it the baseline could not wean flow, the
        lever the optimised ANFIS was found to use.
  The criteria above are otherwise unchanged.

  AMENDMENT 2 (15 Nov 2026, after the second --quick smoke test, BEFORE the full
  run; makes the gate HARDER for ANFIS): "the PI point closest to it in TV" could
  pick a badly tuned PI point. The comparator is now the BEST PI point (highest
  in-band) among all PI points whose TV is <= the ANFIS point's TV, i.e. the PI
  front at matched-or-lower command variability. If no PI point has TV <= the
  ANFIS TV, the PI point with the lowest TV is used.

  Nothing here touches the seed-42 cohort used in the manuscript, and the final
  test cohort for the paper will be a fresh, not-yet-drawn one.

Training: the simulator is written in torch and differentiated end-to-end;
loss = (1 - soft in-band) + w_hyp * soft(SpO2 < 90) + lambda * TV/100,
Adam, fresh measurement noise every iteration, initialised from the paper's
controller weights.

    anfis_pytorch/venv/bin/python revision/gate_optimize_anfis.py [--quick]
"""
import itertools
import json
import pathlib
import sys
import time

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import patient_model as pm  # noqa: E402
from anfis_model3 import MyANFIS3  # noqa: E402

OUT = ROOT / "revision"
QUICK = "--quick" in sys.argv
DT, DUR = 10.0 / 60.0, 120.0
STEPS = int(DUR / DT) + 1
NOISE = 1.5
RATE_F, RATE_Q = 2.2, 1.2
LAMBDAS = [0.0, 0.1, 0.3, 1.0] if QUICK else [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
ITERS = 25 if QUICK else 150
N_TUNE, N_VAL = (40, 60) if QUICK else (100, 200)
W_HYP = 2.0
torch.set_num_threads(8)


DET_FRAC = 0.5


def cohort(seed, n, det_frac=None):
    global DET_FRAC
    if det_frac is not None:
        DET_FRAC = det_frac
    g = np.random.default_rng(seed)
    P = {"shunt": g.uniform(0.20, 0.45, n),
         "tau_recruit": np.exp(g.uniform(np.log(8), np.log(40), n)),
         "tau_spo2": g.uniform(2.0, 5.0, n),
         "delay": np.maximum(np.round(g.uniform(20, 60, n) / 60.0 / DT), 1).astype(int),
         "fio2_0": g.uniform(50, 80, n),
         "flow_0": g.uniform(40, 60, n),
         "det_t": np.where(g.uniform(0, 1, n) < DET_FRAC, g.uniform(30, 90, n), 1e9)}
    return {k: torch.tensor(v) if k == "delay" else torch.tensor(v, dtype=torch.float32)
            for k, v in P.items()}


def spo2_inf(f, sh):
    pa = torch.clamp(f / 100.0 * (pm.PATM - pm.PH2O) - pm.PACO2 / pm.RQ, min=1.0)
    sat = 1.0 / (23400.0 / (pa ** 3 + 150.0 * pa) + 1.0)
    cc = 1.34 * pm.HB * sat + 0.003 * pa
    ca = cc - pm.AV_DIFF * sh / (1.0 - sh)
    return torch.clamp(ca / (1.34 * pm.HB), 0.0, 1.0) * 100.0


def rr_inf(s):
    return torch.clamp(28.0 - 0.6 * (s - 90.0), 12.0, 35.0)


def simulate(P, controller, noise_seed, soft=False, return_q=False):
    """Vectorised over patients. controller(ms, mr, f, q, state) -> (rate_f, rate_q)."""
    B = P["shunt"].shape[0]
    gen = torch.Generator().manual_seed(noise_seed)
    sh = P["shunt"].clone(); smin = sh * pm.SHUNT_FLOOR_FRACTION
    f = P["fio2_0"].clone(); q = P["flow_0"].clone()
    s = spo2_inf(f, sh); r = rr_inf(s)
    dmax = int(P["delay"].max())
    hs = [s] * (dmax + 1); hr = [r] * (dmax + 1)
    idx = torch.arange(B)
    S, F, Qs = [], [f], [q]
    state = {}
    for k in range(1, STEPS):
        tnow = k * DT
        hit = (P["det_t"] >= tnow - DT / 2) & (P["det_t"] < tnow + DT / 2)
        if bool(hit.any()):
            sh = torch.where(hit, torch.clamp(sh + 0.10, max=0.60), sh)
            smin = torch.where(hit, sh * pm.SHUNT_FLOOR_FRACTION, smin)
        Hs = torch.stack(hs[-(dmax + 1):], 1); Hr = torch.stack(hr[-(dmax + 1):], 1)
        ms = Hs[idx, dmax - P["delay"]] + NOISE * torch.randn(B, generator=gen)
        ms = torch.clamp(ms, 50.0, 100.0)
        mr = Hr[idx, dmax - P["delay"]]
        rf, rq = controller(ms, mr, f, q, state)
        if soft:
            rf = RATE_F * torch.tanh(rf / RATE_F); rq = RATE_Q * torch.tanh(rq / RATE_Q)
        else:
            rf = torch.clamp(rf, -RATE_F, RATE_F); rq = torch.clamp(rq, -RATE_Q, RATE_Q)
        f = torch.clamp(f + rf * DT, 21.0, 100.0)
        q = torch.clamp(q + rq * DT, 30.0, 60.0)
        wash = torch.clamp((q - 20.0) / 40.0, 0.0, 1.0)
        sh = sh - DT / P["tau_recruit"] * (sh - smin) * wash
        s = s + DT / P["tau_spo2"] * (spo2_inf(f, sh) - s)
        r = r + DT / pm.TAU_RR * (rr_inf(s) - r)
        hs.append(s); hr.append(r); S.append(s); F.append(f); Qs.append(q)
        if len(hs) > dmax + 2:
            hs.pop(0); hr.pop(0)
    if return_q:
        return torch.stack(S, 1), torch.stack(F, 1), torch.stack(Qs, 1)
    return torch.stack(S, 1), torch.stack(F, 1)


def metrics(S, F, Q):
    S = S.detach().numpy(); F = F.detach().numpy(); Q = Q.detach().numpy()
    tv_f = np.abs(np.diff(F, axis=1)).sum(1); tv_q = np.abs(np.diff(Q, axis=1)).sum(1)
    tv = tv_f + tv_q
    out = {"in_band": ((S >= 92) & (S <= 96)).mean(1) * 100,
           "below_90": (S < 90).mean(1) * 100, "below_88": (S < 88).mean(1) * 100,
           "above_96": (S > 96).mean(1) * 100, "tv": tv, "tv_fio2": tv_f, "tv_flow": tv_q,
           "mean_fio2": F.mean(1), "mean_flow": Q.mean(1)}
    return {k: float(np.median(v)) for k, v in out.items()}, out


def anfis_ctrl(cf, cq):
    def c(ms, mr, f, q, st):
        x = torch.stack([ms, mr, f], 1)
        return cf(x).squeeze(-1), cq(x).squeeze(-1)
    return c


def pi_ctrl(kp, ki, kq, tau_f, wean=0.0, f_th=None):
    def c(ms, mr, f, q, st):
        a = DT / (tau_f + DT) if tau_f > 0 else 1.0
        st["y"] = ms if "y" not in st else st["y"] + a * (ms - st["y"])
        e = 94.0 - st["y"]
        st["i"] = st.get("i", torch.zeros_like(e)) + e * DT
        rq = kq * e
        if wean > 0:
            can_wean = (st["y"] >= 92.0) if f_th is None else ((st["y"] >= 92.0) & (f <= f_th))
            rq = rq + torch.where(can_wean, -wean * torch.ones_like(e),
                                  torch.where(st["y"] < 90.0, torch.ones_like(e), torch.zeros_like(e)))
        return kp * e + ki * st["i"], rq
    return c


def load_paper(t):
    m = MyANFIS3(outname=f"rate_{t}")
    m.load_state_dict(torch.load(ROOT / "controller" / f"ctrl_{t}.pt", map_location="cpu"))
    return m


MU = 5.0
_s = torch.arange(80.0, 100.01, 1.0); _r = torch.tensor([10., 15, 20, 25, 30, 35]); _f = torch.tensor([21., 30, 40, 50, 60, 70, 80, 90, 100])
GRID = torch.stack(torch.meshgrid(_s, _r, _f, indexing="ij"), -1)  # [S,R,F,3]


def rule_penalty(cf, cq):
    x = GRID.reshape(-1, 3)
    rf = cf(x).squeeze(-1).reshape(GRID.shape[:3]); rq = cq(x).squeeze(-1).reshape(GRID.shape[:3])
    s = GRID[..., 0]; f = GRID[..., 2]
    m = 0.2   # margin, %/min or L/min per min
    p1 = torch.relu(m - rf)[(s < 90) & (f < 100)].mean()
    p2 = torch.relu(rf + m)[(s > 97) & (f > 40)].mean()
    p3 = torch.relu(rf[1:] - rf[:-1]).mean()
    p4 = torch.relu(-rq)[s < 90].mean()
    return p1 + p2 + p3 + p4


def rules_ok(cf, cq):
    with torch.no_grad():
        x = GRID.reshape(-1, 3)
        rf = cf(x).squeeze(-1).reshape(GRID.shape[:3]); rq = cq(x).squeeze(-1).reshape(GRID.shape[:3])
    s = GRID[..., 0]; f = GRID[..., 2]
    return {"R1": float((rf[(s < 90) & (f < 100)] > 0).float().mean() * 100),
            "R2": float((rf[(s > 97) & (f > 40)] < 0).float().mean() * 100),
            "R3": float(((rf[1:] - rf[:-1]) <= 1e-3).float().mean() * 100),
            "R4": float((rq[s < 90] >= 0).float().mean() * 100)}


def train(lam, tune):
    cf, cq = load_paper("fio2"), load_paper("flow")
    opt = torch.optim.Adam(list(cf.parameters()) + list(cq.parameters()), lr=0.01)
    best, best_state = float("inf"), None
    for it in range(ITERS):
        opt.zero_grad()
        S, F, Q = simulate(tune, anfis_ctrl(cf, cq), noise_seed=1000 + it, soft=True, return_q=True)
        inband = torch.sigmoid((S - 92.0) / 0.3) * torch.sigmoid((96.0 - S) / 0.3)
        hyp = torch.sigmoid((90.0 - S) / 0.3)
        tv = (torch.sqrt((F[:, 1:] - F[:, :-1]) ** 2 + 1e-6).sum(1)
              + torch.sqrt((Q[:, 1:] - Q[:, :-1]) ** 2 + 1e-6).sum(1))
        loss = (1 - inband).mean() + W_HYP * hyp.mean() + lam * tv.mean() / 100.0
        loss = loss + MU * rule_penalty(cf, cq)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(cf.parameters()) + list(cq.parameters()), 1.0)
        opt.step()
        if float(loss) < best:
            best = float(loss)
            best_state = ({k: v.clone() for k, v in cf.state_dict().items()},
                          {k: v.clone() for k, v in cq.state_dict().items()})
    cf.load_state_dict(best_state[0]); cq.load_state_dict(best_state[1])
    cf.eval(); cq.eval()
    return cf, cq, best


t0 = time.time()
tune = cohort(7, N_TUNE, det_frac=0.5)
val = cohort(11, N_VAL, det_frac=0.0)
val_det = cohort(11, N_VAL, det_frac=1.0)
VAL_NOISE = 77
res = {"criteria": "see module docstring (pre-committed)", "quick": QUICK,
       "pi": [], "anfis": [], "paper_anfis": None}

with torch.no_grad():
    S, F, Q = simulate(val, anfis_ctrl(load_paper("fio2"), load_paper("flow")), VAL_NOISE, return_q=True)
res["paper_anfis"] = metrics(S, F, Q)[0]
print("paper ANFIS (val):", {k: round(v, 1) for k, v in res["paper_anfis"].items()}, flush=True)

grid = list(itertools.product([0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
                              [0.0, 0.02], [0.0, 0.1], [0.0, 1.0, 2.0, 4.0],
                              [0.0, 0.25, 0.5, 1.0]))
grid = [g for g in grid if not (g[2] > 0 and g[4] > 0)]   # one flow channel at a time
grid = [g + (None,) for g in grid] + [g + (fth,) for g in grid if g[4] > 0 for fth in (40.0, 50.0)]
if QUICK:
    grid = [g for g in grid if g[1] == 0.0 and g[3] in (0.0, 1.0)]
with torch.no_grad():
    for kp, ki, kq, tf, w, fth in grid:
        S, F, Q = simulate(val, pi_ctrl(kp, ki, kq, tf, w, fth), VAL_NOISE, return_q=True)
        m = metrics(S, F, Q)[0]; m.update(kp=kp, ki=ki, kq=kq, filter_min=tf, wean=w, f_th=fth)
        Sd, Fd, Qd = simulate(val_det, pi_ctrl(kp, ki, kq, tf, w, fth), VAL_NOISE, return_q=True)
        m["det"] = metrics(Sd, Fd, Qd)[0]
        res["pi"].append(m)
print(f"PI grid: {len(grid)} points ({time.time() - t0:.0f} s)", flush=True)

for lam in LAMBDAS:
    cf, cq, bl = train(lam, tune)
    with torch.no_grad():
        S, F, Q = simulate(val, anfis_ctrl(cf, cq), VAL_NOISE, return_q=True)
        Sd, Fd, Qd = simulate(val_det, anfis_ctrl(cf, cq), VAL_NOISE, return_q=True)
    m = metrics(S, F, Q)[0]; m.update(lam=lam, train_loss=bl)
    m["det"] = metrics(Sd, Fd, Qd)[0]; m["rules"] = rules_ok(cf, cq)
    res["anfis"].append(m)
    torch.save({"fio2": cf.state_dict(), "flow": cq.state_dict()},
               OUT / f"gate_v2_anfis_lam{lam}{'_quick' if QUICK else ''}.pt")
    print(f"ANFIS lam={lam}: in-band {m['in_band']:.1f}  TV {m['tv']:.1f}  <90 {m['below_90']:.1f}"
          f"  <88 {m['below_88']:.1f}  meanFiO2 {m['mean_fio2']:.1f} | DET in-band {m['det']['in_band']:.1f} <90 {m['det']['below_90']:.1f}"
          f" | rules {m['rules']}  ({time.time() - t0:.0f} s)", flush=True)


# ---------------------------------------------------------------- verdict --
def dominated(a, pts):
    return any(p["in_band"] >= a["in_band"] and p["tv"] <= a["tv"] and
               (p["in_band"] > a["in_band"] or p["tv"] < a["tv"]) for p in pts)


verdicts = []
for a in res["anfis"]:
    cand = [p for p in res["pi"] if p["tv"] <= a["tv"]]
    near = (max(cand, key=lambda p: p["in_band"]) if cand
            else min(res["pi"], key=lambda p: p["tv"]))
    cond_a = a["in_band"] >= near["in_band"] + 2.0
    rel = (near["below_90"] - a["below_90"]) / near["below_90"] if near["below_90"] > 0 else 0.0
    cond_b = a["in_band"] >= near["in_band"] - 1.0 and rel >= 0.25
    cond_c = all(v >= 99.0 for v in a["rules"].values())
    cond_d = a["det"]["below_90"] <= near["det"]["below_90"] + 1.0
    ok = (not dominated(a, res["pi"])) and (cond_a or cond_b) and cond_c and cond_d
    verdicts.append({"lam": a["lam"], "dominated": dominated(a, res["pi"]),
                     "nearest_pi": {k: near[k] for k in ("kp", "ki", "kq", "filter_min", "wean", "f_th",
                                                         "in_band", "tv", "below_90")},
                     "nearest_pi_det_below90": near["det"]["below_90"],
                     "anfis_det_below90": a["det"]["below_90"], "rules": a["rules"],
                     "cond_a": cond_a, "cond_b": cond_b, "cond_c": cond_c, "cond_d": cond_d,
                     "passes": ok})
res["verdicts"] = verdicts
res["gate_passes"] = any(v["passes"] for v in verdicts)
name = "gate_v2_result_quick.json" if QUICK else "gate_v2_result.json"
(OUT / name).write_text(json.dumps(res, indent=2))

front = sorted([p for p in res["pi"] if not dominated(p, res["pi"])], key=lambda p: p["tv"])
print("\nPI Pareto front (val):")
for p in front:
    print(f"  kp={p['kp']} ki={p['ki']} kq={p['kq']} filt={p['filter_min']} wean={p['wean']} fth={p['f_th']}: "
          f"in-band {p['in_band']:.1f}  TV {p['tv']:.1f}  <90 {p['below_90']:.1f}")
print("\nverdicts:")
for v in verdicts:
    print(" ", v)
print("\nGATE", "PASSES" if res["gate_passes"] else "FAILS", f"-> wrote {OUT / name}")
