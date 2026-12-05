"""GATE S (hybrid path, time-boxed): ANFIS as an interpretable signal-plausibility
supervisor wrapped around a conventional PI controller.

PRE-COMMITTED 15 Nov 2026, before any result of this script was seen.

Design. Every 10 s the measured SpO2 passes through
    raw  -> med = median of the last 5 raw readings (50 s)
    f1 = |raw - med| (points), f2 = |raw - previous raw| / dt (points/min)
    w  = sigmoid(ANFIS(f1, f2))            # trust in the raw reading, 0..1
    y  = w * raw + (1 - w) * med           # what the PI controller sees
then the SAME PI law for every arm (first-order 1-min filter, kp tuned below).
ANFIS: 2 inputs x 2 Gaussian MFs = 4 rules ("deviation small/large", "change
slow/fast"), first-order Sugeno consequents; readable as rules.

Arms (identical PI gains, identical actuator range and rate limits):
    S0  PI on raw readings
    S1  PI on median-of-5 readings  (conventional artefact rejection)
    S2  PI on ANFIS-supervised readings (proposed)

Simulator: PRIMARY = recruitment OFF (data-consistent, see mimic_shunt_dynamics);
SECONDARY = recruitment ON (the paper's). Measurement: noise sigma 1.5 always;
scenarios clean / artefact (30 s drop of 15-25 points every ~20 min, random phase)
/ deterioration (shunt +0.10 at 30-90 min).

Tuning (seed 7, 100 patients, primary simulator only): kp chosen from
{0.2,0.3,0.5,0.75,1.0} maximising median in-band under noise for S0; then the
supervisor is trained by gradient descent through the simulator on a mix of
artefact + deterioration patients with loss (1-soft in-band) + 2*soft(SpO2<90)
+ 0.1*TV/100 (lambda fixed a priori at 0.1).
Validation: seed 11, 200 patients. Final paper test cohort remains undrawn.

GATE S PASSES only if, in the PRIMARY simulator:
  (1) clean: S2 in-band >= S0 in-band - 1.0 point (supervision costs nothing);
  (2) artefact: S2 beats S1 by in-band >= +2.0 points OR time<90 reduced >= 25 %
      relative, AND S2 FiO2+flow TV <= 1.10 x S1 TV;
  (3) deterioration: S2 time<90 <= S1 time<90 + 1.0 point AND <= S0 + 1.0;
  (4) the supervisor is sane: w decreases with f1 and with f2 on >= 99 % of a grid;
and in the SECONDARY simulator condition (2) holds as well.
If it fails, the result goes to the Supplementary and the main paper is unchanged.

    anfis_pytorch/venv/bin/python revision/gate_s_safety_layer.py [--quick]
"""
import json
import pathlib
import sys
from collections import OrderedDict

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import patient_model as pm  # noqa: E402
from anfis_model3 import GaussianMF  # noqa: E402
from anfis_pytorch.anfis import AnfisNet  # noqa: E402

OUT = ROOT / "revision"
QUICK = "--quick" in sys.argv
DT, DUR = 10.0 / 60.0, 120.0
STEPS = int(DUR / DT) + 1
NOISE, RATE_F, RATE_Q = 1.5, 2.2, 1.2
N_TUNE, N_VAL, ITERS = (30, 60, 20) if QUICK else (100, 200, 120)
torch.set_num_threads(8)


class Supervisor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        inv = [("dev", OrderedDict({"small": GaussianMF(0.0, 3.0), "large": GaussianMF(15.0, 6.0)})),
               ("rate", OrderedDict({"slow": GaussianMF(0.0, 10.0), "fast": GaussianMF(60.0, 30.0)}))]
        self.net = AnfisNet("SpO2 reading plausibility", inv, ["trust_logit"], hybrid=False)
        with torch.no_grad():                    # start near "trust everything"
            for p in self.net.layer["consequent"].parameters():
                p.zero_()
            self.net.layer["consequent"].coeff[:, :, -1] = 4.0

    def forward(self, f1, f2):
        return torch.sigmoid(self.net(torch.stack([f1, f2], 1)).squeeze(-1))


def cohort(seed, n, det_frac=0.0):
    g = np.random.default_rng(seed)
    P = {"shunt": g.uniform(0.20, 0.45, n), "tau_recruit": np.exp(g.uniform(np.log(8), np.log(40), n)),
         "tau_spo2": g.uniform(2.0, 5.0, n),
         "delay": np.maximum(np.round(g.uniform(20, 60, n) / 60.0 / DT), 1).astype(int),
         "fio2_0": g.uniform(50, 80, n), "flow_0": g.uniform(40, 60, n),
         "det_t": np.where(g.uniform(0, 1, n) < det_frac, g.uniform(30, 90, n), 1e9),
         "art_phase": g.uniform(0, 20, n)}
    return {k: torch.tensor(v) if k == "delay" else torch.tensor(v, dtype=torch.float32) for k, v in P.items()}


def spo2_inf(f, sh):
    pa = torch.clamp(f / 100.0 * (pm.PATM - pm.PH2O) - pm.PACO2 / pm.RQ, min=1.0)
    sat = 1.0 / (23400.0 / (pa ** 3 + 150.0 * pa) + 1.0)
    ca = 1.34 * pm.HB * sat + 0.003 * pa - pm.AV_DIFF * sh / (1.0 - sh)
    return torch.clamp(ca / (1.34 * pm.HB), 0.0, 1.0) * 100.0


def simulate(P, mode, kp, sup=None, artefact=False, noise_seed=0, floor=1.0, soft=False):
    B = P["shunt"].shape[0]
    gen = torch.Generator().manual_seed(noise_seed)
    sh = P["shunt"].clone(); smin = sh * floor
    f = P["fio2_0"].clone(); q = P["flow_0"].clone()
    s = spo2_inf(f, sh)
    dmax = int(P["delay"].max()); hs = [s] * (dmax + 1)
    idx = torch.arange(B)
    raw_hist = [s] * 5; y_f = s.clone()
    S, F, Qs, W = [], [f], [q], []
    for k in range(1, STEPS):
        tnow = k * DT
        hit = (P["det_t"] >= tnow - DT / 2) & (P["det_t"] < tnow + DT / 2)
        if bool(hit.any()):
            sh = torch.where(hit, torch.clamp(sh + 0.10, max=0.60), sh)
            smin = torch.where(hit, sh * floor, smin)
        Hs = torch.stack(hs[-(dmax + 1):], 1)
        raw = Hs[idx, dmax - P["delay"]] + NOISE * torch.randn(B, generator=gen)
        if artefact:
            in_art = ((tnow + P["art_phase"]) % 20.0) < 0.5
            drop = 15.0 + 10.0 * torch.rand(B, generator=gen)
            raw = raw - in_art.float() * drop
        raw = torch.clamp(raw, 50.0, 100.0)
        prev = raw_hist[-1]
        raw_hist = raw_hist[1:] + [raw]
        med = torch.stack(raw_hist, 1).median(1).values
        if mode == "S0":
            y = raw
        elif mode == "S1":
            y = med
        else:
            w = sup((raw - med).abs(), (raw - prev).abs() / DT)
            y = w * raw + (1 - w) * med
            W.append(w)
        a = DT / (1.0 + DT)
        y_f = y_f + a * (y - y_f)
        e = 94.0 - y_f
        rf, rq = kp * e, torch.zeros_like(e)
        if soft:
            rf = RATE_F * torch.tanh(rf / RATE_F)
        else:
            rf = torch.clamp(rf, -RATE_F, RATE_F)
        f = torch.clamp(f + rf * DT, 21.0, 100.0); q = torch.clamp(q + rq * DT, 30.0, 60.0)
        wash = torch.clamp((q - 20.0) / 40.0, 0.0, 1.0)
        sh = sh - DT / P["tau_recruit"] * (sh - smin) * wash
        s = s + DT / P["tau_spo2"] * (spo2_inf(f, sh) - s)
        hs.append(s); S.append(s); F.append(f); Qs.append(q)
        if len(hs) > dmax + 2:
            hs.pop(0)
    return torch.stack(S, 1), torch.stack(F, 1), torch.stack(Qs, 1)


def metrics(S, F, Q):
    S, F, Q = (x.detach().numpy() for x in (S, F, Q))
    tv = np.abs(np.diff(F, axis=1)).sum(1) + np.abs(np.diff(Q, axis=1)).sum(1)
    return {"in_band": float(np.median(((S >= 92) & (S <= 96)).mean(1) * 100)),
            "below_90": float(np.median((S < 90).mean(1) * 100)),
            "below_90_mean": float(((S < 90).mean(1) * 100).mean()),
            "tv": float(np.median(tv))}


def sanity(sup):
    f1 = torch.linspace(0, 30, 31); f2 = torch.linspace(0, 150, 31)
    G1, G2 = torch.meshgrid(f1, f2, indexing="ij")
    with torch.no_grad():
        w = sup(G1.reshape(-1), G2.reshape(-1)).reshape(31, 31)
    d1 = (w[1:, :] - w[:-1, :] <= 1e-4).float().mean() * 100
    d2 = (w[:, 1:] - w[:, :-1] <= 1e-4).float().mean() * 100
    return {"w_nonincreasing_in_dev_pct": float(d1), "w_nonincreasing_in_rate_pct": float(d2),
            "w_at_0_0": float(w[0, 0]), "w_at_dev20_rate120": float(w[20, 24])}


tune = cohort(7, N_TUNE)
tune_mix = cohort(7, N_TUNE, det_frac=0.5)
val = {"clean": (cohort(11, N_VAL), False), "artefact": (cohort(11, N_VAL), True),
       "deterioration": (cohort(11, N_VAL, det_frac=1.0), False)}

# 1. kp for S0 on the tuning cohort (primary simulator)
best_kp, best = None, -1
with torch.no_grad():
    for kp in (0.2, 0.3, 0.5, 0.75, 1.0):
        m = metrics(*simulate(tune, "S0", kp, noise_seed=5))
        if m["in_band"] > best:
            best, best_kp = m["in_band"], kp
print(f"kp tuned on S0 (primary sim): {best_kp} (tune in-band {best:.1f})", flush=True)

# 2. train the supervisor
sup = Supervisor()
opt = torch.optim.Adam(sup.parameters(), lr=0.02)
for it in range(ITERS):
    opt.zero_grad()
    S, F, Q = simulate(tune_mix, "S2", best_kp, sup, artefact=True, noise_seed=100 + it, soft=True)
    inband = torch.sigmoid((S - 92) / 0.3) * torch.sigmoid((96 - S) / 0.3)
    hyp = torch.sigmoid((90 - S) / 0.3)
    tv = torch.sqrt((F[:, 1:] - F[:, :-1]) ** 2 + 1e-6).sum(1)
    loss = (1 - inband).mean() + 2.0 * hyp.mean() + 0.1 * tv.mean() / 100
    loss.backward(); opt.step()
sup.eval()
san = sanity(sup)
print("supervisor sanity:", {k: round(v, 3) for k, v in san.items()}, flush=True)
torch.save(sup.state_dict(), OUT / f"gate_s_supervisor{'_quick' if QUICK else ''}.pt")

# 3. validation
res = {"kp": best_kp, "sanity": san, "quick": QUICK, "results": {}}
with torch.no_grad():
    for simname, floor in (("primary_norecruit", 1.0), ("secondary_recruit", pm.SHUNT_FLOOR_FRACTION)):
        res["results"][simname] = {}
        for sc, (P, art) in val.items():
            res["results"][simname][sc] = {arm: metrics(*simulate(P, arm, best_kp, sup, art, 77, floor))
                                           for arm in ("S0", "S1", "S2")}
            r = res["results"][simname][sc]
            print(f"{simname:<18} {sc:<13} " + " | ".join(
                f"{a}: in {r[a]['in_band']:5.1f} <90 {r[a]['below_90_mean']:5.2f} TV {r[a]['tv']:6.1f}"
                for a in ("S0", "S1", "S2")), flush=True)


def cond2(r):
    s1, s2 = r["S1"], r["S2"]
    rel = (s1["below_90_mean"] - s2["below_90_mean"]) / s1["below_90_mean"] if s1["below_90_mean"] > 0 else 0
    return ((s2["in_band"] >= s1["in_band"] + 2.0) or rel >= 0.25) and s2["tv"] <= 1.10 * s1["tv"]


P_ = res["results"]["primary_norecruit"]; S_ = res["results"]["secondary_recruit"]
c = {"1_clean_no_cost": P_["clean"]["S2"]["in_band"] >= P_["clean"]["S0"]["in_band"] - 1.0,
     "2_artefact_beats_median": cond2(P_["artefact"]),
     "3_deterioration_safe": (P_["deterioration"]["S2"]["below_90_mean"] <= P_["deterioration"]["S1"]["below_90_mean"] + 1.0
                              and P_["deterioration"]["S2"]["below_90_mean"] <= P_["deterioration"]["S0"]["below_90_mean"] + 1.0),
     "4_supervisor_sane": san["w_nonincreasing_in_dev_pct"] >= 99 and san["w_nonincreasing_in_rate_pct"] >= 99,
     "2b_artefact_secondary": cond2(S_["artefact"])}
res["conditions"] = c
res["gate_s_passes"] = all(c.values())
(OUT / ("gate_s_result_quick.json" if QUICK else "gate_s_result.json")).write_text(json.dumps(res, indent=2))
print("conditions:", c)
print("GATE S", "PASSES" if res["gate_s_passes"] else "FAILS")
