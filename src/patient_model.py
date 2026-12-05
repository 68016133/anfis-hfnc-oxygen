"""Simulated patient for the closed-loop evaluation.

Shared by every simulator so the controllers are compared on identical
physiology.

WHAT THE MANUSCRIPT SPECIFIES (Sec. II-F)
    d SpO2/dt = (1/tau) * (SpO2_inf(FiO2) - SpO2),  tau = 2-5 min
    measurement delay 20-60 s

WHAT IT LEAVES UNDEFINED (built here from textbook physiology)
  SpO2_inf(FiO2) is named but never given a form. It is derived as
    alveolar gas equation -> shunt equation -> Severinghaus inverse ODC,
  with the shunt fraction the single free parameter, set so the manuscript's
  own initial state (SpO2 90% on FiO2 66%) is reproduced. Nothing is fitted to
  a desired outcome.

  Effect of flow. The manuscript models SpO2 as a function of FiO2 only, which
  would make the delivered flow therapeutically inert -- an odd premise for a
  high-flow paper. HFNC improves oxygenation beyond its FiO2 through dead-space
  washout, a modest PEEP effect and alveolar recruitment, which is the effect
  the cited HFNC literature reports. That is represented here by letting the
  shunt fraction fall towards a floor at a rate set by the delivered flow:

      d s/dt = -(1/tau_rec) * (s - s_min) * washout(Q)
      washout(Q) = clip((Q - 20) / 40, 0, 1)

  so 60 L/min recruits at full rate, 20 L/min not at all. tau_rec = 20 min and
  a 40% relative reduction floor are order-of-magnitude clinical estimates.

  ⚠️ These recruitment parameters are the least certain part of the model and
  should be reviewed by the consulting physicians before any result that
  depends on them is reported.
"""
import numpy as np
from scipy.optimize import brentq

PATM, PH2O, PACO2, RQ = 760.0, 47.0, 40.0, 0.8
HB, AV_DIFF = 12.0, 5.0

SPO2_BASELINE, FIO2_BASELINE = 90.0, 66.0
Q0, RR0 = 48.0, 28.0

TAU_SPO2, TAU_RR, SENSOR_DELAY = 3.0, 5.0, 0.5
TAU_RECRUIT = 20.0          # min
SHUNT_FLOOR_FRACTION = 0.60  # shunt can fall to 60% of its initial value


def sat(pao2):
    return 1.0 / (23400.0 / (pao2 ** 3 + 150.0 * pao2) + 1.0)


def spo2_inf(fio2_pct, shunt):
    pa = max(fio2_pct / 100.0 * (PATM - PH2O) - PACO2 / RQ, 1.0)
    cc = 1.34 * HB * sat(pa) + 0.003 * pa
    ca = cc - AV_DIFF * shunt / (1.0 - shunt)
    return float(np.clip(np.clip(ca / (1.34 * HB), 0.0, 1.0) * 100.0, 0.0, 100.0))


SHUNT0 = brentq(lambda s: spo2_inf(FIO2_BASELINE, s) - SPO2_BASELINE, 0.01, 0.60)
SHUNT_MIN = SHUNT0 * SHUNT_FLOOR_FRACTION


def washout(q):
    return float(np.clip((q - 20.0) / 40.0, 0.0, 1.0))


def rr_inf(spo2):
    return float(np.clip(28.0 - 0.6 * (spo2 - 90.0), 12.0, 35.0))


def step(state, fio2, q, dt):
    """Advance one step. state = (spo2, rr, shunt)."""
    spo2, rr, shunt = state
    shunt = shunt - dt / TAU_RECRUIT * (shunt - SHUNT_MIN) * washout(q)
    spo2 = spo2 + dt / TAU_SPO2 * (spo2_inf(fio2, shunt) - spo2)
    rr = rr + dt / TAU_RR * (rr_inf(spo2) - rr)
    return (spo2, rr, shunt)


def initial_state():
    return (SPO2_BASELINE, RR0, SHUNT0)
