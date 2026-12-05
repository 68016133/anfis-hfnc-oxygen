# Gate v2 — Amendment 2 (written 15 Nov 2026 while the full v2 run was still training; no v2 result seen)

Finding that triggered it (mimic_shunt_dynamics.py, TRAIN split only, 61,329 hour-pairs, 2,036 patients):
real HFNC data show no detectable reduction in model-inferred shunt with higher flow
(coef of washout +0.011, p = 0.21; interaction -0.027, p = 0.35), whereas the simulator assumes
about -0.11 per hour at full washout. The flow-recruitment term is therefore not supported.

Added requirement (E): any ANFIS point counted as passing must ALSO satisfy criteria (A or B), (C) and
(D) when the validation evaluation is repeated with recruitment switched off
(SHUNT_FLOOR_FRACTION = 1.0, i.e. flow has no effect on shunt), against the PI family re-evaluated in
that same simulator. Script: gate_v2_norecruit.py. Gate v2 passes only if (A|B)&C&D hold in the original
simulator AND (A|B)&D hold in the no-recruitment simulator for the SAME lambda.
