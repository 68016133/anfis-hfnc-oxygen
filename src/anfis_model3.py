"""Three-input ANFIS: (SpO2, RR, current FiO2) -> one adjustment rate.

The two-input MyANFIS in anfis_model.py maps (SpO2, RR) to an absolute setting.
That cannot act as a controller: SpO2 alone does not determine oxygen
requirement, so the map cannot distinguish a patient at 90% on 66% FiO2 (needs
more) from one at 90% on 30% FiO2 (needs little). Adding the current setting is
the same information clinicians use through the SpO2/FiO2 and ROX indices.

Two MFs per input give 2^3 = 8 rules.
"""
from collections import OrderedDict
import torch
import torch.nn as nn
from anfis_pytorch.anfis import AnfisNet


class GaussianMF(nn.Module):
    def __init__(self, mu, sigma):
        super().__init__()
        self.mu = nn.Parameter(torch.tensor([mu], dtype=torch.float32))
        self.sigma = nn.Parameter(torch.tensor([sigma], dtype=torch.float32))

    def forward(self, x):
        return torch.exp(-0.5 * ((x - self.mu) / self.sigma) ** 2)


class MyANFIS3(nn.Module):
    def __init__(self, outname="rate"):
        super().__init__()
        invardefs = [
            # Two MFs on SpO2, deliberately. A third MF centred on the target
            # band lets the network reproduce the hold region of the reference
            # rule almost exactly, and that version fits the rule better
            # (rate RMSE 0.173 vs 0.275) but controls worse (53.6% vs 73.3% of
            # the window in band, and it loses in all twelve cohort patients).
            # With two MFs the dead band is smoothed into proportional action,
            # so the controller keeps steering towards the middle of the band
            # instead of stopping inside it. Fidelity to the clinical rule is
            # not the objective here; closed-loop behaviour is. See ablation.py.
            ("SpO2", OrderedDict({"low": GaussianMF(88.0, 4.0),
                                  "normal": GaussianMF(96.0, 4.0)})),
            ("RR", OrderedDict({"low": GaussianMF(15.0, 5.0),
                                "high": GaussianMF(26.0, 5.0)})),
            ("FiO2", OrderedDict({"low": GaussianMF(35.0, 15.0),
                                  "high": GaussianMF(75.0, 15.0)})),
        ]
        self.model = AnfisNet(description="SpO2, RR, FiO2 -> adjustment rate",
                              invardefs=invardefs, outvarnames=[outname],
                              hybrid=False)

    def forward(self, x):
        return self.model(x)
