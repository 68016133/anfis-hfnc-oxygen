from collections import OrderedDict
import torch.nn as nn
import torch
from anfis_pytorch.anfis import AnfisNet

class MyANFIS(nn.Module):
    def __init__(self):
        super(MyANFIS, self).__init__()

        # GaussianMF ในตัวอย่าง
        class GaussianMF(nn.Module):
            def __init__(self, mu, sigma):
                super().__init__()
                self.mu = nn.Parameter(torch.tensor([mu], dtype=torch.float32))
                self.sigma = nn.Parameter(torch.tensor([sigma], dtype=torch.float32))

            def forward(self, x):
                return torch.exp(-0.5 * ((x - self.mu) / self.sigma) ** 2)


        invardefs = [
            ('SpO2', OrderedDict({
                'low': GaussianMF(85, 5),
                'normal': GaussianMF(95, 5),
            })),
            ('RR', OrderedDict({
                'low': GaussianMF(8, 2),
                'normal': GaussianMF(18, 3),
            })),
        ]

        outvarnames = ['Airflow']

        self.model = AnfisNet(
            description="ANFIS for SpO2 & RR → Airflow",
            invardefs=invardefs,   # เป็น OrderedDict ของ MF!
            outvarnames=outvarnames,
            hybrid=False
        )


    def forward(self, x):
        return self.model(x)
