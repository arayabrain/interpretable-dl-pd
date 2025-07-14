import torch
from torch import nn


class MLPClassifier(nn.Module):
    def __init__(self, in_dim, out_dim, hid_dim=128, num_layers=3):
        super(MLPClassifier, self).__init__()

        layers = []
        layers.append(nn.Linear(in_dim, hid_dim))
        layers.append(nn.ReLU())
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hid_dim, hid_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hid_dim, out_dim))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
