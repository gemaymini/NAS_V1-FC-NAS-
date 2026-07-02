import os,sys
import torch
from torch import nn
# NAS-Bench-101 Style coding


class conv_operator(nn.Module):
    def __init__(self, in_channel, out_channel, stride=1,kernel_size=3):
        self.Layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size),
            nn.BatchNorm2d(in_channel),
            nn.ReLU()
        )

    def forward(self, x):
        out = self.Layers(x)
        return out

class transition_operator(nn.Module):
    def __init__(self, in_channel, out_channel):
        self.Layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.BatchNorm2d(in_channel),
            nn.ReLU(),
        )

    def forward(self, x):
        out = self.Layers(x)
        return out