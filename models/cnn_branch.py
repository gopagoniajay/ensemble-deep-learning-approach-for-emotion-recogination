import torch
import torch.nn as nn


class MultiScaleConvBlock(nn.Module):
    """Parallel multi-scale 1D convolutions with residual connection."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        branch_ch = out_ch // 3
        rem_ch = out_ch - 2 * branch_ch
        self.b1 = nn.Conv1d(in_ch, branch_ch, kernel_size=3, padding=1)
        self.b2 = nn.Conv1d(in_ch, branch_ch, kernel_size=7, padding=3)
        self.b3 = nn.Conv1d(in_ch, rem_ch, kernel_size=15, padding=7)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU()
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        ms = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        return self.relu(self.bn(ms) + self.skip(x))


class CNNBranch(nn.Module):
    """Multi-scale 1D-CNN spatial pathway extracting local ECG/EDA morphology."""

    def __init__(self, input_channels=4, output_size=64):
        super().__init__()
        self.block1 = MultiScaleConvBlock(input_channels, 32)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.block2 = MultiScaleConvBlock(32, output_size)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.proj = nn.Sequential(
            nn.Linear(output_size * 2, output_size),
            nn.ReLU(),
        )
        self.output_size = output_size

    def forward(self, x):
        x = x.transpose(1, 2)  # [B, C, T]
        x = self.pool1(self.block1(x))
        x = self.block2(x)
        pooled = torch.cat([self.avg_pool(x).squeeze(-1), self.max_pool(x).squeeze(-1)], dim=1)
        return self.proj(pooled)
