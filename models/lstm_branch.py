import torch
import torch.nn as nn


class LSTMBranch(nn.Module):
    """Bidirectional 2-layer LSTM temporal pathway."""

    def __init__(self, input_size=4, hidden_size=64, num_layers=2, bidirectional=False):
        super().__init__()
        self.bidirectional = bidirectional
        self.out_dim = hidden_size * (2 if bidirectional else 1)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.25 if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

    def forward(self, x):
        output, (h_n, _) = self.lstm(x)
        if self.bidirectional:
            last_hidden = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            last_hidden = h_n[-1]
        return output, last_hidden
