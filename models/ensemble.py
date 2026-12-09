import torch
import torch.nn as nn
from models.cnn_branch import CNNBranch
from models.lstm_branch import LSTMBranch


class SelfAttention(nn.Module):
    """Additive temporal self-attention over BiLSTM hidden states."""

    def __init__(self, hidden_size=128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, encoder_outputs):
        scores = self.attn(encoder_outputs)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(encoder_outputs * weights, dim=1)
        return context, weights.squeeze(-1)


class EnsembleModel(nn.Module):
    """
    Multi-Scale CNN + Bidirectional LSTM + Self-Attention over 4 derived
    ECG+EDA channels: [ECG_bp, HR_BPM, EDA_lp, EDA_phasic].
    """

    def __init__(self, num_classes=3, variant="joint_fusion", in_channels=4):
        super().__init__()
        self.variant = variant
        self.in_channels = in_channels

        if variant == "joint_fusion":
            self.cnn = CNNBranch(input_channels=in_channels, output_size=64)
            self.lstm = LSTMBranch(input_size=in_channels, hidden_size=64, num_layers=2, bidirectional=False)
            self.attention = SelfAttention(hidden_size=self.lstm.out_dim)
            fusion_dim = 64 + self.lstm.out_dim
        elif variant in ("dual_stream", "dual_no_attn"):
            ecg_ch = 2 if in_channels >= 4 else 1
            eda_ch = in_channels - ecg_ch
            self.cnn = CNNBranch(input_channels=ecg_ch, output_size=64)
            self.lstm = LSTMBranch(input_size=eda_ch, hidden_size=64, num_layers=2, bidirectional=False)
            self.attention = SelfAttention(hidden_size=self.lstm.out_dim) if variant == "dual_stream" else None
            fusion_dim = 64 + self.lstm.out_dim
        elif variant == "ecg_only":
            ecg_ch = 2 if in_channels >= 4 else 1
            self.cnn = CNNBranch(input_channels=ecg_ch, output_size=64)
            self.lstm = None
            self.attention = None
            fusion_dim = 64
        elif variant == "eda_only":
            eda_ch = 2 if in_channels >= 4 else 1
            self.cnn = None
            self.lstm = LSTMBranch(input_size=eda_ch, hidden_size=64, num_layers=2, bidirectional=False)
            self.attention = SelfAttention(hidden_size=self.lstm.out_dim)
            fusion_dim = self.lstm.out_dim
        else:
            raise ValueError(f"Unknown variant: {variant}")

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes),
        )

    def forward(self, x, return_attention=False):
        attn_weights = None
        ecg_slice = x[:, :, :2] if self.in_channels >= 4 else x[:, :, 0:1]
        eda_slice = x[:, :, 2:] if self.in_channels >= 4 else x[:, :, 1:2]

        if self.variant == "ecg_only":
            features = self.cnn(ecg_slice)
        elif self.variant == "eda_only":
            lstm_seq, _ = self.lstm(eda_slice)
            features, attn_weights = self.attention(lstm_seq)
        elif self.variant == "dual_no_attn":
            cnn_out = self.cnn(ecg_slice)
            _, lstm_last = self.lstm(eda_slice)
            features = torch.cat((cnn_out, lstm_last), dim=1)
        elif self.variant == "dual_stream":
            cnn_out = self.cnn(ecg_slice)
            lstm_seq, _ = self.lstm(eda_slice)
            lstm_ctx, attn_weights = self.attention(lstm_seq)
            features = torch.cat((cnn_out, lstm_ctx), dim=1)
        elif self.variant == "joint_fusion":
            cnn_out = self.cnn(x)
            lstm_seq, _ = self.lstm(x)
            lstm_ctx, attn_weights = self.attention(lstm_seq)
            features = torch.cat((cnn_out, lstm_ctx), dim=1)

        logits = self.classifier(features)
        if return_attention:
            return logits, attn_weights
        return logits
