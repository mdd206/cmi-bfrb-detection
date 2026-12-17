"""Sequence models of the report.

ProbeCNN1D      one Conv1d layer + a pooling method   (Tables 4.3, B.2)
IMUModel        1D-CNN or CNN-BiLSTM on IMU           (Tables 4.4, 4.5)
EarlyFusionCNN  one branch over all sensors           (Table 5.3)
ThreeBranchCNN  IMU / ToF / thermal branches          (Tables 5.3-5.5)

Changing the order in which layers are created changes the initial weights of a given seed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from sequence.layers import (
    ConvBranch, head_tail_pool, masked_avg_pool, masked_mean, modality_dropout, run_bilstm,
)

POOLS = ["gap", "masked_gap", "avg_max", "tail_only", "head_tail", "head_mid_tail"]


def padding_mask(x):
    """1.0 on real steps (padded steps are 0 in every channel after z-scoring)."""
    return (x != 0).any(dim=1, keepdim=True).float()


class ProbeCNN1D(nn.Module):
    """One Conv1d layer followed by one of the pooling methods in POOLS."""

    def __init__(self, n_inputs, n_classes, kernel_size=3, channels=128, pool="head_tail",
                 tail_len=32, dropout=0.3):
        super().__init__()
        self.pool = pool
        self.tail_len = tail_len
        self.conv = nn.Conv1d(n_inputs, channels, kernel_size, padding=kernel_size // 2)
        n_parts = {"avg_max": 2, "head_tail": 2, "head_mid_tail": 3}.get(pool, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_parts * channels, n_classes)

    def forward(self, x):
        mask = padding_mask(x)
        h = F.relu(self.conv(x))
        t = self.tail_len
        if self.pool == "gap":  # mean over every step, padding included
            z = h.mean(dim=2)
        elif self.pool == "masked_gap":
            z = masked_mean(h, mask)
        elif self.pool == "avg_max":
            z = torch.cat([masked_mean(h, mask), h.masked_fill(mask == 0, -1e9).max(dim=2).values], dim=1)
        elif self.pool == "tail_only":
            z = masked_mean(h[:, :, -t:], mask[:, :, -t:])
        elif self.pool == "head_tail":
            z = head_tail_pool(h, mask, t)
        elif self.pool == "head_mid_tail":
            half = t // 2
            z = torch.cat([
                masked_mean(h[:, :, :-t], mask[:, :, :-t]),
                masked_mean(h[:, :, -t:-half], mask[:, :, -t:-half]),
                masked_mean(h[:, :, -half:], mask[:, :, -half:]),
            ], dim=1)
        else:
            raise ValueError(f"Unknown pool: {self.pool}")
        return self.fc(self.dropout(z))


class IMUModel(nn.Module):
    """Conv1d backbone -> head_tail -> linear layer.
    With bilstm_hidden > 0, steps are averaged in groups of pool_stride and go through a BiLSTM first."""

    def __init__(self, n_inputs, n_classes, channels=(128, 256), kernel_size=3, block_dropout=0.2,
                 maxpool=False, bilstm_hidden=0, pool_stride=2, tail_len=32, dropout=0.3):
        super().__init__()
        self.tail_len = tail_len
        self.pool_stride = pool_stride
        self.backbone = ConvBranch(n_inputs, channels, kernel_size, block_dropout, maxpool)
        out_ch = self.backbone.out_channels
        self.rnn = None
        if bilstm_hidden > 0:
            self.rnn = nn.LSTM(out_ch, bilstm_hidden, batch_first=True, bidirectional=True)
            out_ch = 2 * bilstm_hidden
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * out_ch, n_classes)

    def forward(self, x):
        h, mask = self.backbone(x, padding_mask(x))
        tail_len = self.tail_len * mask.shape[2] // x.shape[2]  # shorter after MaxPool
        if self.rnn is not None:
            h, mask = masked_avg_pool(h, mask, self.pool_stride)
            tail_len = max(tail_len // self.pool_stride, 1)
            # Same memory layout as the reported runs (it changes the summation order in head_tail)
            h = run_bilstm(self.rnn, h, mask).contiguous()
        return self.fc(self.dropout(head_tail_pool(h, mask, tail_len)))


class ToF2DBranch(nn.Module):
    """Conv2d (3x3, stride 2) on the 5 x 8 x 8 grid of each real step, flattened and joined
    with the 5 broken flags, then optional Conv1d layers over time."""

    def __init__(self, conv2d=(16, 32), channels=(), kernel_size=3, valid_mask=False, block_dropout=0.2):
        super().__init__()
        self.valid_mask = valid_mask
        in_ch = 10 if valid_mask else 5
        self.convs2d = nn.ModuleList()
        size = 8
        for out_ch in conv2d:
            stride = 2 if size > 1 else 1
            self.convs2d.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1))
            size = (size + 1) // 2 if stride == 2 else size
            in_ch = out_ch
        self.spatial_drop = nn.Dropout1d(block_dropout) if block_dropout > 0 else nn.Identity()
        n_flat = in_ch * size * size + 5
        self.temporal = ConvBranch(n_flat, channels, kernel_size, block_dropout) if channels else None
        self.out_channels = self.temporal.out_channels if channels else n_flat

    def forward(self, x, mask):
        b, _, t_len = x.shape
        # 2D convs on real steps only
        active = mask.squeeze(1).reshape(-1) > 0.0
        z = x[:, :320, :].transpose(1, 2).reshape(b * t_len, 5, 8, 8)[active]
        if self.valid_mask:  # extra binary channel: pixel sees an object
            z = torch.cat([z, (z > 0.0).float()], dim=1)
        for conv in self.convs2d:
            z = F.relu(conv(z))
        z = z.flatten(1)
        out = z.new_zeros(b * t_len, z.shape[1])
        out[active] = z
        h = self.spatial_drop(out.view(b, t_len, -1).transpose(1, 2))
        h = torch.cat([h, x[:, 320:, :] * mask], dim=1)
        if self.temporal is not None:
            return self.temporal(h, mask)
        return h, mask


class EarlyFusionCNN(nn.Module):
    """One Conv1d backbone over the concatenated IMU, ToF and thermal channels."""

    def __init__(self, n_imu, n_tof, n_thm, n_classes, channels=(128, 256), kernel_size=3,
                 tail_len=32, dropout=0.3, block_dropout=0.2, mod_drop=0.0):
        super().__init__()
        self.tail_len = tail_len
        self.mod_drop = mod_drop
        self.branch = ConvBranch(n_imu + n_tof + n_thm, channels, kernel_size, block_dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * self.branch.out_channels, n_classes)

    def forward(self, x_imu, x_tof, x_thm, mask, has_tof, has_thm):
        has_tof, has_thm = modality_dropout(has_tof, has_thm, self.mod_drop, self.training)
        x = torch.cat([x_imu, x_tof * has_tof[:, None, None], x_thm * has_thm[:, None, None]], dim=1)
        h, _ = self.branch(x, mask)
        return self.fc(self.dropout(head_tail_pool(h, mask, self.tail_len)))


class ThreeBranchCNN(nn.Module):
    """Separate IMU, ToF and thermal branches. ToF and thermal outputs are multiplied by
    has_tof / has_thm, then fused by head_tail (or by a shared BiLSTM + head_tail)."""

    def __init__(self, n_imu, n_tof, n_thm, n_classes, imu_channels=(128, 256), tof_channels=(),
                 thm_channels=(32, 64), kernel_size=3, tof_mode="raw2d", tof_conv2d=(16, 32),
                 tof_valid_mask=False, bilstm_hidden=0, pool_stride=2, tail_len=32, dropout=0.3,
                 block_dropout=0.2, mod_drop=0.5):
        super().__init__()
        self.tail_len = tail_len
        self.pool_stride = pool_stride
        self.mod_drop = mod_drop

        self.imu_branch = ConvBranch(n_imu, imu_channels, kernel_size, block_dropout)
        if tof_mode == "raw2d":
            self.tof_branch = ToF2DBranch(tof_conv2d, tof_channels, kernel_size, tof_valid_mask, block_dropout)
        else:
            self.tof_branch = ConvBranch(n_tof, tof_channels, kernel_size, block_dropout)
        self.thm_branch = ConvBranch(n_thm, thm_channels, kernel_size, block_dropout)
        total = self.imu_branch.out_channels + self.tof_branch.out_channels + self.thm_branch.out_channels

        self.rnn = None
        if bilstm_hidden > 0:
            self.rnn = nn.LSTM(total + 2, bilstm_hidden, batch_first=True, bidirectional=True)
            fc_in = 2 * (2 * bilstm_hidden)
        else:
            fc_in = 2 * total + 2  # + [has_tof, has_thm]
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(fc_in, n_classes)

    def _branch(self, branch, x, mask, present, like):
        # At evaluation, skip a branch when no sample in the batch has that sensor
        if not self.training and not present.any():
            return like.new_zeros(like.shape[0], branch.out_channels, like.shape[2])
        h, _ = branch(x, mask)
        return h * present[:, None, None]

    def forward(self, x_imu, x_tof, x_thm, mask, has_tof, has_thm):
        has_tof, has_thm = modality_dropout(has_tof, has_thm, self.mod_drop, self.training)
        h_imu, _ = self.imu_branch(x_imu, mask)
        h_tof = self._branch(self.tof_branch, x_tof, mask, has_tof, h_imu)
        h_thm = self._branch(self.thm_branch, x_thm, mask, has_thm, h_imu)
        flags = torch.stack([has_tof, has_thm], dim=1)

        if self.rnn is None:
            feat = torch.cat([head_tail_pool(h, mask, self.tail_len) for h in (h_imu, h_tof, h_thm)]
                             + [flags], dim=1)
        else:
            flags_t = flags.unsqueeze(-1).expand(-1, -1, h_imu.shape[2]) * mask
            h, mask_r = masked_avg_pool(torch.cat([h_imu, h_tof, h_thm, flags_t], dim=1), mask, self.pool_stride)
            h = run_bilstm(self.rnn, h, mask_r)
            feat = head_tail_pool(h, mask_r, max(1, self.tail_len // self.pool_stride))
        return self.fc(self.dropout(feat))
