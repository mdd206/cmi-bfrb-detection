"""Multimodal 1D CNN architectures (Early Fusion & Three-Branch CNN / CNN+BiLSTM) with Modality Dropout."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def head_tail_pool(h, mask, tail_len):
    """Separate masked average over the Head (transition) and last tail_len steps (gesture)."""
    h_head, m_head = h[:, :, :-tail_len], mask[:, :, :-tail_len]
    h_tail, m_tail = h[:, :, -tail_len:], mask[:, :, -tail_len:]
    head = (h_head * m_head).sum(dim=2) / m_head.sum(dim=2).clamp(min=1.0)
    tail = (h_tail * m_tail).sum(dim=2) / m_tail.sum(dim=2).clamp(min=1.0)
    return torch.cat([head, tail], dim=1)


def apply_modality_dropout(has_tof, has_thm, mod_drop, training):
    """Randomly drop both ToF and THM together per sample during training (binary 0/1, no 1/(1-p) scaling)."""
    if training and mod_drop > 0.0:
        keep = (torch.rand_like(has_tof) >= mod_drop).float()
        has_tof = has_tof * keep
        has_thm = has_thm * keep
    return has_tof, has_thm


class ConvBranch(nn.Module):
    """1D CNN backbone matching cnn1d_v2 (keeps left-padded steps at 0 across layers)."""

    def __init__(self, n_inputs, channels, kernel_size=3, block_dropout=0.2):
        super().__init__()
        self.convs = nn.ModuleList()
        in_ch = n_inputs
        for out_ch in channels:
            self.convs.append(nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2))
            in_ch = out_ch
        self.out_channels = in_ch
        self.block_drop = nn.Dropout1d(block_dropout) if block_dropout > 0 else nn.Identity()

    def forward(self, x, mask):
        h = x
        for conv in self.convs:
            h = F.relu(conv(h)) * mask
            h = self.block_drop(h)
        return h


class ToF2DBranch(nn.Module):
    """Per-step 2D CNN over raw 5x8x8 ToF grids (C_in=5) followed by temporal 1D ConvBranch."""

    def __init__(
        self,
        tof_conv2d=(16, 32),
        tof_channels=(32, 64),
        kernel_size=3,
        use_valid_mask=False,
        block_dropout=0.2,
    ):
        super().__init__()
        self.use_valid_mask = use_valid_mask
        in_ch = 10 if use_valid_mask else 5

        self.convs2d = nn.ModuleList()
        spatial_size = 8
        for out_ch in tof_conv2d:
            stride = 2 if spatial_size > 1 else 1
            self.convs2d.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1))
            if stride == 2:
                spatial_size = (spatial_size + 1) // 2
            in_ch = out_ch

        spatial_out = in_ch * spatial_size * spatial_size
        self.spatial_drop = nn.Dropout1d(block_dropout) if block_dropout > 0 else nn.Identity()

        in_temporal = spatial_out + 5  # +5 for tof_1..5_broken flags
        if len(tof_channels) > 0:
            self.temporal = ConvBranch(in_temporal, tof_channels, kernel_size, block_dropout)
            self.out_channels = self.temporal.out_channels
        else:
            self.temporal = None
            self.out_channels = in_temporal

    def forward(self, x_tof, mask):
        # x_tof: (B, 325, T) -> [:, :320, :] are 5x8x8 proximity pixels, [:, 320:, :] are 5 broken flags
        b, _, t_len = x_tof.shape
        broken = x_tof[:, 320:, :]  # (B, 5, T)

        # Run 2D convs only on real (unpadded) time steps to avoid wasted compute on left-padding
        active = mask.squeeze(1).reshape(-1) > 0.0
        z_all = x_tof[:, :320, :].transpose(1, 2).reshape(b * t_len, 5, 8, 8)
        z_act = z_all[active]

        if self.use_valid_mask:
            z_act = torch.cat([z_act, (z_act > 0.0).float()], dim=1)
        for conv in self.convs2d:
            z_act = F.relu(conv(z_act))
        z_act = z_act.flatten(1)

        out = z_act.new_zeros(b * t_len, z_act.shape[1])
        out[active] = z_act
        z = out.view(b, t_len, -1).transpose(1, 2)  # (B, spatial_out, T), already 0 on padded steps
        z = self.spatial_drop(z)
        feat = torch.cat([z, broken * mask], dim=1)

        if self.temporal is not None:
            return self.temporal(feat, mask)
        return feat


class EarlyFusionCNN(nn.Module):
    """Single shared CNN branch over concatenated [IMU, ToF, THM] channels."""

    def __init__(self, n_imu, n_tof, n_thm, n_classes, channels=(128, 256),
                 kernel_size=3, tail_len=32, dropout=0.3, block_dropout=0.2, mod_drop=0.0):
        super().__init__()
        self.tail_len = tail_len
        self.mod_drop = mod_drop
        self.branch = ConvBranch(n_imu + n_tof + n_thm, channels, kernel_size, block_dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * self.branch.out_channels, n_classes)

    def forward(self, x_imu, x_tof, x_thm, mask, has_tof, has_thm):
        has_tof, has_thm = apply_modality_dropout(has_tof, has_thm, self.mod_drop, self.training)
        x = torch.cat([
            x_imu,
            x_tof * has_tof[:, None, None],
            x_thm * has_thm[:, None, None],
        ], dim=1)
        h = self.branch(x, mask)
        feat = head_tail_pool(h, mask, self.tail_len)
        return self.fc(self.dropout(feat))


class ThreeBranchCNN(nn.Module):
    """Three separate CNN branches for IMU, ToF, and THM with head_tail or BiLSTM fusion."""

    def __init__(
        self,
        n_imu,
        n_tof,
        n_thm,
        n_classes,
        imu_channels=(128, 256),
        tof_channels=(64, 128),
        thm_channels=(32, 64),
        imu_kernel=3,
        tof_kernel=3,
        thm_kernel=3,
        tof_mode="feat",
        tof_conv2d=(16, 32),
        tof_valid_mask=False,
        fusion="head_tail",
        tail_len=32,
        pool_stride=2,
        rnn_hidden=128,
        rnn_proj=0,
        dropout=0.3,
        block_dropout=0.2,
        mod_drop=0.0,
    ):
        super().__init__()
        self.fusion = fusion
        self.tail_len = tail_len
        self.pool_stride = pool_stride
        self.mod_drop = mod_drop

        self.imu_branch = ConvBranch(n_imu, imu_channels, imu_kernel, block_dropout)
        if tof_mode == "raw2d":
            self.tof_branch = ToF2DBranch(
                tof_conv2d=tof_conv2d,
                tof_channels=tof_channels,
                kernel_size=tof_kernel,
                use_valid_mask=tof_valid_mask,
                block_dropout=block_dropout,
            )
        else:
            self.tof_branch = ConvBranch(n_tof, tof_channels, tof_kernel, block_dropout)
        self.thm_branch = ConvBranch(n_thm, thm_channels, thm_kernel, block_dropout)

        total_ch = (
            self.imu_branch.out_channels
            + self.tof_branch.out_channels
            + self.thm_branch.out_channels
        )

        if fusion == "head_tail":
            fc_in = 2 * total_ch + 2  # +2 for [has_tof, has_thm] flags
            self.rnn_proj = None
            self.rnn = None
        elif fusion == "bilstm":
            rnn_in = total_ch + 2
            if rnn_proj > 0:
                self.rnn_proj = nn.Conv1d(rnn_in, rnn_proj, kernel_size=1)
                self.rnn_norm = nn.LayerNorm(rnn_proj)
                self.rnn_proj_drop = nn.Dropout1d(block_dropout) if block_dropout > 0 else nn.Identity()
                rnn_in = rnn_proj
            else:
                self.rnn_proj = None
            self.rnn = nn.LSTM(
                input_size=rnn_in,
                hidden_size=rnn_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            fc_in = 2 * (2 * rnn_hidden)
        else:
            raise ValueError(f"Unknown fusion mode: {fusion}")

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(fc_in, n_classes)

    def _run_bilstm(self, h, mask):
        """Time compression + packed BiLSTM over real steps (handling left-padded input)."""
        if self.pool_stride > 1:
            s = self.pool_stride
            h_sum = F.avg_pool1d(h * mask, s, s) * s
            m_cnt = F.avg_pool1d(mask, s, s) * s
            mask = (m_cnt > 0).float()
            h = (h_sum / m_cnt.clamp(min=1.0)) * mask

        n, c, t_len = h.shape
        lengths = mask.squeeze(1).sum(dim=1).long().clamp(min=1)
        pad = t_len - lengths
        idx = torch.arange(t_len, device=h.device).unsqueeze(0)

        # Shift left-padded real steps to position 0 for pack_padded_sequence, then shift back
        to_left = ((idx + pad.unsqueeze(1)) % t_len).unsqueeze(-1).expand(n, t_len, c)
        x_left = h.transpose(1, 2).gather(1, to_left)
        packed = nn.utils.rnn.pack_padded_sequence(
            x_left, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out_left, _ = self.rnn(packed)
        out_left, _ = nn.utils.rnn.pad_packed_sequence(out_left, batch_first=True, total_length=t_len)

        to_right = ((idx - pad.unsqueeze(1)) % t_len).unsqueeze(-1).expand(n, t_len, out_left.shape[2])
        out_right = out_left.gather(1, to_right)
        return out_right.transpose(1, 2) * mask, mask

    def forward(self, x_imu, x_tof, x_thm, mask, has_tof, has_thm):
        has_tof, has_thm = apply_modality_dropout(has_tof, has_thm, self.mod_drop, self.training)

        h_imu = self.imu_branch(x_imu, mask)
        if not self.training and not has_tof.any():
            h_tof = h_imu.new_zeros(x_imu.shape[0], self.tof_branch.out_channels, x_imu.shape[2])
        else:
            h_tof = self.tof_branch(x_tof, mask) * has_tof[:, None, None]
        if not self.training and not has_thm.any():
            h_thm = h_imu.new_zeros(x_imu.shape[0], self.thm_branch.out_channels, x_imu.shape[2])
        else:
            h_thm = self.thm_branch(x_thm, mask) * has_thm[:, None, None]

        flags = torch.stack([has_tof, has_thm], dim=1)

        if self.fusion == "head_tail":
            e_imu = head_tail_pool(h_imu, mask, self.tail_len)
            e_tof = head_tail_pool(h_tof, mask, self.tail_len)
            e_thm = head_tail_pool(h_thm, mask, self.tail_len)
            feat = torch.cat([e_imu, e_tof, e_thm, flags], dim=1)
        else:
            flags_t = flags.unsqueeze(-1).expand(-1, -1, h_imu.shape[2]) * mask
            h = torch.cat([h_imu, h_tof, h_thm, flags_t], dim=1)
            if self.rnn_proj is not None:
                h = self.rnn_proj(h)
                h = self.rnn_norm(h.transpose(1, 2)).transpose(1, 2)
                h = F.relu(h) * mask
                h = self.rnn_proj_drop(h)
            h_rnn, mask_rnn = self._run_bilstm(h, mask)
            eff_tail = max(1, self.tail_len // self.pool_stride)
            feat = head_tail_pool(h_rnn, mask_rnn, eff_tail)

        return self.fc(self.dropout(feat))

