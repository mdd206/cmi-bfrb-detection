"""Building blocks shared by the sequence models. Every tensor is (batch, channels, time)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(h, mask):
    """Average over real steps only (mask is 1.0 on real steps, 0.0 on padding)."""
    return (h * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1.0)


def head_tail_pool(h, mask, tail_len):
    """head_tail(tail_len) of Eq. 4.1: separate masked means of the Head and the last tail_len steps."""
    head = masked_mean(h[:, :, :-tail_len], mask[:, :, :-tail_len])
    tail = masked_mean(h[:, :, -tail_len:], mask[:, :, -tail_len:])
    return torch.cat([head, tail], dim=1)


class ConvBranch(nn.Module):
    """Conv1d + ReLU layers. After each layer: multiply by the mask (padding stays 0),
    optional MaxPool, then Dropout1d."""

    def __init__(self, n_inputs, channels, kernel_size=3, block_dropout=0.2, maxpool=False):
        super().__init__()
        self.convs = nn.ModuleList()
        in_ch = n_inputs
        for out_ch in channels:
            self.convs.append(nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2))
            in_ch = out_ch
        self.out_channels = in_ch
        self.maxpool = maxpool
        self.block_drop = nn.Dropout1d(block_dropout) if block_dropout > 0 else nn.Identity()

    def forward(self, x, mask):
        """Return the features and the mask (shorter after MaxPool)."""
        h = x
        for conv in self.convs:
            h = F.relu(conv(h)) * mask
            if self.maxpool:
                h = F.max_pool1d(h, 2)
                mask = F.max_pool1d(mask, 2)
            h = self.block_drop(h)
        return h, mask


def masked_avg_pool(h, mask, stride):
    """Average each group of `stride` consecutive steps, counting real steps only."""
    h_sum = F.avg_pool1d(h * mask, stride, stride) * stride
    count = F.avg_pool1d(mask, stride, stride) * stride
    mask = (count > 0).float()
    return (h_sum / count.clamp(min=1.0)) * mask, mask


def run_bilstm(rnn, h, mask):
    """Run an LSTM on the real steps of left-padded sequences.
    pack_padded_sequence needs right padding, so steps are rotated to the start and back."""
    n, c, t_len = h.shape
    lengths = mask.squeeze(1).sum(dim=1).long().clamp(min=1)
    pad = t_len - lengths
    idx = torch.arange(t_len, device=h.device).unsqueeze(0)

    to_left = ((idx + pad.unsqueeze(1)) % t_len).unsqueeze(-1).expand(n, t_len, c)
    x_left = h.transpose(1, 2).gather(1, to_left)
    packed = nn.utils.rnn.pack_padded_sequence(x_left, lengths.cpu(), batch_first=True, enforce_sorted=False)
    out_left, _ = rnn(packed)
    out_left, _ = nn.utils.rnn.pad_packed_sequence(out_left, batch_first=True, total_length=t_len)

    to_right = ((idx - pad.unsqueeze(1)) % t_len).unsqueeze(-1).expand(n, t_len, out_left.shape[2])
    return out_left.gather(1, to_right).transpose(1, 2) * mask


def modality_dropout(has_tof, has_thm, p, training):
    """Eq. 2.9: in training, turn ToF and thermal off together with probability p per sample
    (no 1/(1-p) rescaling)."""
    if training and p > 0.0:
        keep = (torch.rand_like(has_tof) >= p).float()
        has_tof = has_tof * keep
        has_thm = has_thm * keep
    return has_tof, has_thm
