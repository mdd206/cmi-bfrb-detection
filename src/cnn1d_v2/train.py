import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "src" / "cnn1d"))

from metric import competition_score
from prepare import load_data, make_padded, preprocess

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
log = logging.getLogger("cnn1d_v2")

FEATURES_14 = [
    "lin_acc_x", "lin_acc_y", "lin_acc_z",
    "grav_x", "grav_y", "grav_z",
    "angvel_x", "angvel_y", "angvel_z", "angvel_mag",
    "jerk_x", "jerk_y", "jerk_z",
    "rot_missing",
]


class CNN1D(nn.Module):
    def __init__(self, n_inputs, n_classes, channels=(128, 256), kernel_size=3,
                 tail_len=32, dropout=0.3, block_dropout=0.2):
        super().__init__()
        self.tail_len = tail_len

        self.convs = nn.ModuleList()
        in_ch = n_inputs
        for out_ch in channels:
            self.convs.append(nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2))
            in_ch = out_ch

        self.block_drop = nn.Dropout1d(block_dropout) if block_dropout > 0 else nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * in_ch, n_classes)

    def encode(self, x):
        mask = (x != 0).any(dim=1, keepdim=True).float()
        h = x
        for conv in self.convs:
            # Keep left-padded steps at 0 across layers
            h = F.relu(conv(h)) * mask
            h = self.block_drop(h)

        # Separate masked average for Head and last tail_len steps (Gesture phase)
        h_head, m_head = h[:, :, :-self.tail_len], mask[:, :, :-self.tail_len]
        h_tail, m_tail = h[:, :, -self.tail_len:], mask[:, :, -self.tail_len:]
        head = (h_head * m_head).sum(dim=2) / m_head.sum(dim=2).clamp(min=1.0)
        tail = (h_tail * m_tail).sum(dim=2) / m_tail.sum(dim=2).clamp(min=1.0)
        return torch.cat([head, tail], dim=1)

    def forward(self, x):
        return self.fc(self.dropout(self.encode(x)))


def normalize(X_train, X_val):
    mean = np.nanmean(X_train, axis=(0, 1))
    std = np.nanstd(X_train, axis=(0, 1)) + 1e-6
    out = []
    for X in (X_train, X_val):
        X = np.nan_to_num((X - mean) / std)
        out.append(torch.from_numpy(X.transpose(0, 2, 1)).to(DEVICE))
    return out


def train_one_epoch(model, X, y, optimizer, loss_fn, batch_size):
    model.train()
    perm = torch.randperm(len(y), device=DEVICE)
    for i in range(0, len(y), batch_size):
        idx = perm[i:i + batch_size]
        optimizer.zero_grad()
        loss = loss_fn(model(X[idx]), y[idx])
        loss.backward()
        optimizer.step()


@torch.no_grad()
def predict_logits(model, X, batch_size=512):
    model.eval()
    return torch.cat([model(X[i:i + batch_size]) for i in range(0, len(X), batch_size)])


def evaluate(model, X, y, loss_fn, gestures):
    logits = predict_logits(model, X)
    loss = loss_fn(logits, y).item()
    probs = logits.softmax(dim=1).cpu().numpy()
    true = y.cpu().numpy()
    scores = competition_score([gestures[i] for i in true], [gestures[i] for i in probs.argmax(axis=1)])
    return loss, scores, probs


def train_fold(X_train, y_train, X_val, y_val, gestures, cfg):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    y_train = torch.from_numpy(y_train).to(DEVICE)
    y_val = torch.from_numpy(y_val).to(DEVICE)

    model = CNN1D(
        X_train.shape[1], len(gestures), cfg["channels"], cfg["kernel_size"],
        cfg["tail_len"], cfg["dropout"], cfg["block_dropout"],
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    history = []
    best_score, best_state, best_probs, wait = -1.0, None, None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        train_one_epoch(model, X_train, y_train, optimizer, loss_fn, cfg["batch_size"])
        train_loss, (train_score, _, _), _ = evaluate(model, X_train, y_train, loss_fn, gestures)
        val_loss, (val_score, val_binary, val_macro), val_probs = evaluate(
            model, X_val, y_val, loss_fn, gestures)
        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_score": train_score,
            "val_loss": val_loss, "val_score": val_score,
            "val_binary_f1": val_binary, "val_macro_f1": val_macro,
        })
        if val_score > best_score:
            best_score, best_probs, wait = val_score, val_probs, 0
            best_state = {name: v.clone() for name, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    return model, history, best_probs


def run_cv(X_all, labels, fold_ids, gestures, cfg):
    oof_probs = np.zeros((len(labels), len(gestures)))
    rows, histories = [], []
    n_params = 0

    for k in sorted(np.unique(fold_ids)):
        start = time.time()
        tr, va = fold_ids != k, fold_ids == k
        X_train, X_val = normalize(X_all[tr], X_all[va])
        model, history, val_probs = train_fold(X_train, labels[tr], X_val, labels[va], gestures, cfg)
        n_params = sum(p.numel() for p in model.parameters())
        oof_probs[va] = val_probs
        histories += [{"fold": k, **h} for h in history]

        best = max(history, key=lambda h: h["val_score"])
        rows.append({"fold": k, **best})
        log.info(
            f"Fold {k} best: ep {best['epoch']:3d}/{len(history):3d}"
            f" | train {best['train_score']:.4f} (loss {best['train_loss']:.3f})"
            f" | val {best['val_score']:.4f} (loss {best['val_loss']:.3f},"
            f" bin {best['val_binary_f1']:.4f}, macro {best['val_macro_f1']:.4f})"
            f" | {time.time() - start:.0f}s"
        )

    summary = pd.DataFrame(rows)
    oof_score = competition_score([gestures[i] for i in labels], [gestures[i] for i in oof_probs.argmax(axis=1)])
    log.info(
        f"CV val: {summary['val_score'].mean():.4f} +/- {summary['val_score'].std():.4f}"
        f" | train: {summary['train_score'].mean():.4f}"
        f" | OOF: {oof_score[0]:.4f} (bin {oof_score[1]:.4f}, macro {oof_score[2]:.4f})"
    )
    return summary, pd.DataFrame(histories), oof_probs, n_params


def main():
    parser = argparse.ArgumentParser(description="1D CNN with head-tail pooling for IMU (5-fold CV)")
    parser.add_argument("--channels", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--kernel_size", type=int, default=3)
    parser.add_argument("--tail_len", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--block_dropout", type=float, default=0.2)
    parser.add_argument("--features", nargs="+", default=FEATURES_14)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    parser.add_argument("--name", default="cnn1d_v2")
    cfg = vars(parser.parse_args())

    out_dir = ROOT / "outputs" / "cnn1d_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"{cfg['name']}_{time.strftime('%Y%m%d_%H%M%S')}"
    logging.basicConfig(
        level=logging.INFO, format="%(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{prefix}.log", encoding="utf-8")],
    )
    log.info(f"{cfg} | device: {DEVICE}")

    train, demo, folds = load_data(ROOT)
    df = preprocess(train, demo)
    dev = folds[folds["split"] == "train"].reset_index(drop=True)
    gestures = sorted(dev["gesture"].unique())
    labels = dev["gesture"].map({g: i for i, g in enumerate(gestures)}).to_numpy()
    fold_ids = dev["fold"].to_numpy()
    X_all = make_padded(df, cfg["features"], dev["sequence_id"], cfg["max_len"])

    summaries, histories, oof_probs_list = [], [], []
    n_params = 0
    for seed in cfg["seeds"]:
        log.info(f"===== Seed {seed}")
        summary, history, seed_oof, n_params = run_cv(X_all, labels, fold_ids, gestures, {**cfg, "seed": seed})
        summaries.append(summary.assign(seed=seed))
        histories.append(history.assign(seed=seed))
        oof_probs_list.append(seed_oof)

    seed_cv = [s["val_score"].mean() for s in summaries]
    oof_probs = np.mean(oof_probs_list, axis=0)
    oof_pred = [gestures[i] for i in oof_probs.argmax(axis=1)]
    oof_score, oof_bin, oof_macro = competition_score(dev["gesture"], oof_pred)

    log.info(
        f"Params: {n_params:,} | CV per seed: {', '.join(f'{s:.4f}' for s in seed_cv)}"
        f" | mean: {np.mean(seed_cv):.4f} +/- {np.std(seed_cv):.4f}"
    )
    log.info(
        f"OOF ensemble ({len(seed_cv)} seeds): score {oof_score:.4f}"
        f" (bin {oof_bin:.4f}, macro {oof_macro:.4f})"
    )

    cfg_cols = {key: str(v) for key, v in cfg.items()}
    pd.concat(summaries).assign(**cfg_cols).to_csv(f"{prefix}_summary.csv", index=False)
    pd.concat(histories).assign(**cfg_cols).to_csv(f"{prefix}_history.csv", index=False)
    pd.DataFrame({
        "sequence_id": dev["sequence_id"], "fold": dev["fold"],
        "gesture": dev["gesture"], "pred": oof_pred,
    }).to_csv(f"{prefix}_oof.csv", index=False)
    np.save(f"{prefix}_oof_probs.npy", oof_probs)
    log.info(f"Saved outputs to {prefix}_*")


if __name__ == "__main__":
    main()
