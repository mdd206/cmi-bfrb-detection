"""Train and evaluate Multimodal 1D CNN (IMU + ToF + THM) with 5-fold CV and Modality Dropout."""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))
sys.path.append(str(ROOT / "src" / "multi_cnn"))

from metric import BFRB_GESTURES, competition_score
from models import EarlyFusionCNN, ThreeBranchCNN
from prepare import (
    IMU_COLS,
    THM_COLS,
    get_tof_cols,
    load_processed,
    make_padded_multi,
    normalize_branch,
    to_branch_tensors,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Avoid intermittent cuDNN 9.19 CUDNN_STATUS_EXECUTION_FAILED on Windows RTX 3050; keep cuDNN enabled on Linux/Colab
if sys.platform == "win32":
    torch.backends.cudnn.enabled = False
log = logging.getLogger("multi_cnn")


def fast_competition_score(y_true, y_pred, is_bfrb, merged_map, n_merged):
    """Exact vectorized competition_score on integer class indices."""
    tb = is_bfrb[y_true]
    pb = is_bfrb[y_pred]
    tp_b = np.sum(tb & pb)
    denom_b = 2 * tp_b + np.sum(~tb & pb) + np.sum(tb & ~pb)
    binary_f1 = float(2 * tp_b / denom_b) if denom_b > 0 else 0.0

    tm = merged_map[y_true]
    pm = merged_map[y_pred]
    f1_sum = 0.0
    for c in range(n_merged):
        tc = tm == c
        pc = pm == c
        tp = np.sum(tc & pc)
        denom = 2 * tp + np.sum(~tc & pc) + np.sum(tc & ~pc)
        if denom > 0:
            f1_sum += 2 * tp / denom
    macro_f1 = float(f1_sum / n_merged)
    return (binary_f1 + macro_f1) / 2.0, binary_f1, macro_f1


def build_model(n_classes, cfg):
    n_tof = len(get_tof_cols(cfg["tof_mode"]))
    if cfg["arch"] == "early":
        if cfg["tof_mode"] == "raw2d":
            raise ValueError("EarlyFusionCNN does not support --tof-mode raw2d; use --arch three_branch")
        return EarlyFusionCNN(
            len(IMU_COLS), n_tof, len(THM_COLS), n_classes,
            channels=cfg["imu_channels"], kernel_size=cfg["imu_kernel"],
            tail_len=cfg["tail_len"], dropout=cfg["dropout"],
            block_dropout=cfg["block_dropout"], mod_drop=cfg["mod_drop"],
        ).to(DEVICE)
    return ThreeBranchCNN(
        len(IMU_COLS), n_tof, len(THM_COLS), n_classes,
        imu_channels=cfg["imu_channels"], tof_channels=cfg["tof_channels"],
        thm_channels=cfg["thm_channels"], imu_kernel=cfg["imu_kernel"],
        tof_kernel=cfg["tof_kernel"], thm_kernel=cfg["thm_kernel"],
        tof_mode=cfg["tof_mode"], tof_conv2d=cfg["tof_conv2d"],
        tof_valid_mask=cfg["tof_valid_mask"],
        fusion=cfg["fusion"], tail_len=cfg["tail_len"],
        pool_stride=cfg["pool_stride"], rnn_hidden=cfg["rnn_hidden"],
        rnn_proj=cfg["rnn_proj"],
        dropout=cfg["dropout"], block_dropout=cfg["block_dropout"],
        mod_drop=cfg["mod_drop"],
    ).to(DEVICE)


def train_one_epoch(model, data, y, optimizer, loss_fn, batch_size, metric_meta):
    model.train()
    x_imu, x_tof, x_thm, mask, has_tof, has_thm = data
    data_dev = x_imu.device
    perm = torch.randperm(len(y), device=data_dev)
    loss_sum = 0.0
    preds = []
    for i in range(0, len(y), batch_size):
        idx = perm[i:i + batch_size]
        idx_y = idx if y.device == data_dev else idx.to(y.device)
        optimizer.zero_grad()
        logits = model(
            x_imu[idx].to(DEVICE), x_tof[idx].to(DEVICE), x_thm[idx].to(DEVICE),
            mask[idx].to(DEVICE), has_tof[idx].to(DEVICE), has_thm[idx].to(DEVICE),
        )
        loss = loss_fn(logits, y[idx_y])
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(idx)
        preds.append(logits.detach().argmax(dim=1))
    perm_y = perm if y.device == data_dev else perm.to(y.device)
    y_ord = y[perm_y].cpu().numpy()
    p_ord = torch.cat(preds, dim=0).cpu().numpy()
    train_score = fast_competition_score(y_ord, p_ord, *metric_meta)[0]
    return loss_sum / len(y), train_score


@torch.no_grad()
def predict_logits(model, data, batch_size=512, imu_only=False):
    model.eval()
    x_imu, x_tof, x_thm, mask, has_tof, has_thm = data
    if imu_only:
        has_tof = torch.zeros_like(has_tof)
        has_thm = torch.zeros_like(has_thm)
    outs = []
    for i in range(0, len(x_imu), batch_size):
        s = slice(i, i + batch_size)
        outs.append(model(
            x_imu[s].to(DEVICE), x_tof[s].to(DEVICE), x_thm[s].to(DEVICE),
            mask[s].to(DEVICE), has_tof[s].to(DEVICE), has_thm[s].to(DEVICE),
        ))
    return torch.cat(outs, dim=0)


def evaluate(model, data, y_gpu, y_np, loss_fn, metric_meta, imu_only=False, eval_batch_size=512):
    logits = predict_logits(model, data, batch_size=eval_batch_size, imu_only=imu_only)
    loss = loss_fn(logits, y_gpu).item()
    probs = logits.softmax(dim=1).cpu().numpy()
    scores = fast_competition_score(y_np, probs.argmax(axis=1), *metric_meta)
    return loss, scores, probs


def train_fold(tr_data, y_tr_np, va_data, y_va_np, n_classes, metric_meta, cfg):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    y_tr = torch.from_numpy(y_tr_np).to(DEVICE)
    y_va = torch.from_numpy(y_va_np).to(DEVICE)

    model = build_model(n_classes, cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    eval_bs = 128 if cfg["tof_mode"] == "raw2d" else 512

    history = []
    best_sel, best_state, best_full_probs, best_imu_probs, wait = -1.0, None, None, None, 0

    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss, tr_score = train_one_epoch(
            model, tr_data, y_tr, optimizer, loss_fn, cfg["batch_size"], metric_meta
        )
        va_loss, (va_full, va_full_bin, va_full_mac), full_probs = evaluate(
            model, va_data, y_va, y_va_np, loss_fn, metric_meta, imu_only=False, eval_batch_size=eval_bs
        )
        _, (va_imu, va_imu_bin, va_imu_mac), imu_probs = evaluate(
            model, va_data, y_va, y_va_np, loss_fn, metric_meta, imu_only=True, eval_batch_size=eval_bs
        )
        va_mean = 0.5 * (va_full + va_imu)
        # Select checkpoint by val_full when mod_drop == 0, and by val_mean when mod_drop > 0
        sel_score = va_mean if cfg["mod_drop"] > 0.0 else va_full

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_score": tr_score,
            "val_loss": va_loss,
            "val_score": sel_score,
            "val_full_score": va_full,
            "val_full_bin": va_full_bin,
            "val_full_macro": va_full_mac,
            "val_imu_score": va_imu,
            "val_imu_bin": va_imu_bin,
            "val_imu_macro": va_imu_mac,
            "val_mean_score": va_mean,
        })

        if sel_score > best_sel:
            best_sel, wait = sel_score, 0
            best_full_probs, best_imu_probs = full_probs, imu_probs
            best_state = {name: v.clone() for name, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    # Exact eval-mode train score/loss once at the best epoch for the fold summary
    best_tr_loss, (best_tr_score, _, _), _ = evaluate(
        model, tr_data, y_tr, y_tr_np, loss_fn, metric_meta, eval_batch_size=eval_bs
    )
    best_row = max(history, key=lambda h: h["val_score"])
    best_row["train_loss"] = best_tr_loss
    best_row["train_score"] = best_tr_score
    return model, history, best_full_probs, best_imu_probs


def run_cv(dev_arrays, test_arrays, labels, fold_ids, gestures, metric_meta, cfg):
    X_imu, X_tof, X_thm, mask, has_tof, has_thm = dev_arrays
    X_imu_t, X_tof_t, X_thm_t, mask_t, has_tof_t, has_thm_t = test_arrays

    n_dev, n_classes = len(labels), len(gestures)
    oof_full = np.zeros((n_dev, n_classes))
    oof_imu = np.zeros((n_dev, n_classes))
    test_full = np.zeros((len(X_imu_t), n_classes))
    test_imu = np.zeros((len(X_imu_t), n_classes))

    rows, histories = [], []
    n_params = 0
    unique_folds = sorted(np.unique(fold_ids))

    # Fit raw2d tensors directly on GPU when VRAM >= 10 GB (e.g. Colab T4 15 GB); fall back to CPU on smaller GPUs
    if cfg["tof_mode"] == "raw2d" and DEVICE == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        tensor_dev = DEVICE if vram_gb >= 10.0 else "cpu"
    else:
        tensor_dev = DEVICE
    eval_bs = 128 if cfg["tof_mode"] == "raw2d" else 512

    for k in unique_folds:
        start = time.time()
        tr, va = fold_ids != k, fold_ids == k

        if cfg["holdout"]:
            imu_tr, imu_va, imu_te = normalize_branch(X_imu[tr], X_imu[va], X_imu_t, device=tensor_dev)
            thm_tr, thm_va, thm_te = normalize_branch(X_thm[tr], X_thm[va], X_thm_t, device=tensor_dev)
            if cfg["tof_mode"] == "raw2d":
                tof_tr, tof_va, tof_te = to_branch_tensors(X_tof[tr], X_tof[va], X_tof_t, device=tensor_dev)
            else:
                tof_tr, tof_va, tof_te = normalize_branch(X_tof[tr], X_tof[va], X_tof_t, device=tensor_dev)
        else:
            imu_tr, imu_va = normalize_branch(X_imu[tr], X_imu[va], device=tensor_dev)
            thm_tr, thm_va = normalize_branch(X_thm[tr], X_thm[va], device=tensor_dev)
            if cfg["tof_mode"] == "raw2d":
                tof_tr, tof_va = to_branch_tensors(X_tof[tr], X_tof[va], device=tensor_dev)
            else:
                tof_tr, tof_va = normalize_branch(X_tof[tr], X_tof[va], device=tensor_dev)
            imu_te = tof_te = thm_te = None

        tr_data = (
            imu_tr, tof_tr, thm_tr,
            torch.from_numpy(mask[tr]).to(tensor_dev),
            torch.from_numpy(has_tof[tr]).to(tensor_dev),
            torch.from_numpy(has_thm[tr]).to(tensor_dev),
        )
        va_data = (
            imu_va, tof_va, thm_va,
            torch.from_numpy(mask[va]).to(tensor_dev),
            torch.from_numpy(has_tof[va]).to(tensor_dev),
            torch.from_numpy(has_thm[va]).to(tensor_dev),
        )

        model, history, full_probs, imu_probs = train_fold(
            tr_data, labels[tr], va_data, labels[va], n_classes, metric_meta, cfg
        )
        n_params = sum(p.numel() for p in model.parameters())
        oof_full[va] = full_probs
        oof_imu[va] = imu_probs

        if cfg["holdout"]:
            te_data = (
                imu_te, tof_te, thm_te,
                torch.from_numpy(mask_t).to(tensor_dev),
                torch.from_numpy(has_tof_t).to(tensor_dev),
                torch.from_numpy(has_thm_t).to(tensor_dev),
            )
            test_full += predict_logits(model, te_data, batch_size=eval_bs, imu_only=False).softmax(dim=1).cpu().numpy() / len(unique_folds)
            test_imu += predict_logits(model, te_data, batch_size=eval_bs, imu_only=True).softmax(dim=1).cpu().numpy() / len(unique_folds)

        histories += [{"fold": k, **h} for h in history]
        best = max(history, key=lambda h: h["val_score"])
        rows.append({"fold": k, **best})
        log.info(
            f"Fold {k} best: ep {best['epoch']:3d}/{len(history):3d}"
            f" | train {best['train_score']:.4f} (loss {best['train_loss']:.3f})"
            f" | Full {best['val_full_score']:.4f} (bin {best['val_full_bin']:.4f}, mac {best['val_full_macro']:.4f})"
            f" | IMU {best['val_imu_score']:.4f} (mac {best['val_imu_macro']:.4f})"
            f" | Mean {best['val_mean_score']:.4f} | {time.time() - start:.0f}s"
        )
        del model, tr_data, va_data, imu_tr, imu_va, imu_te, tof_tr, tof_va, tof_te, thm_tr, thm_va, thm_te
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    summary = pd.DataFrame(rows)
    true_str = [gestures[i] for i in labels]
    s_full = competition_score(true_str, [gestures[i] for i in oof_full.argmax(axis=1)])
    s_imu = competition_score(true_str, [gestures[i] for i in oof_imu.argmax(axis=1)])
    log.info(
        f"CV Full: {summary['val_full_score'].mean():.4f} +/- {summary['val_full_score'].std():.4f}"
        f" | CV IMU: {summary['val_imu_score'].mean():.4f} +/- {summary['val_imu_score'].std():.4f}"
        f" | CV Mean: {summary['val_mean_score'].mean():.4f} | train: {summary['train_score'].mean():.4f}"
    )
    log.info(
        f"OOF Full: {s_full[0]:.4f} (bin {s_full[1]:.4f}, mac {s_full[2]:.4f})"
        f" | OOF IMU: {s_imu[0]:.4f} (bin {s_imu[1]:.4f}, mac {s_imu[2]:.4f})"
        f" | OOF Mean: {0.5 * (s_full[0] + s_imu[0]):.4f}"
    )
    return summary, pd.DataFrame(histories), oof_full, oof_imu, test_full, test_imu, n_params


def build_metric_meta(gestures):
    bfrb_set = set(BFRB_GESTURES)
    is_bfrb = np.array([g in bfrb_set for g in gestures], dtype=bool)
    merged_names = sorted(list(bfrb_set) + ["non_target"])
    name_to_idx = {name: idx for idx, name in enumerate(merged_names)}
    merged_map = np.array([name_to_idx[g if g in bfrb_set else "non_target"] for g in gestures], dtype=np.int64)
    return is_bfrb, merged_map, len(merged_names)


def main():
    parser = argparse.ArgumentParser(description="Multimodal 1D CNN (IMU + ToF + THM) 5-fold CV")
    parser.add_argument("--arch", default="three_branch", choices=["early", "three_branch"])
    parser.add_argument("--tof-mode", default="feat", choices=["feat", "raw", "raw2d"])
    parser.add_argument("--tof-conv2d", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--tof-valid-mask", action="store_true")
    parser.add_argument("--fusion", default="head_tail", choices=["head_tail", "bilstm"])
    parser.add_argument("--imu-channels", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--tof-channels", type=int, nargs="*", default=[64, 128])
    parser.add_argument("--thm-channels", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--imu-kernel", type=int, default=3)
    parser.add_argument("--tof-kernel", type=int, default=3)
    parser.add_argument("--thm-kernel", type=int, default=3)
    parser.add_argument("--tail-len", type=int, default=32)
    parser.add_argument("--pool-stride", type=int, default=2)
    parser.add_argument("--rnn-hidden", type=int, default=128)
    parser.add_argument("--rnn-proj", type=int, default=0)
    parser.add_argument("--mod-drop", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--block-dropout", type=float, default=0.2)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--name", default="multi_cnn")
    cfg = vars(parser.parse_args())

    out_dir = ROOT / "outputs" / "multi_cnn"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"{cfg['name']}_{time.strftime('%Y%m%d_%H%M%S')}"
    logging.basicConfig(
        level=logging.INFO, format="%(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{prefix}.log", encoding="utf-8")],
    )
    log.info(f"{cfg} | device: {DEVICE}")

    t0 = time.time()
    df, folds = load_processed(ROOT, tof_mode=cfg["tof_mode"])
    dev = folds[folds["split"] == "train"].reset_index(drop=True)
    test = folds[folds["split"] == "test"].reset_index(drop=True)
    gestures = sorted(dev["gesture"].unique())
    labels = dev["gesture"].map({g: i for i, g in enumerate(gestures)}).to_numpy()
    fold_ids = dev["fold"].to_numpy()
    metric_meta = build_metric_meta(gestures)

    dev_arrays = make_padded_multi(df, dev["sequence_id"], cfg["max_len"], tof_mode=cfg["tof_mode"])
    test_arrays = make_padded_multi(df, test["sequence_id"], cfg["max_len"], tof_mode=cfg["tof_mode"])
    log.info(f"Loaded tensors in {time.time() - t0:.1f}s | dev: {len(dev)} seqs | holdout: {len(test)} seqs")

    summaries, histories = [], []
    oof_full_list, oof_imu_list = [], []
    test_full_list, test_imu_list = [], []
    n_params = 0

    for seed in cfg["seeds"]:
        log.info(f"===== Seed {seed}")
        summary, history, s_oof_full, s_oof_imu, s_te_full, s_te_imu, n_params = run_cv(
            dev_arrays, test_arrays, labels, fold_ids, gestures, metric_meta, {**cfg, "seed": seed}
        )
        summaries.append(summary.assign(seed=seed))
        histories.append(history.assign(seed=seed))
        oof_full_list.append(s_oof_full)
        oof_imu_list.append(s_oof_imu)
        test_full_list.append(s_te_full)
        test_imu_list.append(s_te_imu)

    cv_full = [s["val_full_score"].mean() for s in summaries]
    cv_imu = [s["val_imu_score"].mean() for s in summaries]
    cv_mean = [s["val_mean_score"].mean() for s in summaries]

    oof_full = np.mean(oof_full_list, axis=0)
    oof_imu = np.mean(oof_imu_list, axis=0)
    pred_full = [gestures[i] for i in oof_full.argmax(axis=1)]
    pred_imu = [gestures[i] for i in oof_imu.argmax(axis=1)]
    s_full = competition_score(dev["gesture"], pred_full)
    s_imu = competition_score(dev["gesture"], pred_imu)

    log.info(
        f"Params: {n_params:,}"
        f" | CV Full: {np.mean(cv_full):.4f} +/- {np.std(cv_full):.4f}"
        f" | CV IMU: {np.mean(cv_imu):.4f} +/- {np.std(cv_imu):.4f}"
        f" | CV Mean: {np.mean(cv_mean):.4f} +/- {np.std(cv_mean):.4f}"
    )
    log.info(
        f"OOF Ensemble ({len(cv_full)} seeds)"
        f" | Full: {s_full[0]:.4f} (bin {s_full[1]:.4f}, mac {s_full[2]:.4f})"
        f" | IMU-only: {s_imu[0]:.4f} (bin {s_imu[1]:.4f}, mac {s_imu[2]:.4f})"
        f" | Mean: {0.5 * (s_full[0] + s_imu[0]):.4f}"
    )

    if cfg["holdout"]:
        test_full = np.mean(test_full_list, axis=0)
        test_imu = np.mean(test_imu_list, axis=0)
        hs_full = competition_score(test["gesture"], [gestures[i] for i in test_full.argmax(axis=1)])
        hs_imu = competition_score(test["gesture"], [gestures[i] for i in test_imu.argmax(axis=1)])
        log.info(
            f"Holdout ({len(cv_full)} seeds)"
            f" | Full: {hs_full[0]:.4f} (bin {hs_full[1]:.4f}, mac {hs_full[2]:.4f})"
            f" | IMU-only: {hs_imu[0]:.4f} (bin {hs_imu[1]:.4f}, mac {hs_imu[2]:.4f})"
            f" | Mean: {0.5 * (hs_full[0] + hs_imu[0]):.4f}"
        )
        np.save(f"{prefix}_test_probs.npy", test_full)
        np.save(f"{prefix}_imu_test_probs.npy", test_imu)

    cfg_cols = {key: str(v) for key, v in cfg.items()}
    pd.concat(summaries).assign(**cfg_cols).to_csv(f"{prefix}_summary.csv", index=False)
    pd.concat(histories).assign(**cfg_cols).to_csv(f"{prefix}_history.csv", index=False)
    pd.DataFrame({
        "sequence_id": dev["sequence_id"], "fold": dev["fold"],
        "gesture": dev["gesture"], "pred": pred_full,
    }).to_csv(f"{prefix}_oof.csv", index=False)
    pd.DataFrame({
        "sequence_id": dev["sequence_id"], "fold": dev["fold"],
        "gesture": dev["gesture"], "pred": pred_imu,
    }).to_csv(f"{prefix}_imu_oof.csv", index=False)
    np.save(f"{prefix}_oof_probs.npy", oof_full)
    np.save(f"{prefix}_imu_oof_probs.npy", oof_imu)
    log.info(f"Saved outputs to {prefix}_*")


if __name__ == "__main__":
    main()

