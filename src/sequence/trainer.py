"""Training loop and 5-fold CV x seeds, shared by all sequence models.

- AdamW, cross-entropy with label smoothing, early stopping on the validation score.
- `views` score the same validation data in several ways. The multi-sensor model uses
  "" (all sensors) and "imu" (ToF and thermal off); the mean score of the `select` views
  picks the best epoch.
- OOF and holdout probabilities are averaged over seeds (holdout also over the 5 fold models).
- --save-models saves every fold x seed model to models/<subdir>/ (see save_model).
"""

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from metric import competition_score

ROOT = Path(__file__).resolve().parents[2]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
log = logging.getLogger("sequence")


def add_common_args(parser):
    parser.add_argument("--max-len", type=int, default=128, help="steps kept at the end of each sequence")
    parser.add_argument("--tail-len", type=int, default=32, help="Tail length of head_tail pooling")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout before the linear layer")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    parser.add_argument("--holdout", action="store_true",
                        help="also score the untouched test subjects (only for the final configuration)")
    parser.add_argument("--name", default=None, help="prefix of the output files")
    parser.add_argument("--save-models", action="store_true", help="save the weights of every fold and seed")


def start_run(subdir, cfg):
    """Create outputs/<subdir>/<name>_<time> and log to the console and <prefix>.log."""
    out_dir = ROOT / "outputs" / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"{cfg['name']}_{time.strftime('%Y%m%d_%H%M%S')}"
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(f"{prefix}.log", encoding="utf-8")])
    log.info(f"{cfg} | device: {DEVICE}")
    return prefix


def load_split():
    """Development sequences (5 folds) and holdout test sequences from folds/folds.csv."""
    folds = pd.read_csv(ROOT / "folds" / "folds.csv")
    dev = folds[folds["split"] == "train"].reset_index(drop=True)
    test = folds[folds["split"] == "test"].reset_index(drop=True)
    return dev, test


def score(y, pred, gestures):
    """(score, binary F1, macro F1) from class indices."""
    return competition_score(gestures[y], gestures[pred])


def _col(view, key):
    return f"val_{view}_{key}" if view else f"val_{key}"


@torch.no_grad()
def predict_logits(model, inputs, batch_size=512):
    model.eval()
    n = len(inputs[0])
    return torch.cat([model(*(t[i:i + batch_size].to(DEVICE) for t in inputs))
                      for i in range(0, n, batch_size)])


def evaluate(model, inputs, y, loss_fn, gestures, batch_size):
    logits = predict_logits(model, inputs, batch_size)
    loss = loss_fn(logits, torch.from_numpy(y).to(DEVICE)).item()
    probs = logits.softmax(dim=1).cpu().numpy()
    return loss, score(y, probs.argmax(axis=1), gestures), probs


def train_one_epoch(model, inputs, y, optimizer, loss_fn, batch_size, gestures):
    """One pass in random order; returns the running training loss and score."""
    model.train()
    perm = torch.randperm(len(y), device=inputs[0].device)
    y_dev = torch.from_numpy(y).to(DEVICE)
    loss_sum, preds = 0.0, []
    for i in range(0, len(y), batch_size):
        idx = perm[i:i + batch_size]
        optimizer.zero_grad()
        logits = model(*(t[idx].to(DEVICE) for t in inputs))
        loss = loss_fn(logits, y_dev[idx.to(DEVICE)])
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(idx)
        preds.append(logits.detach().argmax(dim=1))
    y_ord = y[perm.cpu().numpy()]
    return loss_sum / len(y), score(y_ord, torch.cat(preds).cpu().numpy(), gestures)[0]


def train_fold(build_model, train, val, gestures, cfg, views, select):
    """Train one model. train and val are (inputs tuple, labels).
    Returns the model at its best epoch, the history and the validation probabilities per view."""
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = build_model().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    (x_tr, y_tr), (x_va, y_va) = train, val
    eval_bs = cfg.get("eval_batch_size", 512)

    history, best_state, best_probs, best, wait = [], None, None, -1.0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        train_loss, train_score = train_one_epoch(model, x_tr, y_tr, optimizer, loss_fn,
                                                  cfg["batch_size"], gestures)
        row = {"epoch": epoch, "train_loss": train_loss, "train_score": train_score}
        probs = {}
        for view, transform in views.items():
            loss, (s, s_bin, s_mac), probs[view] = evaluate(model, transform(x_va), y_va, loss_fn,
                                                             gestures, eval_bs)
            row.update({_col(view, "loss"): loss, _col(view, "score"): s,
                        _col(view, "binary_f1"): s_bin, _col(view, "macro_f1"): s_mac})
        row["select_score"] = float(np.mean([row[_col(v, "score")] for v in select]))
        history.append(row)

        if row["select_score"] > best:
            best, best_probs, wait = row["select_score"], probs, 0
            best_state = {name: v.clone() for name, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    # Train score at the best epoch, without dropout
    best_row = max(history, key=lambda h: h["select_score"])
    best_row["train_loss"], (best_row["train_score"], _, _), _ = evaluate(
        model, x_tr, y_tr, loss_fn, gestures, eval_bs)
    return model, history, best_probs


def save_model(path, model, epoch, stats):
    """Weights, best epoch and the training-fold normalization statistics {name: (mean, std)}."""
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "epoch": int(epoch),
                "norm": {name: {"mean": torch.from_numpy(m), "std": torch.from_numpy(s)}
                         for name, (m, s) in stats.items()}}, path)


def cross_validate(build_model, prepare_fold, labels, fold_ids, gestures, cfg, views, select, n_test,
                   save_prefix=None):
    """5-fold CV for one seed. prepare_fold(train_mask, val_mask) returns normalized train,
    validation and holdout inputs (holdout is None without --holdout) and the normalization
    statistics. With save_prefix, each model is saved as <save_prefix>_s<seed>_f<fold>.pt."""
    folds = sorted(np.unique(fold_ids))
    oof = {v: np.zeros((len(labels), len(gestures))) for v in views}
    test = {v: np.zeros((n_test, len(gestures))) for v in views}
    rows, histories, n_params = [], [], 0

    for k in folds:
        start = time.time()
        tr, va = fold_ids != k, fold_ids == k
        x_tr, x_va, x_te, stats = prepare_fold(tr, va)
        model, history, probs = train_fold(build_model, (x_tr, labels[tr]), (x_va, labels[va]),
                                           gestures, cfg, views, select)
        n_params = sum(p.numel() for p in model.parameters())
        best = max(history, key=lambda h: h["select_score"])
        if save_prefix is not None:
            save_model(f"{save_prefix}_s{cfg['seed']}_f{k}.pt", model, best["epoch"], stats)
        for v, transform in views.items():
            oof[v][va] = probs[v]
            if x_te is not None:
                logits = predict_logits(model, transform(x_te), cfg.get("eval_batch_size", 512))
                test[v] += logits.softmax(dim=1).cpu().numpy() / len(folds)

        histories += [{"fold": k, **h} for h in history]
        rows.append({"fold": k, **best})
        view_msg = " | ".join(
            f"{v or 'val'} {best[_col(v, 'score')]:.4f} (bin {best[_col(v, 'binary_f1')]:.4f},"
            f" macro {best[_col(v, 'macro_f1')]:.4f})" for v in views)
        log.info(f"Fold {k} best: ep {best['epoch']:3d}/{len(history):3d}"
                 f" | train {best['train_score']:.4f} (loss {best['train_loss']:.3f})"
                 f" | {view_msg} | {time.time() - start:.0f}s")
        del model, x_tr, x_va, x_te
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    summary = pd.DataFrame(rows)
    log.info("CV " + " | ".join(
        f"{v or 'val'}: {summary[_col(v, 'score')].mean():.4f} +/- {summary[_col(v, 'score')].std():.4f}"
        for v in views) + f" | train: {summary['train_score'].mean():.4f}")
    return summary, pd.DataFrame(histories), oof, test, n_params


def run(subdir, cfg, build_model, prepare_fold, n_test, views=None, select=None):
    """Run all seeds and save the results in outputs/<subdir>/.

    Files: <prefix>.log, _summary.csv (best epoch of each fold and seed), _history.csv, and per
    view (prefix "" or "imu_"): _oof.csv, _oof_probs.npy, _test_probs.npy. Also adds one row to results.csv.
    With --save-models, models/<subdir>/ gets the .pt files, _config.json and copies of the log and summary.
    """
    views = views or {"": lambda x: x}
    select = select or [""]
    prefix = start_run(subdir, cfg)
    dev, test = load_split()
    gestures = np.array(sorted(dev["gesture"].unique()))
    labels = dev["gesture"].map({g: i for i, g in enumerate(gestures)}).to_numpy()
    test_labels = test["gesture"].map({g: i for i, g in enumerate(gestures)}).to_numpy()
    fold_ids = dev["fold"].to_numpy()

    save_prefix = None
    if cfg["save_models"]:
        save_prefix = ROOT / "models" / subdir / prefix.name
        save_prefix.parent.mkdir(parents=True, exist_ok=True)
        with open(f"{save_prefix}_config.json", "w", encoding="utf-8") as f:
            json.dump({"model": subdir, "cfg": cfg, "gestures": gestures.tolist()}, f, indent=2)

    summaries, histories, oofs, tests, n_params = [], [], [], [], 0
    for seed in cfg["seeds"]:
        log.info(f"===== Seed {seed}")
        summary, history, oof, test_probs, n_params = cross_validate(
            build_model, prepare_fold, labels, fold_ids, gestures, {**cfg, "seed": seed},
            views, select, n_test, save_prefix)
        summaries.append(summary.assign(seed=seed))
        histories.append(history.assign(seed=seed))
        oofs.append(oof)
        tests.append(test_probs)

    cfg_cols = {key: str(v) for key, v in cfg.items()}
    summary = pd.concat(summaries)
    summary.assign(**cfg_cols).to_csv(f"{prefix}_summary.csv", index=False)
    pd.concat(histories).assign(**cfg_cols).to_csv(f"{prefix}_history.csv", index=False)

    result = {"name": cfg["name"], "n_params": n_params, "n_seeds": len(cfg["seeds"]),
              "train_mean": round(float(summary["train_score"].mean()), 4)}
    log.info(f"Params: {n_params:,}")
    for v in views:
        seed_cv = [s[_col(v, "score")].mean() for s in summaries]
        oof = np.mean([o[v] for o in oofs], axis=0)
        oof_pred = oof.argmax(axis=1)
        s, s_bin, s_mac = score(labels, oof_pred, gestures)
        tag, file_tag = v or "val", f"{v}_" if v else ""
        log.info(f"[{tag}] CV per seed: {', '.join(f'{c:.4f}' for c in seed_cv)}"
                 f" | mean {np.mean(seed_cv):.4f} +/- {np.std(seed_cv):.4f}"
                 f" | OOF of {len(seed_cv)} seeds: {s:.4f} (bin {s_bin:.4f}, macro {s_mac:.4f})")
        result.update({f"{tag}_cv": round(float(np.mean(seed_cv)), 4),
                       f"{tag}_seed_std": round(float(np.std(seed_cv)), 4),
                       f"{tag}_oof": round(float(s), 4)})
        pd.DataFrame({"sequence_id": dev["sequence_id"], "fold": dev["fold"], "gesture": dev["gesture"],
                      "pred": gestures[oof_pred]}).to_csv(f"{prefix}_{file_tag}oof.csv", index=False)
        np.save(f"{prefix}_{file_tag}oof_probs.npy", oof)
        if cfg["holdout"]:
            test_probs = np.mean([t[v] for t in tests], axis=0)
            t, t_bin, t_mac = score(test_labels, test_probs.argmax(axis=1), gestures)
            log.info(f"[{tag}] Holdout ({len(test)} sequences): {t:.4f} (bin {t_bin:.4f}, macro {t_mac:.4f})")
            result[f"{tag}_holdout"] = round(float(t), 4)
            np.save(f"{prefix}_{file_tag}test_probs.npy", test_probs)

    result["prefix"] = prefix.name
    results_path = prefix.parent / "results.csv"
    rows = pd.DataFrame([{**result, **cfg_cols}])
    if results_path.exists():
        rows = pd.concat([pd.read_csv(results_path), rows], ignore_index=True)
    rows.to_csv(results_path, index=False)
    log.info(f"Saved {prefix}_* and updated {results_path}")
    if save_prefix is not None:
        log.info(f"Saved models to {save_prefix}_*")
        for suffix in (".log", "_summary.csv"):
            shutil.copy(f"{prefix}{suffix}", f"{save_prefix}{suffix}")

