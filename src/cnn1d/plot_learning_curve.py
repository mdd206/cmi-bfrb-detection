import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Plot train/val loss and score per epoch from a _history.csv file")
    parser.add_argument("history_csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    history = pd.read_csv(args.history_csv)
    history = history[history["seed"] == args.seed]
    folds = sorted(history["fold"].unique())

    fig, axes = plt.subplots(2, len(folds), figsize=(4 * len(folds), 7), sharey="row")
    for col, k in enumerate(folds):
        h = history[history["fold"] == k]
        best = h.loc[h["val_score"].idxmax(), "epoch"]
        for row, metric in enumerate(["loss", "score"]):
            ax = axes[row, col]
            ax.plot(h["epoch"], h[f"train_{metric}"], label="train")
            ax.plot(h["epoch"], h[f"val_{metric}"], label="val")
            ax.axvline(best, color="gray", linestyle="--", label=f"best epoch {best}")
            ax.set_xlabel("epoch")
            ax.set_title(f"Fold {k} - {metric}")
            ax.legend()
    axes[0, 0].set_ylabel("loss")
    axes[1, 0].set_ylabel("score")
    fig.suptitle(f"{Path(args.history_csv).stem}, seed {args.seed}")
    fig.tight_layout()

    out = Path(args.history_csv).with_name(Path(args.history_csv).stem + f"_seed{args.seed}.png")
    fig.savefig(out, dpi=100)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
