"""Row-normalized 18-class confusion matrix from any _oof.csv (sequence_id, fold, gesture, pred).

    python src/plot_confusion.py outputs/imu/<run>_oof.csv --vi
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from metric import BFRB_GESTURES

VI_NAMES = {
    "Above ear - pull hair": "Trên tai - giật tóc",
    "Cheek - pinch skin": "Má - véo da",
    "Eyebrow - pull hair": "Lông mày - nhổ lông",
    "Eyelash - pull hair": "Lông mi - nhổ lông",
    "Forehead - pull hairline": "Trán - giật chân tóc",
    "Forehead - scratch": "Trán - gãi",
    "Neck - pinch skin": "Cổ - véo da",
    "Neck - scratch": "Cổ - gãi",
    "Drink from bottle/cup": "Uống nước từ chai/cốc",
    "Feel around in tray and pull out an object": "Mò khay và lấy đồ vật ra",
    "Glasses on/off": "Đeo/tháo kính",
    "Pinch knee/leg skin": "Véo da đầu gối/chân",
    "Pull air toward your face": "Kéo không khí về phía mặt",
    "Scratch knee/leg skin": "Gãi da đầu gối/chân",
    "Text on phone": "Nhắn tin trên điện thoại",
    "Wave hello": "Vẫy tay chào",
    "Write name in air": "Viết tên trên không",
    "Write name on leg": "Viết tên lên chân",
}


def main():
    parser = argparse.ArgumentParser(description="Plot confusion matrix from an _oof.csv file")
    parser.add_argument("oof_csv")
    parser.add_argument("--vi", action="store_true", help="Vietnamese gesture names")
    args = parser.parse_args()

    oof = pd.read_csv(args.oof_csv)
    others = sorted(set(oof["gesture"]) - set(BFRB_GESTURES))
    labels = BFRB_GESTURES + others  # BFRB first, then non-BFRB

    # each row sums to 1: share of a true gesture predicted as each gesture
    fig, ax = plt.subplots(figsize=(13, 11))
    ConfusionMatrixDisplay.from_predictions(
        oof["gesture"], oof["pred"], labels=labels, normalize="true",
        display_labels=[VI_NAMES[g] for g in labels] if args.vi else None,
        values_format=".2f", cmap="Blues", colorbar=False, ax=ax)
    ax.axhline(len(BFRB_GESTURES) - 0.5, color="red")
    ax.axvline(len(BFRB_GESTURES) - 0.5, color="red")
    ax.tick_params(axis="x", labelrotation=90)
    ax.set_title(Path(args.oof_csv).stem)
    if args.vi:
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thật")
    fig.tight_layout()

    out = Path(args.oof_csv).with_suffix(".png")
    if args.vi:
        out = out.with_stem(out.stem + "_vi")
    fig.savefig(out, dpi=120)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
