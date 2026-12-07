"""Egitilmis modeli test verisinde degerlendirir ve karmasiklik matrisi cizer.

Calistir (proje kokunden):
    python src/evaluate.py --data data/processed/synthetic.csv
"""

import argparse
import os
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from dataset import DNSDataset
from model import CharCNN
from preprocess import make_splits
from metrics import compute_metrics, print_metrics
from train import predict_proba

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/synthetic.csv")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "charcnn.pt"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(args.data)
    _, _, test_df = make_splits(df, seed=args.seed)   # train.py ile ayni bolme
    test_ds = DNSDataset(test_df["domain"], test_df["label"])
    test_loader = DataLoader(test_ds, batch_size=256)

    model = CharCNN().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))

    y_true, y_prob = predict_proba(model, test_loader, device)
    y_pred = [1 if p >= 0.5 else 0 for p in y_prob]

    print_metrics("CNN - TEST", compute_metrics(y_true, y_prob))
    print("\nSiniflandirma raporu:")
    print(classification_report(y_true, y_pred, target_names=["normal", "tunnel"]))

    cm = confusion_matrix(y_true, y_pred)
    print("Karmasiklik matrisi (satir=gercek, sutun=tahmin):")
    print("            tahmin:normal  tahmin:tunnel")
    print(f"gercek:normal   {cm[0,0]:8d}   {cm[0,1]:12d}")
    print(f"gercek:tunnel   {cm[1,0]:8d}   {cm[1,1]:12d}")

    _save_confusion(cm)

    # Yanlis yakalananlara ornek (hata analizi -> rapor icin degerli)
    wrong = [(d, t, p) for d, t, p in zip(test_df["domain"], y_true, y_pred) if t != p]
    if wrong:
        print(f"\n{len(wrong)} yanlis tahmin. Ilk 10 ornek:")
        for d, t, p in wrong[:10]:
            etiket = "tunnel" if t == 1 else "normal"
            print(f"  [gercek={etiket}] {d[:70]}")


def _save_confusion(cm):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    out = os.path.join(ROOT, "reports", "confusion_matrix.png")
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["normal", "tunnel"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["normal", "tunnel"])
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="black", fontsize=14)
    ax.set_title("Karmasiklik Matrisi")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"\nKarmasiklik matrisi kaydedildi -> {out}")


if __name__ == "__main__":
    main()
