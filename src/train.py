"""CNN modelini egitir.

Calistir (proje kokunden):
    python src/train.py --data data/processed/synthetic.csv --epochs 15

Yaptiklari:
    - Veriyi domain bazinda boler (sizinti onlenir)
    - CharCNN modelini GPU'da egitir
    - En iyi modeli models/charcnn.pt dosyasina kaydeder
    - Egitim grafigini reports/training_curve.png olarak kaydeder
    - Test metriklerini ekrana yazar
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import MAX_LEN
from dataset import DNSDataset
from model import CharCNN
from preprocess import make_splits
from metrics import compute_metrics, print_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def predict_proba(model, loader, device):
    """Bir veri yukleyici uzerinde modeli calistirip olasilik ve etiket dondurur."""
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            p = torch.sigmoid(logits).cpu().numpy()
            probs.extend(p.tolist())
            labels.extend(yb.numpy().tolist())
    return np.array(labels), np.array(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/synthetic.csv")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Cihaz: {device}")
    if device == "cuda":
        print(f"GPU  : {torch.cuda.get_device_name(0)}")

    # --- Veriyi oku ve bol ---
    df = pd.read_csv(args.data)
    train_df, val_df, test_df = make_splits(df, seed=args.seed)
    print(f"Egitim: {len(train_df)}  Dogrulama: {len(val_df)}  Test: {len(test_df)}")

    train_ds = DNSDataset(train_df["domain"], train_df["label"])
    val_ds = DNSDataset(val_df["domain"], val_df["label"])
    test_ds = DNSDataset(test_df["domain"], test_df["label"])

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch)
    test_loader = DataLoader(test_ds, batch_size=args.batch)

    # --- Model, kayip, optimizasyon ---
    model = CharCNN().to(device)

    # Sinif dengesizligi: normal sorgular genelde daha fazla olur.
    # pos_weight ile azinlik sinifa (tunnel) daha cok agirlik veririz.
    n_pos = max(int(train_df["label"].sum()), 1)
    n_neg = max(len(train_df) - n_pos, 1)
    pos_weight = torch.tensor([n_neg / n_pos], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_f1 = -1.0
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    model_path = os.path.join(ROOT, "models", "charcnn.pt")

    for epoch in range(1, args.epochs + 1):
        # --- Egitim ---
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        train_loss = total_loss / len(train_ds)

        # --- Dogrulama ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                val_loss += criterion(logits, yb).item() * len(xb)
        val_loss /= len(val_ds)

        y_val, p_val = predict_proba(model, val_loader, device)
        val_m = compute_metrics(y_val, p_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_m["f1"])

        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | "
              f"val_F1 {val_m['f1']:.4f}")

        # En iyi (dogrulama F1'ine gore) modeli sakla
        if val_m["f1"] > best_f1:
            best_f1 = val_m["f1"]
            torch.save(model.state_dict(), model_path)

    print(f"\nEn iyi model kaydedildi -> {model_path} (val F1={best_f1:.4f})")

    # --- Test (en iyi modelle) ---
    model.load_state_dict(torch.load(model_path, map_location=device))
    y_test, p_test = predict_proba(model, test_loader, device)
    test_m = compute_metrics(y_test, p_test)
    print_metrics("CNN - TEST", test_m)

    _save_curve(history)


def _save_curve(history):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    out = os.path.join(ROOT, "reports", "training_curve.png")
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, history["train_loss"], label="egitim")
    ax1.plot(epochs, history["val_loss"], label="dogrulama")
    ax1.set_title("Kayip (loss)")
    ax1.set_xlabel("epoch"); ax1.legend()
    ax2.plot(epochs, history["val_f1"], color="green")
    ax2.set_title("Dogrulama F1")
    ax2.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"Egitim grafigi kaydedildi -> {out}")


if __name__ == "__main__":
    main()
