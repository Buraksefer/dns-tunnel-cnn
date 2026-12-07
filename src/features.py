"""Karşılaştırma (baseline) modeli: elle özellik çıkarma + Random Forest.

CNN'in neye göre 'iyi' olduğunu göstermek için klasik bir yöntem kuruyoruz.
CNN desenleri kendisi öğrenirken, burada özellikleri BİZ elle hesaplıyoruz.
"""

import math
import os
import sys
from collections import Counter

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import make_splits
from metrics import compute_metrics, print_metrics


def shannon_entropy(s: str) -> float:
    """Bir metnin ne kadar 'rastgele' olduğunu ölçer. Yüksekse şüpheli."""
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_features(domain: str) -> dict:
    """Bir alan adından sayısal özellikler çıkarır."""
    domain = str(domain).lower().rstrip(".")
    sub = domain.split(".")[0]             # en soldaki parça (veri burada saklanır)
    length = max(len(domain), 1)
    return {
        "length": len(domain),
        "sub_length": len(sub),
        "num_dots": domain.count("."),
        "digit_ratio": sum(c.isdigit() for c in domain) / length,
        "entropy": shannon_entropy(domain),
        "vowel_ratio": sum(c in "aeiou" for c in domain) / length,
    }


def build_feature_matrix(domains):
    return pd.DataFrame([extract_features(d) for d in domains])


def run_baseline(csv_path: str, seed: int = 42):
    df = pd.read_csv(csv_path)
    train_df, val_df, test_df = make_splits(df, seed=seed)

    X_train = build_feature_matrix(train_df["domain"])
    X_test = build_feature_matrix(test_df["domain"])
    y_train = train_df["label"].values
    y_test = test_df["label"].values

    clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_test)[:, 1]
    m = compute_metrics(y_test, probs)
    print_metrics("Random Forest (baseline)", m)

    # Hangi özellik ne kadar işe yaradı?
    importances = sorted(
        zip(X_train.columns, clf.feature_importances_),
        key=lambda t: t[1], reverse=True,
    )
    print("\nÖzellik önemleri:")
    for name, imp in importances:
        print(f"  {name:12s}: {imp:.3f}")
    return m


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/synthetic.csv"
    run_baseline(path)
