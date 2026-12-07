"""Model başarısını ölçen metrikler."""

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)


def compute_metrics(y_true, y_prob, threshold=0.5):
    """Gerçek etiketler ve modelin olasılık tahminlerinden metrikleri hesaplar.

    y_prob: 0-1 arası olasılıklar (sigmoid sonrası).
    """
    y_pred = [1 if p >= threshold else 0 for p in y_prob]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else float("nan"),
    }


def print_metrics(name, m):
    print(f"\n=== {name} ===")
    print(f"  Accuracy : {m['accuracy']:.4f}")
    print(f"  Precision: {m['precision']:.4f}")
    print(f"  Recall   : {m['recall']:.4f}")
    print(f"  F1       : {m['f1']:.4f}")
    print(f"  ROC-AUC  : {m['roc_auc']:.4f}")
