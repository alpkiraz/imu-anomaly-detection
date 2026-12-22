"""Step 2: how good is a detector? The same report is used for every method."""
import numpy as np
from sklearn.metrics import roc_auc_score


def confusion(labels, predicted):
    labels = np.asarray(labels).astype(bool)
    predicted = np.asarray(predicted).astype(bool)
    tp = int(np.sum(predicted & labels))
    fp = int(np.sum(predicted & ~labels))
    fn = int(np.sum(~predicted & labels))                                       # BOŞLUK 7
    tn = int(np.sum(~predicted & ~labels))
    return tp, fp, fn, tn


def precision_recall_f1(labels, predicted):
    tp, fp, fn, _ = confusion(labels, predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0     # of the alarms, how many were real
    recall = tp / (tp + fn) if tp + fn else 0.0        # of the real faults, how many we caught  # BOŞLUK 8
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def report(scores, labels, kinds, threshold):
    """Per fault kind: recall and ROC-AUC against all normal windows. Plus overall numbers."""
    scores, labels, kinds = map(np.asarray, (scores, labels, kinds))
    predicted = scores > threshold
    rows = {}
    normal = kinds == "normal"
    for kind in sorted(set(kinds) - {"normal"}):
        sel = (kinds == kind) | normal
        rows[kind] = {
            "recall": float(predicted[kinds == kind].mean()),
            "auc": float(roc_auc_score(labels[sel], scores[sel])),
        }
    p, r, f1 = precision_recall_f1(labels, predicted)
    rows["all"] = {"precision": p, "recall": r, "f1": f1,
                   "auc": float(roc_auc_score(labels, scores)),
                   "false_alarm_rate": float(predicted[normal].mean())}
    return rows


def print_report(name, rows):
    print(f"\n== {name} ==")
    print(f"{'kind':<10} {'recall':>7} {'AUC':>6}")
    for kind, r in rows.items():
        if kind != "all":
            print(f"{kind:<10} {r['recall']:7.2f} {r['auc']:6.3f}")
    a = rows["all"]
    print(f"{'all':<10} {a['recall']:7.2f} {a['auc']:6.3f}   precision {a['precision']:.2f}"
          f"  F1 {a['f1']:.2f}  false alarms {a['false_alarm_rate']:.1%}")
