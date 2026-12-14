"""Core scoring and sampling utilities shared with the multi-hop reasoner."""
from dataclasses import dataclass
from collections import Counter
import numpy as np

NO_MATCH = "no_match"

@dataclass
class Case:
    sample_id: str
    question_template: str
    split: str
    pred_scene: frozenset
    gt_decisions: frozenset


def stable_softmax(u_vec: np.ndarray) -> np.ndarray:
    m = float(u_vec.max())
    z = np.exp(u_vec - m)
    Z = z.sum()
    if Z <= 0.0 or not np.isfinite(Z):     # degenerate guard, should not occur
        return np.full_like(u_vec, 1.0 / len(u_vec))
    p = z / Z
    p /= p.sum()                            # renormalize for float drift
    return p

def matched_bucket(n: int) -> str:
    if n == 0: return "0"
    if n == 1: return "1"
    if n <= 5: return "2-5"
    if n <= 20: return "6-20"
    if n <= 100: return "21-100"
    if n <= 500: return "101-500"
    return "500+"
def classification_prf(y_true: list, y_pred: list) -> dict:
    """Multi-class per-label precision/recall/F1 + macro / micro / weighted.

    Convention: predicted no_match is a distinct label (surfaces in per-class
    breakdown as 'no_match'), but macro/weighted averages are computed over the
    UNION of true and predicted labels EXCLUDING no_match — so a model that
    always predicts no_match doesn't get a free pass in the per-class table.
    """
    if not y_true:
        return {"per_class": {}, "macro": None, "micro": None, "weighted": None,
                "n_scored": 0}
    labels_true = set(y_true)
    labels_pred = set(y_pred)
    all_labels = sorted(labels_true | labels_pred)

    per_class = {}
    for lbl in all_labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        support = sum(1 for t in y_true if t == lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[lbl] = {
            "precision": prec, "recall": rec, "f1": f1,
            "support": support, "tp": tp, "fp": fp, "fn": fn,
        }

    # macro/weighted averaged over labels present in y_true (i.e. real classes)
    real_classes = sorted(labels_true - {NO_MATCH})
    if not real_classes:
        real_classes = sorted(labels_true)
    total_support = sum(per_class[c]["support"] for c in real_classes)
    macro_prec = sum(per_class[c]["precision"] for c in real_classes) / len(real_classes)
    macro_rec = sum(per_class[c]["recall"] for c in real_classes) / len(real_classes)
    macro_f1 = sum(per_class[c]["f1"] for c in real_classes) / len(real_classes)
    weighted_prec = sum(per_class[c]["precision"] * per_class[c]["support"]
                        for c in real_classes) / total_support if total_support else 0.0
    weighted_rec = sum(per_class[c]["recall"] * per_class[c]["support"]
                       for c in real_classes) / total_support if total_support else 0.0
    weighted_f1 = sum(per_class[c]["f1"] * per_class[c]["support"]
                      for c in real_classes) / total_support if total_support else 0.0

    # micro over real classes: aggregate TP/FP/FN
    tp_sum = sum(per_class[c]["tp"] for c in real_classes)
    fp_sum = sum(per_class[c]["fp"] for c in real_classes)
    fn_sum = sum(per_class[c]["fn"] for c in real_classes)
    micro_prec = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) else 0.0
    micro_rec = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) else 0.0
    micro_f1 = 2 * micro_prec * micro_rec / (micro_prec + micro_rec) \
        if (micro_prec + micro_rec) else 0.0

    return {
        "per_class": per_class,
        "real_classes": real_classes,
        "macro":    {"precision": macro_prec,    "recall": macro_rec,    "f1": macro_f1},
        "weighted": {"precision": weighted_prec, "recall": weighted_rec, "f1": weighted_f1},
        "micro":    {"precision": micro_prec,    "recall": micro_rec,    "f1": micro_f1},
        "n_scored": len(y_true),
        "n_labels_including_pred_only": len(all_labels),
    }

