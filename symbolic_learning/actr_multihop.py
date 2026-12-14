from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

TEMPLATES = ("avoid_collision", "least_likely_incident", "safest_action")
NO_MATCH = "no_match"

from .rule_utility_learn import (
    Case,
    classification_prf,
    matched_bucket,
    stable_softmax,
)


@dataclass(frozen=True)
class ProductionRule:
    """One unflattened canonical IF/VIA/THEN rule."""

    uid: str
    template: str
    scene_if: frozenset[str]
    effective_scene_if: frozenset[str]
    ego_if: frozenset[str]
    via: tuple[str, ...]
    then: str
    support: int


@dataclass
class Hyperparams:
    alpha: float = 1.0
    beta: float = 0.5
    sigma: float = 0.1
    top_k: int = 16
    epochs: int = 20
    seed: int = 42


@dataclass
class ReasoningTrace:
    prediction: str
    retrieved_rule: str | None
    action_rule: str | None
    fired_productions: list[str]
    derived_via: list[str]
    retrieval_conflict: tuple[str, ...]
    action_conflict: tuple[str, ...]

    @property
    def fired_rule_uids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(
            uid for uid in (self.retrieved_rule, self.action_rule) if uid is not None
        ))

    @property
    def competitor_uids(self) -> tuple[str, ...]:
        chosen = set(self.fired_rule_uids)
        return tuple(sorted(
            (set(self.retrieval_conflict) | set(self.action_conflict)) - chosen
        ))

    @property
    def n_hops(self) -> int:
        return len(self.fired_productions)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, default=_json_default)
    os.replace(tmp, path)


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    raise TypeError(type(value))


def load_production_rules(kb_dir, prop_types, topk_sets):
    """Build productions from the training-only rule export."""
    rules_by_template: dict[str, tuple[ProductionRule, ...]] = {}
    for template in TEMPLATES:
        with open(kb_dir / f"{template}_rules.json", encoding="utf-8") as f:
            source = json.load(f)
        top_set = topk_sets[template] if topk_sets is not None else None
        rules = []
        for raw in source["canonical_rules"]:
            scene_if = frozenset(p for p in raw["if"] if prop_types.get(p) == "scene")
            ego_if = frozenset(p for p in raw["if"] if prop_types.get(p) == "ego")
            effective = (
                scene_if if top_set is None
                else frozenset(p for p in scene_if if p in top_set)
            )
            # Consistent with the learned lookup baseline: never admit a
            # vacuously true rule after top-k gating.
            if not effective:
                continue
            via = tuple(dict.fromkeys(raw.get("via") or ()))
            if not via:
                # A canonical rule without a bridge is still executable:
                # synthesize a private bridge so the architecture remains
                # retrieval -> imaginal -> decision.
                via = (f"direct_bridge::{template}::{raw['rule_id']}",)
            rules.append(ProductionRule(
                uid=f"{template}::{raw['rule_id']}",
                template=template,
                scene_if=scene_if,
                effective_scene_if=effective,
                ego_if=ego_if,
                via=via,
                then=raw["then"],
                support=int(raw.get("support", 1)),
            ))
        rules_by_template[template] = tuple(sorted(rules, key=lambda r: r.uid))
    return rules_by_template


class ACTRReasoner:
    """Small deterministic/stochastic production system with ACT-R-like buffers."""

    def __init__(self, rules_by_template: dict[str, tuple[ProductionRule, ...]]):
        self.rules = rules_by_template
        self.by_uid = {
            template: {rule.uid: rule for rule in rules}
            for template, rules in rules_by_template.items()
        }
        # Action conflict sets depend only on the VIA facts derived by the
        # retrieved rule.  Precompute them once; training then remains cheap.
        self._action_cache: dict[str, dict[str, tuple[str, ...]]] = {}
        for template, rules in self.rules.items():
            cache = {}
            via_sets = {r.uid: frozenset(r.via) for r in rules}
            for retrieved in rules:
                working_via = via_sets[retrieved.uid]
                cache[retrieved.uid] = tuple(
                    r.uid for r in rules if via_sets[r.uid] <= working_via
                )
            self._action_cache[template] = cache
        self._retrieval_cache: dict[tuple[str, frozenset[str]], tuple[str, ...]] = {}

    def retrieval_conflict(self, case: Case) -> tuple[str, ...]:
        key = (case.question_template, case.pred_scene)
        cached = self._retrieval_cache.get(key)
        if cached is not None:
            return cached
        matched = tuple(
            rule.uid
            for rule in self.rules[case.question_template]
            if rule.effective_scene_if <= case.pred_scene
        )
        self._retrieval_cache[key] = matched
        return matched

    @staticmethod
    def _choose(
        conflict: tuple[str, ...],
        utilities: dict[str, float],
        mode: str,
        rng: np.random.Generator | None,
    ) -> str:
        u_vec = np.asarray([utilities[uid] for uid in conflict], dtype=np.float64)
        if mode == "argmax":
            # conflict is UID-sorted, so first max is the stable tie break.
            return conflict[int(np.argmax(u_vec))]
        if mode == "sampling":
            if rng is None:
                raise ValueError("sampling mode requires an RNG")
            return conflict[int(rng.choice(len(conflict), p=stable_softmax(u_vec)))]
        raise ValueError(mode)

    def reason(
        self,
        case: Case,
        utilities: dict[str, dict[str, float]],
        mode: str,
        rng: np.random.Generator | None = None,
    ) -> ReasoningTrace:
        """Run retrieval, VIA firings, and decision conflict resolution."""
        retrieval = self.retrieval_conflict(case)
        if not retrieval:
            return ReasoningTrace(
                prediction=NO_MATCH,
                retrieved_rule=None,
                action_rule=None,
                fired_productions=[],
                derived_via=[],
                retrieval_conflict=(),
                action_conflict=(),
            )

        template = case.question_template
        u_tpl = utilities[template]
        retrieved_uid = self._choose(retrieval, u_tpl, mode, rng)
        retrieved = self.by_uid[template][retrieved_uid]

        # Buffers are represented explicitly in the trace.  Each VIA token is
        # a distinct production firing, making depth observable and testable.
        derived_via: list[str] = []
        fired = [f"retrieve::{retrieved_uid}"]
        for hop_index, proposition in enumerate(retrieved.via, start=1):
            derived_via.append(proposition)
            fired.append(f"via[{hop_index}]::{retrieved_uid}::{proposition}")

        action_conflict = self._action_cache[template][retrieved_uid]
        if not action_conflict:
            return ReasoningTrace(
                prediction=NO_MATCH,
                retrieved_rule=retrieved_uid,
                action_rule=None,
                fired_productions=fired,
                derived_via=derived_via,
                retrieval_conflict=retrieval,
                action_conflict=(),
            )
        action_uid = self._choose(action_conflict, u_tpl, mode, rng)
        action_rule = self.by_uid[template][action_uid]
        fired.append(f"decide::{action_uid}::{action_rule.then}")
        return ReasoningTrace(
            prediction=action_rule.then,
            retrieved_rule=retrieved_uid,
            action_rule=action_uid,
            fired_productions=fired,
            derived_via=derived_via,
            retrieval_conflict=retrieval,
            action_conflict=action_conflict,
        )


def initial_utilities(
    rules_by_template: dict[str, tuple[ProductionRule, ...]]
) -> dict[str, dict[str, float]]:
    return {
        template: {rule.uid: 0.0 for rule in rules}
        for template, rules in rules_by_template.items()
    }


def train_step(
    case: Case,
    reasoner: ACTRReasoner,
    utilities: dict[str, dict[str, float]],
    hp: Hyperparams,
    rng: np.random.Generator,
    diagnostics: Counter,
) -> None:
    if not case.gt_decisions:
        diagnostics["skip_empty_gt"] += 1
        return
    trace = reasoner.reason(case, utilities, "sampling", rng)
    if trace.prediction == NO_MATCH:
        diagnostics["skip_no_match"] += 1
        return
    correct = trace.prediction in case.gt_decisions
    delta = hp.alpha if correct else -hp.beta
    u_tpl = utilities[case.question_template]
    for uid in trace.fired_rule_uids:
        u_tpl[uid] += delta
    for uid in trace.competitor_uids:
        u_tpl[uid] -= hp.sigma
    diagnostics["correct" if correct else "wrong"] += 1
    diagnostics[f"hops::{matched_bucket(trace.n_hops)}"] += 1
    diagnostics["trace_rules_total"] += len(trace.fired_rule_uids)
    diagnostics["competitors_total"] += len(trace.competitor_uids)


def evaluate(
    cases: Iterable[Case],
    reasoner: ACTRReasoner,
    utilities: dict[str, dict[str, float]],
    include_predictions: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    y_true: list[str] = []
    y_pred: list[str] = []
    per_template = defaultdict(lambda: {
        "n": 0, "correct": 0, "no_match": 0, "y_true": [], "y_pred": []
    })
    hop_hist = Counter()
    retrieval_hist = Counter()
    action_hist = Counter()
    n_empty_gt = 0
    predictions = []

    for case in cases:
        if not case.gt_decisions:
            n_empty_gt += 1
            continue
        gt = sorted(case.gt_decisions)[0]
        trace = reasoner.reason(case, utilities, "argmax")
        pred = trace.prediction
        stats = per_template[case.question_template]
        stats["n"] += 1
        stats["y_true"].append(gt)
        stats["y_pred"].append(pred)
        if pred == NO_MATCH:
            stats["no_match"] += 1
        if pred in case.gt_decisions:
            stats["correct"] += 1
        y_true.append(gt)
        y_pred.append(pred)
        hop_hist[str(trace.n_hops)] += 1
        retrieval_hist[matched_bucket(len(trace.retrieval_conflict))] += 1
        action_hist[matched_bucket(len(trace.action_conflict))] += 1
        if include_predictions:
            predictions.append({
                "sample_id": case.sample_id,
                "split": case.split,
                "question_template": case.question_template,
                "gt_decisions": sorted(case.gt_decisions),
                "prediction": pred,
                "correct": pred in case.gt_decisions,
                "retrieved_rule": trace.retrieved_rule,
                "action_rule": trace.action_rule,
                "derived_via": trace.derived_via,
                "fired_productions": trace.fired_productions,
                "retrieval_conflict_size": len(trace.retrieval_conflict),
                "action_conflict_size": len(trace.action_conflict),
            })

    n_scored = len(y_true)
    n_correct = sum(t == p for t, p in zip(y_true, y_pred))
    n_no_match = sum(p == NO_MATCH for p in y_pred)
    metrics = {
        "n_scored": n_scored,
        "n_empty_gt": n_empty_gt,
        "n_correct": n_correct,
        "n_no_match": n_no_match,
        "overall_accuracy_scored": n_correct / n_scored if n_scored else 0.0,
        "no_match_rate": n_no_match / n_scored if n_scored else 0.0,
        "prf": classification_prf(y_true, y_pred),
        "hop_count_hist": dict(sorted(hop_hist.items(), key=lambda x: int(x[0]))),
        "retrieval_conflict_hist": dict(retrieval_hist),
        "action_conflict_hist": dict(action_hist),
        "per_template": {
            template: {
                "n": s["n"],
                "correct": s["correct"],
                "no_match": s["no_match"],
                "accuracy": s["correct"] / s["n"] if s["n"] else 0.0,
                "prf": classification_prf(s["y_true"], s["y_pred"]),
            }
            for template, s in per_template.items()
        },
    }
    return metrics, predictions


def utility_diagnostics(
    utilities: dict[str, dict[str, float]]
) -> dict[str, dict[str, Any]]:
    result = {}
    for template, values_by_uid in utilities.items():
        values = np.asarray(list(values_by_uid.values()), dtype=np.float64)
        result[template] = {
            "n_rules": len(values_by_uid),
            "n_zero": int(np.sum(values == 0)),
            "min": float(values.min()),
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "max": float(values.max()),
            "std": float(values.std()),
            "top10": sorted(
                values_by_uid.items(), key=lambda item: (-item[1], item[0])
            )[:10],
        }
    return result


def run_experiment(hp, rules, splits, out_dir):
    reasoner = ACTRReasoner(rules)
    train_cases = splits["train"]
    eval_sets = {"val": splits["val"]}
    selection_key = "val"
    split_mode = "split"
    utilities = initial_utilities(rules)
    shuffle_rng = np.random.default_rng(hp.seed)
    sample_rng = np.random.default_rng(hp.seed + 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "architecture": "ACT-R-like scene/retrieval/imaginal/decision buffers",
        "hyperparams": asdict(hp),
        "split_mode": split_mode,
        "selection_key": selection_key,
        "n_train_cases": len(train_cases),
        "n_canonical_rules_per_template": {
            template: len(template_rules) for template, template_rules in rules.items()
        },
        "n_productions_per_template": {
            template: sum(len(rule.via) + 2 for rule in template_rules)
            for template, template_rules in rules.items()
        },
        "ego_policy": "ego antecedents retained as metadata but not matched (case input is scene-only)",
        "utility_update": {
            "trace_correct": "+alpha to each distinct fired rule",
            "trace_wrong": "-beta to each distinct fired rule",
            "competitors": "-sigma to unselected rules in retrieval/action conflict sets",
        },
    }
    atomic_write_json(out_dir / "run_metadata.json", metadata)

    curve = []
    best_epoch = 0
    best_score = -1.0
    best_metrics = None
    best_utilities = None
    for epoch in range(1, hp.epochs + 1):
        diagnostics = Counter()
        for index in shuffle_rng.permutation(len(train_cases)):
            train_step(
                train_cases[int(index)], reasoner, utilities, hp, sample_rng, diagnostics
            )
        epoch_metrics = {}
        for name, cases in eval_sets.items():
            epoch_metrics[name], _ = evaluate(cases, reasoner, utilities)
        score = epoch_metrics[selection_key]["prf"]["micro"]["f1"]
        curve.append({
            "epoch": epoch,
            "selection_micro_f1": score,
            "train_diagnostics": dict(diagnostics),
            "metrics": {
                name: {
                    "accuracy": metrics["overall_accuracy_scored"],
                    "micro_f1": metrics["prf"]["micro"]["f1"],
                    "macro_f1": metrics["prf"]["macro"]["f1"],
                    "weighted_f1": metrics["prf"]["weighted"]["f1"],
                    "no_match_rate": metrics["no_match_rate"],
                }
                for name, metrics in epoch_metrics.items()
            },
        })
        print(
            f"[top_k={hp.top_k or 'full':>4} {split_mode} epoch={epoch:02d}] "
            + " ".join(
                f"{name}:acc={m['overall_accuracy_scored']:.4f},"
                f"microF1={m['prf']['micro']['f1']:.4f}"
                for name, m in epoch_metrics.items()
            )
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = epoch_metrics
            best_utilities = {
                template: dict(values) for template, values in utilities.items()
            }

    assert best_metrics is not None and best_utilities is not None
    # Score test only after choosing the best validation epoch.
    best_metrics["test"], _ = evaluate(splits["test"], reasoner, best_utilities)
    result = {
        "best_epoch": best_epoch,
        "selection_criterion": f"max {selection_key} micro_f1",
        "best_score": best_score,
        "hyperparams": asdict(hp),
        "split_mode": split_mode,
        "learning_curve": curve,
        "final_metrics": best_metrics,
        "utility_diagnostics": utility_diagnostics(best_utilities),
    }
    atomic_write_json(out_dir / "best_utilities.json", {
        "best_epoch": best_epoch,
        "hyperparams": asdict(hp),
        "utilities": best_utilities,
    })
    atomic_write_json(out_dir / "learning_curve.json", result)
    return result


