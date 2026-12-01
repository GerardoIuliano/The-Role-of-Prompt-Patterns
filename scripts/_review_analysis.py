"""Shared helpers for review-time statistical analysis."""

from __future__ import annotations

import json
import os
from collections import Counter
from math import comb
from typing import Dict, Iterable, List, Mapping, Tuple


MODEL_CLASSES = [
    "access_control",
    "arithmetic",
    "bad_randomness",
    "denial_of_service",
    "front_running",
    "reentrancy",
    "short_addresses",
    "time_manipulation",
    "unchecked_low_level_calls",
]

DISPLAY_NAMES = {
    "access_control": "Access Control",
    "arithmetic": "Arithmetic",
    "bad_randomness": "Bad Randomness",
    "denial_of_service": "Denial Of Service",
    "front_running": "Front Running",
    "reentrancy": "Reentrancy",
    "short_addresses": "Short Addresses",
    "time_manipulation": "Time Manipulation",
    "unchecked_low_level_calls": "Unchecked Low Level Calls",
}


def normalize_label(value: str) -> str:
    return value.lower().replace(" ", "_").replace("-", "_")


def load_gold(gold_path: str) -> Dict[Tuple[str, str], Dict[str, int]]:
    """Load the gold annotations as multi-label binary vectors."""
    with open(gold_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    gold: Dict[Tuple[str, str], Dict[str, int]] = {}
    for item in raw:
        key = (item["name"], item["path"].split("/")[1])
        labels = {c: 0 for c in MODEL_CLASSES}
        for vul in item.get("vulnerabilities", []):
            category = vul.get("category")
            if category in labels:
                labels[category] = 1
        gold[key] = labels
    return gold


def load_prediction_runs(pred_dir: str) -> List[Dict[Tuple[str, str], Dict[str, int]]]:
    """Load every *_output.json file in a prediction directory."""
    run_paths = sorted(
        os.path.join(pred_dir, name)
        for name in os.listdir(pred_dir)
        if name.endswith("_output.json")
    )
    runs: List[Dict[Tuple[str, str], Dict[str, int]]] = []
    for path in run_paths:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        run: Dict[Tuple[str, str], Dict[str, int]] = {}
        for item in raw:
            key = (item["file_name"], item["category"])
            run[key] = parse_findings(item.get("findings", ""))
        runs.append(run)
    return runs


def parse_findings(findings_raw: str) -> Dict[str, int]:
    """Parse a textual finding block into a binary label map."""
    findings: Dict[str, int] = {}
    for line in findings_raw.strip().splitlines():
        if ": " not in line:
            continue
        key, val = line.split(": ", 1)
        try:
            findings[normalize_label(key.strip())] = int(val.strip())
        except ValueError:
            continue
    return findings


def bh_adjust(pvalues: List[float]) -> List[float]:
    """Benjamini-Hochberg correction."""
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    qvals = [0.0] * m
    for rank, idx in enumerate(order, start=1):
        qvals[idx] = pvalues[idx] * m / rank
    running_min = 1.0
    for idx in reversed(order):
        running_min = min(running_min, qvals[idx])
        qvals[idx] = min(1.0, running_min)
    return qvals


def exact_two_sided_sign_test(positive: int, negative: int) -> float:
    """Exact two-sided binomial sign test, ignoring ties."""
    n = positive + negative
    if n == 0:
        return 1.0
    k = min(positive, negative)
    pk = comb(n, k) / (2**n)
    p_value = 0.0
    for i in range(n + 1):
        pi = comb(n, i) / (2**n)
        if pi <= pk + 1e-15:
            p_value += pi
    return min(1.0, p_value)


def contract_class_correctness(
    gold: Mapping[Tuple[str, str], Mapping[str, int]],
    run: Mapping[Tuple[str, str], Mapping[str, int]],
    contract_keys: Iterable[Tuple[str, str]],
) -> Dict[Tuple[str, str], Dict[str, int]]:
    """Return binary correctness per contract and class for one run."""
    scores: Dict[Tuple[str, str], Dict[str, int]] = {}
    for key in contract_keys:
        gt = gold[key]
        pred = run.get(key, {})
        scores[key] = {
            cls: int(pred.get(cls, 0) == gt.get(cls, 0))
            for cls in MODEL_CLASSES
        }
    return scores


def mean_correctness_over_runs(
    gold: Mapping[Tuple[str, str], Mapping[str, int]],
    runs: List[Mapping[Tuple[str, str], Mapping[str, int]]],
    contract_keys: Iterable[Tuple[str, str]],
) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Mean correctness per contract and class across all runs."""
    keys = list(contract_keys)
    per_run = [contract_class_correctness(gold, run, keys) for run in runs]
    averaged: Dict[Tuple[str, str], Dict[str, float]] = {}
    for key in keys:
        averaged[key] = {}
        for cls in MODEL_CLASSES:
            averaged[key][cls] = sum(run_scores[key][cls] for run_scores in per_run) / len(per_run)
    return averaged


def majority_vote_predictions(
    runs: List[Mapping[Tuple[str, str], Mapping[str, int]]],
    contract_keys: Iterable[Tuple[str, str]],
) -> Dict[Tuple[str, str], Dict[str, int]]:
    """Majority vote per contract and class across runs."""
    keys = list(contract_keys)
    maj: Dict[Tuple[str, str], Dict[str, int]] = {}
    for key in keys:
        maj[key] = {}
        for cls in MODEL_CLASSES:
            votes = [run.get(key, {}).get(cls, 0) for run in runs]
            maj[key][cls] = 1 if sum(votes) >= (len(runs) / 2) else 0
    return maj


def baseline_counts(
    gold: Mapping[Tuple[str, str], Mapping[str, int]],
    contract_keys: Iterable[Tuple[str, str]],
) -> Counter:
    counts = Counter()
    for key in contract_keys:
        for cls in MODEL_CLASSES:
            counts[cls] += int(gold[key].get(cls, 0))
    return counts
