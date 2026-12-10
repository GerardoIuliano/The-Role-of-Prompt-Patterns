"""Paired permutation tests and bootstrap confidence intervals for review response.

The script compares two configurations over the intersection of contracts present
in both result folders. Each configuration is summarized by the mean prediction
rate over its runs for every contract and class. The main comparison uses a
paired permutation test on per-contract multi-label F1 deltas, and per-class
p-values are adjusted with Benjamini-Hochberg across the nine vulnerability
classes.
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

from _review_analysis import MODEL_CLASSES, bh_adjust, load_gold, load_prediction_runs


def mean_prediction_rates(
    runs: List[Mapping[Tuple[str, str], Mapping[str, int]]],
    contract_keys: Sequence[Tuple[str, str]],
    categories: Sequence[str] = MODEL_CLASSES,
) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Average binary predictions across runs into per-contract per-class rates."""
    rates: Dict[Tuple[str, str], Dict[str, float]] = {}
    for key in contract_keys:
        rates[key] = {}
        for cls in categories:
            votes = [run.get(key, {}).get(cls, 0) for run in runs]
            rates[key][cls] = sum(votes) / len(votes)
    return rates


def contract_f1_values(
    gold: Mapping[Tuple[str, str], Mapping[str, int]],
    rates: Mapping[Tuple[str, str], Mapping[str, float]],
    contract_keys: Iterable[Tuple[str, str]],
    categories: Sequence[str] = MODEL_CLASSES,
) -> Dict[Tuple[str, str], float]:
    """Compute a per-contract multi-label F1 from mean prediction rates."""
    scores: Dict[Tuple[str, str], float] = {}
    for key in contract_keys:
        tp = fp = fn = 0.0
        for cls in categories:
            p = float(rates[key].get(cls, 0.0))
            y = int(gold[key].get(cls, 0))
            tp += p * y
            fp += p * (1 - y)
            fn += (1 - p) * y
        denom = 2 * tp + fp + fn
        scores[key] = (2 * tp / denom) if denom else 0.0
    return scores


def class_f1_from_rates(
    gold: Mapping[Tuple[str, str], Mapping[str, int]],
    rates: Mapping[Tuple[str, str], Mapping[str, float]],
    contract_keys: Iterable[Tuple[str, str]],
    cls: str,
) -> float:
    """Compute benchmark-level F1 for a single class from mean prediction rates."""
    tp = fp = fn = 0.0
    for key in contract_keys:
        p = float(rates[key].get(cls, 0.0))
        y = int(gold[key].get(cls, 0))
        tp += p * y
        fp += p * (1 - y)
        fn += (1 - p) * y
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def class_f1_from_scalar_rates(
    gold: Mapping[Tuple[str, str], Mapping[str, int]],
    rates: Mapping[Tuple[str, str], float],
    contract_keys: Iterable[Tuple[str, str]],
    cls: str,
) -> float:
    """Compute benchmark-level F1 for one class from contract-wise rates."""
    tp = fp = fn = 0.0
    for key in contract_keys:
        p = float(rates[key])
        y = int(gold[key].get(cls, 0))
        tp += p * y
        fp += p * (1 - y)
        fn += (1 - p) * y
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def paired_permutation_test(
    keys: Sequence[Tuple[str, str]],
    left_values: Mapping[Tuple[str, str], float],
    right_values: Mapping[Tuple[str, str], float],
    statistic: Callable[[Sequence[Tuple[str, str]], Mapping[Tuple[str, str], float]], float],
    n_permutations: int,
    seed: int,
) -> Dict[str, float]:
    """Monte Carlo paired permutation test by swapping contract-level values."""
    rng = random.Random(seed)
    observed = statistic(keys, left_values) - statistic(keys, right_values)
    extreme = 0
    for _ in range(n_permutations):
        perm_left = {}
        perm_right = {}
        for key in keys:
            if rng.random() < 0.5:
                perm_left[key] = right_values[key]
                perm_right[key] = left_values[key]
            else:
                perm_left[key] = left_values[key]
                perm_right[key] = right_values[key]
        perm_stat = statistic(keys, perm_left) - statistic(keys, perm_right)
        if abs(perm_stat) >= abs(observed):
            extreme += 1
    p_value = (extreme + 1) / (n_permutations + 1)
    return {"observed_delta": observed, "p_value": p_value}


def bootstrap_ci(
    keys: Sequence[Tuple[str, str]],
    left_values: Mapping[Tuple[str, str], float],
    right_values: Mapping[Tuple[str, str], float],
    statistic: Callable[[Sequence[Tuple[str, str]], Mapping[Tuple[str, str], float]], float],
    n_bootstrap: int,
    seed: int,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Percentile bootstrap CI for the mean delta."""
    rng = random.Random(seed)
    deltas: List[float] = []
    for _ in range(n_bootstrap):
        sample = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
        deltas.append(statistic(sample, left_values) - statistic(sample, right_values))
    deltas.sort()
    lower_idx = max(0, int((alpha / 2) * len(deltas)))
    upper_idx = min(len(deltas) - 1, int((1 - alpha / 2) * len(deltas)) - 1)
    if upper_idx < lower_idx:
        upper_idx = lower_idx
    return {"ci_low": deltas[lower_idx], "ci_high": deltas[upper_idx]}


def mean_stat(values: Mapping[Tuple[str, str], float]) -> float:
    return sum(values.values()) / len(values)


def mean_stat_on_sample(
    sample: Sequence[Tuple[str, str]],
    values: Mapping[Tuple[str, str], float],
) -> float:
    return sum(values[k] for k in sample) / len(sample)


def effect_sizes(values_left: Mapping[Tuple[str, str], float], values_right: Mapping[Tuple[str, str], float]) -> Dict[str, float]:
    """Compute paired Cohen's d and rank-biserial correlation for contract-level deltas."""
    diffs = [values_left[k] - values_right[k] for k in values_left]
    mean_diff = sum(diffs) / len(diffs)
    if len(diffs) > 1:
        variance = sum((x - mean_diff) ** 2 for x in diffs) / (len(diffs) - 1)
        sd = variance ** 0.5
    else:
        sd = 0.0
    cohens_d = mean_diff / sd if sd else 0.0
    wins = sum(1 for x in diffs if x > 0)
    losses = sum(1 for x in diffs if x < 0)
    rank_biserial = (wins - losses) / (wins + losses) if (wins + losses) else 0.0
    return {
        "mean_diff": mean_diff,
        "paired_cohens_d": cohens_d,
        "rank_biserial": rank_biserial,
    }


def class_f1_on_sample(
    gold: Mapping[Tuple[str, str], Mapping[str, int]],
    sample: Sequence[Tuple[str, str]],
    rates: Mapping[Tuple[str, str], float],
    cls: str,
) -> float:
    tp = fp = fn = 0.0
    for key in sample:
        p = float(rates[key])
        y = int(gold[key].get(cls, 0))
        tp += p * y
        fp += p * (1 - y)
        fn += (1 - p) * y
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired permutation tests for two prompt configurations.")
    parser.add_argument("--gold", default="smartbugs-curated/vulnerabilities.json", help="Path to vulnerabilities.json")
    parser.add_argument("--left", required=True, help="Prediction directory for configuration A")
    parser.add_argument("--right", required=True, help="Prediction directory for configuration B")
    parser.add_argument("--permutations", type=int, default=10000, help="Number of random permutations")
    parser.add_argument("--bootstrap", type=int, default=10000, help="Number of bootstrap resamples")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text")
    args = parser.parse_args()

    gold = load_gold(args.gold)
    left_runs = load_prediction_runs(args.left)
    right_runs = load_prediction_runs(args.right)
    if not left_runs:
        raise SystemExit(f"No *_output.json files found in {args.left}")
    if not right_runs:
        raise SystemExit(f"No *_output.json files found in {args.right}")

    contract_keys = sorted(set(gold) & set(left_runs[0]) & set(right_runs[0]))
    if not contract_keys:
        raise SystemExit("No overlapping contracts between gold and both prediction folders.")

    left_rates = mean_prediction_rates(left_runs, contract_keys)
    right_rates = mean_prediction_rates(right_runs, contract_keys)

    left_contract_f1 = contract_f1_values(gold, left_rates, contract_keys)
    right_contract_f1 = contract_f1_values(gold, right_rates, contract_keys)
    left_mean_f1 = mean_stat(left_contract_f1)
    right_mean_f1 = mean_stat(right_contract_f1)
    overall_effect = effect_sizes(left_contract_f1, right_contract_f1)

    overall_perm = paired_permutation_test(
        keys=contract_keys,
        left_values=left_contract_f1,
        right_values=right_contract_f1,
        statistic=mean_stat_on_sample,
        n_permutations=args.permutations,
        seed=args.seed,
    )
    overall_ci = bootstrap_ci(
        keys=contract_keys,
        left_values=left_contract_f1,
        right_values=right_contract_f1,
        statistic=mean_stat_on_sample,
        n_bootstrap=args.bootstrap,
        seed=args.seed + 1,
    )

    per_class_rows = []
    pvalues = []
    for idx, cls in enumerate(MODEL_CLASSES):
        left_class_f1 = class_f1_from_rates(gold, left_rates, contract_keys, cls)
        right_class_f1 = class_f1_from_rates(gold, right_rates, contract_keys, cls)

        class_stat = lambda sample, values, _cls=cls: class_f1_on_sample(gold, sample, values, _cls)
        perm = paired_permutation_test(
            keys=contract_keys,
            left_values={k: left_rates[k].get(cls, 0.0) for k in contract_keys},
            right_values={k: right_rates[k].get(cls, 0.0) for k in contract_keys},
            statistic=class_stat,
            n_permutations=args.permutations,
            seed=args.seed + 10 + idx,
        )
        ci = bootstrap_ci(
            keys=contract_keys,
            left_values={k: left_rates[k].get(cls, 0.0) for k in contract_keys},
            right_values={k: right_rates[k].get(cls, 0.0) for k in contract_keys},
            statistic=class_stat,
            n_bootstrap=args.bootstrap,
            seed=args.seed + 110 + idx,
        )

        per_class_rows.append(
            {
                "class": cls,
                "left_f1": left_class_f1,
                "right_f1": right_class_f1,
                "delta_f1": left_class_f1 - right_class_f1,
                "p_value": perm["p_value"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
            }
        )
        pvalues.append(perm["p_value"])

    qvalues = bh_adjust(pvalues)
    for row, q in zip(per_class_rows, qvalues):
        row["bh_q_value"] = q

    report = {
        "left_dir": args.left,
        "right_dir": args.right,
        "n_contracts": len(contract_keys),
        "n_left_runs": len(left_runs),
        "n_right_runs": len(right_runs),
        "overall": {
            "left_mean_f1": left_mean_f1,
            "right_mean_f1": right_mean_f1,
            "delta_f1": overall_perm["observed_delta"],
            "paired_cohens_d": overall_effect["paired_cohens_d"],
            "rank_biserial": overall_effect["rank_biserial"],
            "p_value": overall_perm["p_value"],
            "ci_low": overall_ci["ci_low"],
            "ci_high": overall_ci["ci_high"],
        },
        "per_class": per_class_rows,
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    print(f"Contracts evaluated: {len(contract_keys)}")
    print(f"Left runs: {len(left_runs)}")
    print(f"Right runs: {len(right_runs)}")
    print(
        "Overall mean per-contract F1: "
        f"left={left_mean_f1:.4f}, right={right_mean_f1:.4f}, delta={overall_perm['observed_delta']:.4f}, "
        f"d={overall_effect['paired_cohens_d']:.4f}, rbc={overall_effect['rank_biserial']:.4f}, "
        f"p={overall_perm['p_value']:.6g}, CI95=[{overall_ci['ci_low']:.4f}, {overall_ci['ci_high']:.4f}]"
    )
    print("Per-class F1 with permutation test, bootstrap CI, and BH correction")
    for row in per_class_rows:
        print(
            f"- {row['class']}: left={row['left_f1']:.4f}, right={row['right_f1']:.4f}, "
            f"delta={row['delta_f1']:.4f}, p={row['p_value']:.6g}, q={row['bh_q_value']:.6g}, "
            f"CI95=[{row['ci_low']:.4f}, {row['ci_high']:.4f}]"
        )


if __name__ == "__main__":
    main()
