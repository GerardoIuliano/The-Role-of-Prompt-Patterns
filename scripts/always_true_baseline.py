"""Compute an always-positive baseline on the annotated benchmark."""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

from _review_analysis import MODEL_CLASSES, baseline_counts, load_gold


def compute_metrics(counts, n_contracts: int) -> Dict[str, object]:
    per_class: List[Dict[str, object]] = []
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0
    for cls in MODEL_CLASSES:
        positives = counts[cls]
        prevalence = positives / n_contracts if n_contracts else 0.0
        precision = prevalence
        recall = 1.0 if n_contracts else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class.append(
            {
                "class": cls,
                "positives": int(positives),
                "prevalence": round(prevalence, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
            }
        )
        macro_precision += precision
        macro_recall += recall
        macro_f1 += f1

    macro_precision /= len(MODEL_CLASSES)
    macro_recall /= len(MODEL_CLASSES)
    macro_f1 /= len(MODEL_CLASSES)

    micro_pos = sum(counts[c] for c in MODEL_CLASSES)
    micro_precision = micro_pos / (len(MODEL_CLASSES) * n_contracts) if n_contracts else 0.0
    micro_recall = 1.0 if n_contracts else 0.0
    micro_f1 = (2 * micro_precision * micro_recall / (micro_precision + micro_recall)) if (micro_precision + micro_recall) else 0.0

    return {
        "per_class": per_class,
        "macro_avg": {
            "precision": round(macro_precision, 4),
            "recall": round(macro_recall, 4),
            "f1_score": round(macro_f1, 4),
        },
        "micro_avg": {
            "precision": round(micro_precision, 4),
            "recall": round(micro_recall, 4),
            "f1_score": round(micro_f1, 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Always-positive baseline for the review response.")
    parser.add_argument(
        "--gold",
        default="smartbugs-curated/vulnerabilities.json",
        help="Path to vulnerabilities.json",
    )
    parser.add_argument(
        "--pred-dir",
        default=None,
        help="Optional prediction directory; if set, the baseline is computed on the intersection of gold and prediction keys.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the report as JSON instead of a human-readable table.",
    )
    args = parser.parse_args()

    gold = load_gold(args.gold)
    if args.pred_dir:
        from _review_analysis import load_prediction_runs

        runs = load_prediction_runs(args.pred_dir)
        if not runs:
            raise SystemExit(f"No *_output.json files found in {args.pred_dir}")
        contract_keys = sorted(set(gold) & set(runs[0]))
    else:
        contract_keys = sorted(k for k in gold if any(gold[k].get(cls, 0) for cls in MODEL_CLASSES))

    counts = baseline_counts(gold, contract_keys)
    report = {
        "n_contracts": len(contract_keys),
        "n_gold_entries": len(gold),
        "counts_by_class": {cls: int(counts[cls]) for cls in MODEL_CLASSES},
        "metrics": compute_metrics(counts, len(contract_keys)),
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    print(f"Contracts evaluated: {len(contract_keys)}")
    print(f"Gold entries loaded: {len(gold)}")
    print("Always-positive baseline")
    for row in report["metrics"]["per_class"]:
        print(
            f"- {row['class']}: positives={row['positives']}, prevalence={row['prevalence']:.4f}, "
            f"precision={row['precision']:.4f}, recall={row['recall']:.4f}, f1={row['f1_score']:.4f}"
        )
    print(
        "Macro: "
        f"precision={report['metrics']['macro_avg']['precision']:.4f}, "
        f"recall={report['metrics']['macro_avg']['recall']:.4f}, "
        f"f1={report['metrics']['macro_avg']['f1_score']:.4f}"
    )
    print(
        "Micro: "
        f"precision={report['metrics']['micro_avg']['precision']:.4f}, "
        f"recall={report['metrics']['micro_avg']['recall']:.4f}, "
        f"f1={report['metrics']['micro_avg']['f1_score']:.4f}"
    )


if __name__ == "__main__":
    main()
