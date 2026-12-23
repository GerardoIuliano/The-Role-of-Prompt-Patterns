"""
Evaluation script for LLM-based vulnerability detection results.

This script compares normalized binary outputs from the LLM against ground-truth
labels provided in `vulnerabilities.json`. It computes TP, FP, TN, FN per
vulnerability type and calculates precision, recall, specificity, F1, and MCC.
"""

import argparse
import json
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path, PurePosixPath
from typing import Dict, Any

from prompts import MULTI_TARGET_DETECTION_PROMPTS
from vulnerabilities import FACTORIAL_CATEGORIES, LEGACY_LABELS as VUL_MAP

DEFAULT_ANNOTATIONS = Path(__file__).resolve().parents[1] / "smartbugs-curated" / "vulnerabilities.json"
METRIC_KEYS = ("precision", "recall", "specificity", "f1_score", "mcc")
AVERAGE_KEYS = ("macro_avg", "micro_avg", "weighted_avg")

# Initialize results storage for confusion matrix values
RES_MAP: Dict[str, Dict[str, int]] = {
    key: {"TP": 0, "FP": 0, "TN": 0, "FN": 0} for key in VUL_MAP
}


def normalize_string(input_string: str) -> str:
    """Lowercase string and remove spaces and dashes for robust matching."""
    return input_string.lower().replace(" ", "").replace("-", "")


def evaluate_file(findings: str | dict[str, int], vulnerabilities: Any) -> None:
    """
    Compare LLM output in one result file with ground truth vulnerabilities.

    Args:
        filepath: Path to result file produced by LLM.
        vulnerabilities: Ground truth vulnerability annotations for the contract.
    """
    if not vulnerabilities:
        return
    vul_category = vulnerabilities[0]["category"]

    if isinstance(findings, dict):
        positives = {key for key, value in findings.items() if value == 1}
        negatives = {key for key, value in findings.items() if value == 0}
    else:
        content = normalize_string(findings)
        positives = {key for key, name in VUL_MAP.items() if normalize_string(f"{name}:1") in content}
        negatives = {key for key, name in VUL_MAP.items() if normalize_string(f"{name}:0") in content}

    for vul_key in VUL_MAP:
        if vul_category == vul_key and vul_key in positives:
            RES_MAP[vul_key]["TP"] += 1
        elif vul_category == vul_key and vul_key in negatives:
            RES_MAP[vul_key]["FN"] += 1
        elif vul_category != vul_key and vul_key in positives:
            RES_MAP[vul_key]["FP"] += 1
        else:
            RES_MAP[vul_key]["TN"] += 1


def metrics_from_counts(tp, fp, tn, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    mcc_denominator = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "precision": precision,
        "recall": recall,
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1_score": 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0,
        "mcc": (tp * tn - fp * fn) / mcc_denominator if mcc_denominator else 0.0,
    }


def compute_metrics(categories=VUL_MAP):
    """Compute per-class, macro, micro and support-weighted metrics."""
    raw_results = []
    for vul_key, values in RES_MAP.items():
        if vul_key not in categories:
            continue
        tp, fp, tn, fn = values["TP"], values["FP"], values["TN"], values["FN"]
        raw_results.append({
            "class": vul_key,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            **metrics_from_counts(tp, fp, tn, fn),
        })

    results = [{**row, **{key: round(row[key], 2) for key in METRIC_KEYS}} for row in raw_results]
    totals = {key: sum(row[key] for row in raw_results) for key in ("tp", "fp", "tn", "fn")}
    support = totals["tp"] + totals["fn"]
    weighted_sums = {
        key: sum((row["tp"] + row["fn"]) * row[key] for row in raw_results) for key in METRIC_KEYS
    }

    return {
        "per_class": results,
        "macro_avg": {key: round(sum(row[key] for row in results) / len(results), 2) for key in METRIC_KEYS},
        "micro_avg": {key: round(value, 2) for key, value in metrics_from_counts(**totals).items()},
        "weighted_avg": {key: round(value / support, 2) if support else 0.0 for key, value in weighted_sums.items()},
    }


def annotation_contract_id(annotation):
    stored_path = annotation.get("path")
    if stored_path:
        parts = PurePosixPath(stored_path.replace("\\", "/")).parts
        for index, part in enumerate(parts[:-1]):
            if part == "dataset":
                return "/".join(parts[index + 1:])
            if part in VUL_MAP:
                return "/".join(parts[index:])
        return None

    categories = {entry["category"] for entry in annotation["vulnerabilities"]}
    if len(categories) == 1:
        category = categories.pop()
        return f"{category}/{annotation['name']}"
    return None


def match_annotations(results, annotations):
    by_id = defaultdict(list)
    by_name = defaultdict(list)
    for annotation in annotations:
        contract_id = annotation_contract_id(annotation)
        by_name[annotation["name"]].append((contract_id, annotation))
        if contract_id is not None:
            by_id[contract_id].append((contract_id, annotation))

    missing = []
    ambiguous = []
    matches = defaultdict(list)
    for result in results:
        file_name = result["file_name"]
        contract_id = result.get("contract_id")
        if not contract_id and result.get("category"):
            contract_id = f"{result['category']}/{file_name}"
        candidates = by_id.get(contract_id, ()) if contract_id else by_name.get(file_name, ())
        if not candidates:
            missing.append({"contract_id": contract_id, "file_name": file_name})
        elif len(candidates) > 1:
            ambiguous.append({
                "contract_id": contract_id,
                "file_name": file_name,
                "candidate_ids": [candidate_id for candidate_id, _ in candidates],
            })
        else:
            candidate_id, annotation = candidates[0]
            matches[candidate_id or file_name].append((result, annotation))

    matched_pairs = []
    duplicate_predictions = []
    for contract_id, pairs in matches.items():
        if len(pairs) == 1:
            matched_pairs.append(pairs[0])
        else:
            duplicate_predictions.append({"contract_id": contract_id, "count": len(pairs)})
    return matched_pairs, {
        "matched": len(matched_pairs),
        "missing": missing,
        "ambiguous": ambiguous,
        "duplicate_predictions": duplicate_predictions,
    }


def evaluate_results(results, annotations):
    """Evaluate the predictions in one matrix cell or historical result file."""
    for counts in RES_MAP.values():
        for key in counts:
            counts[key] = 0

    pairs, matching = match_annotations(results, annotations)
    statuses = Counter(
        entry.get("status", "unvalidated")
        for entry in results
        if entry.get("prompt") in MULTI_TARGET_DETECTION_PROMPTS
    )
    for entry_r, entry_v in pairs:
        if entry_r.get("prompt") in MULTI_TARGET_DETECTION_PROMPTS:
            if entry_r.get("status") != "valid":
                continue
            findings = entry_r["prediction"]
        else:
            findings = entry_r["findings"]

        evaluate_file(findings, entry_v["vulnerabilities"])

    historical_factorial = any(
        entry.get("prompt") in MULTI_TARGET_DETECTION_PROMPTS
        and (entry.get("prediction") or {}).keys() == VUL_MAP.keys()
        for entry in results
    )
    categories = FACTORIAL_CATEGORIES if statuses and not historical_factorial else VUL_MAP
    metrics = compute_metrics(categories)
    metrics["annotation_matching"] = matching
    if statuses:
        metrics["prediction_status_counts"] = dict(statuses)
    return metrics


def main(file: str, vuln_file: str | Path = DEFAULT_ANNOTATIONS,
         output_dir: str = "../results") -> None:
    """Main evaluation routine."""
    filename = Path(output_dir).expanduser() / f"{file}.json"
    with open(vuln_file, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    with filename.open(encoding="utf-8") as f:
        results = json.load(f)

    metrics = evaluate_results(results, annotations)
    metrics_file = filename.with_name(f"{filename.stem}_metrics_rp.json")
    with metrics_file.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract metrics.")
    parser.add_argument('--filename', type=str, help='Filename to process', required=True)
    parser.add_argument("--output-dir", default="../results",
                        help="Folder for the results and metrics JSON files (default: ../results)")
    args = parser.parse_args()
    main(args.filename, output_dir=args.output_dir)


#python3 eval_RP.py --filename original/unlabelled_gpt-4/5_ORIGINAL_output
