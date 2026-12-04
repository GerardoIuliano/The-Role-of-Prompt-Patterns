"""
Evaluation script for LLM-based vulnerability detection results.

This script compares normalized binary outputs from the LLM against ground-truth
labels provided in `vulnerabilities.json`. It computes TP, FP, TN, FN per
vulnerability type and calculates Precision, Recall, Specificity, and F1 score.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Dict, Any

from prompts import FACTORIAL_DETECTION_PROMPTS
from vulnerabilities import FACTORIAL_CATEGORIES, LEGACY_LABELS as VUL_MAP

DEFAULT_ANNOTATIONS = Path(__file__).resolve().parents[1] / "smartbugs-curated" / "vulnerabilities.json"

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


def compute_metrics(categories=VUL_MAP) -> Dict[str, Dict[str, float]]:
    """Compute Precision, Recall, Specificity, and F1 score for each vulnerability."""
    metrics = {
        key: {"Precision": 0.0, "Recall": 0.0, "Specificity": 0.0, "F1": 0.0}
        for key in categories
    }
    results = []
    for vul_key, values in RES_MAP.items():
        if vul_key not in categories:
            continue
        tp, fp, tn, fn = values["TP"], values["FP"], values["TN"], values["FN"]

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )
        results.append({
            'class': vul_key,
            'tp': int(tp),
            'fp': int(fp),
            'tn': int(tn),
            'fn': int(fn),
            'precision': round(float(precision), 2),
            'recall': round(float(recall), 2),
            'specificity': round(float(specificity), 2),
            'f1_score': round(float(f1), 2)
        })

        metrics[vul_key] = {
            "Precision": precision,
            "Recall": recall,
            "Specificity": specificity,
            "F1": f1,
        }
        # Macro average
    macro_precision = sum(c['precision'] for c in results) / len(results)
    macro_recall = sum(c['recall'] for c in results) / len(results)
    macro_f1 = sum(c['f1_score'] for c in results) / len(results)
    macro_specificity = sum(c['specificity'] for c in results) / len(results)

    return {
        'per_class': results,
        'macro_avg': {
            'precision': round(float(macro_precision), 2),
            'recall': round(float(macro_recall), 2),
            'specificity': round(float(macro_specificity), 2),
            'f1_score': round(float(macro_f1), 2)
        }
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
        if entry.get("prompt") in FACTORIAL_DETECTION_PROMPTS
    )
    for entry_r, entry_v in pairs:
        if entry_r.get("prompt") in FACTORIAL_DETECTION_PROMPTS:
            if entry_r.get("status") != "valid":
                continue
            findings = entry_r["prediction"]
        else:
            findings = entry_r["findings"]

        evaluate_file(findings, entry_v["vulnerabilities"])

    historical_factorial = any(
        entry.get("prompt") in FACTORIAL_DETECTION_PROMPTS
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
