import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from eval_RP import DEFAULT_ANNOTATIONS, evaluate_results
from inference import save_results


METRIC_KEYS = ("precision", "recall", "specificity", "f1_score")
CSV_METRICS = {"precision": "precision", "recall": "recall", "f1": "f1_score"}
COMPLETED_STATUSES = {"valid", "invalid", "truncated"}


def mean_metrics(replicas):
    return {key: round(mean(row[key] for row in replicas), 4) for key in METRIC_KEYS}


def summarize_model(cells, model_id, model, contract_ids, results_dir, annotations):
    report = {
        "model_id": model_id,
        "model": model["model"],
        "architecture": model["architecture"],
        "contracts_per_replica": len(contract_ids),
        "prompts": {},
    }
    response_models = set()
    for cell in cells:
        prompt = report["prompts"].setdefault(cell["prompt"], {"replicas": [], "missing_replicas": []})
        result_path = results_dir / cell["filename"]
        if not result_path.is_file():
            prompt["missing_replicas"].append(cell["replica"])
            continue
        with result_path.open(encoding="utf-8") as file:
            rows = json.load(file)
        if not rows:
            prompt["missing_replicas"].append(cell["replica"])
            continue

        metrics = evaluate_results(rows, annotations)
        statuses = metrics["prediction_status_counts"]
        recorded_ids = {row["contract_id"] for row in rows}
        complete = (
            len(rows) == len(contract_ids) and recorded_ids == contract_ids
            and statuses.keys() <= COMPLETED_STATUSES
        )
        counts = metrics["per_class"][0]
        evaluated = sum(counts[key] for key in ("tp", "fp", "tn", "fn"))
        prompt["replicas"].append({
            "replica": cell["replica"],
            "source_file": cell["filename"],
            "complete": complete,
            "evaluated_contracts": evaluated,
            **metrics,
        })
        response_models.update(
            name for row in rows if (name := (row.get("inference") or {}).get("response_model"))
        )

    for prompt in report["prompts"].values():
        scored = [run for run in prompt["replicas"] if run["complete"] and run["evaluated_contracts"]]
        per_class = defaultdict(list)
        for run in scored:
            for entry in run["per_class"]:
                per_class[entry["class"]].append(entry)
        statuses = Counter()
        for run in prompt["replicas"]:
            statuses.update(run["prediction_status_counts"])
        prompt["replicas_in_average"] = [run["replica"] for run in scored]
        prompt["macro_avg"] = mean_metrics([run["macro_avg"] for run in scored]) if scored else None
        prompt["per_class_avg"] = {category: mean_metrics(entries) for category, entries in per_class.items()}
        prompt["prediction_status_counts"] = dict(statuses)

    report["response_models"] = sorted(response_models)
    return report


def write_prompt_comparison(path, prompt_ids, reports):
    file = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    temporary_path = Path(file.name)
    try:
        with file:
            writer = csv.writer(file)
            writer.writerow(["prompt", *(model_id for model_id in reports for _ in CSV_METRICS)])
            writer.writerow(["", *(list(CSV_METRICS) * len(reports))])
            for prompt_id in prompt_ids:
                row = [prompt_id]
                for report in reports.values():
                    metrics = report["prompts"].get(prompt_id, {}).get("macro_avg") or {}
                    row.extend(metrics.get(key, "") for key in CSV_METRICS.values())
                writer.writerow(row)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def summarize_matrix(results_dir):
    with (results_dir / "matrix_manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    with DEFAULT_ANNOTATIONS.open(encoding="utf-8") as file:
        annotations = json.load(file)

    cells_by_model = defaultdict(list)
    for cell in manifest["cells"]:
        cells_by_model[cell["model_id"]].append(cell)
    contract_ids = {contract["id"] for contract in manifest["contracts"]}
    output_dir = results_dir / "metrics_by_model"
    output_dir.mkdir(exist_ok=True)
    reports = {}
    for model_id, model in manifest["models"].items():
        report = summarize_model(cells_by_model[model_id], model_id, model, contract_ids, results_dir, annotations)
        reports[model_id] = report
        if not any(prompt["replicas"] for prompt in report["prompts"].values()):
            print(f"{model_id}: no predictions found")
            continue
        path = output_dir / f"{model_id}.json"
        save_results(path, report)
        print(path)

    comparison = output_dir / "metrics_by_prompt.csv"
    write_prompt_comparison(comparison, manifest["prompt_hashes"], reports)
    print(comparison)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize matrix results as one JSON per model and a comparison CSV.")
    parser.add_argument("--results-dir", type=Path, default=Path("results_extension"),
                        help="Directory containing matrix_manifest.json and the prediction files")
    args = parser.parse_args()
    try:
        summarize_matrix(args.results_dir.expanduser())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
