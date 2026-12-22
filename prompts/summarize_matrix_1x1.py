"""Recompose single-target predictions and score them as a multilabel matrix."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from inference import save_results
from prompts import SINGLE_TARGET_DETECTION_PROMPTS
from summarize_matrix import summarize_matrix
from vulnerabilities import DETECTION_RESPONSE_FORMAT, FACTORIAL_CATEGORIES


INCOMPLETE_STATUSES = ("missing", "failed", "truncated", "invalid")


def load_target_rows(path, prompt, replica, target, contract_ids):
    rows = {}
    if not path.is_file():
        return rows
    for row in json.loads(path.read_text(encoding="utf-8")):
        contract_id = row["contract_id"]
        if (row["prompt"], row["iteration"], row["target_category"]) != (prompt, replica, target):
            raise ValueError(f"{path}: unexpected prompt, replica or target for {contract_id}")
        if contract_id not in contract_ids or contract_id in rows:
            raise ValueError(f"{path}: unexpected or duplicate contract ID {contract_id}")
        status = row["status"]
        if status == "valid":
            prediction = row.get("prediction")
            if (not isinstance(prediction, dict) or prediction.keys() != {target}
                    or type(prediction[target]) is not int or prediction[target] not in (0, 1)):
                raise ValueError(f"{path}: invalid binary prediction marked valid for {contract_id}")
        elif status not in INCOMPLETE_STATUSES:
            raise ValueError(f"{path}: unknown prediction status {status!r}")
        rows[contract_id] = row
    return rows


def recompose_replica(rows_by_target, contract_ids, base_prompt, replica, model, dataset):
    rows = []
    for contract_id in contract_ids:
        available = {target: rows[contract_id] for target, rows in rows_by_target.items() if contract_id in rows}
        if not available:
            continue
        statuses = {
            target: available[target]["status"] if target in available else "missing"
            for target in rows_by_target
        }
        status = next((state for state in INCOMPLETE_STATUSES if state in statuses.values()), "valid")
        category, file_name = contract_id.rsplit("/", 1)
        rows.append({
            "iteration": replica,
            "model": model,
            "dataset": dataset,
            "prompt": base_prompt,
            "contract_id": contract_id,
            "file_name": file_name,
            "category": category,
            "prediction": {target: row["prediction"][target] for target, row in available.items()}
            if status == "valid" else None,
            "status": status,
            "target_statuses": statuses,
            "source_response_models": sorted({
                name for row in available.values() if (name := (row.get("inference") or {}).get("response_model"))
            }),
        })
    return rows


def recompose_matrix(source, destination, manifest):
    groups = defaultdict(dict)
    for cell in manifest["cells"]:
        model_id, prompt, replica = cell["model_id"], cell["prompt"], cell["replica"]
        base, target = SINGLE_TARGET_DETECTION_PROMPTS[prompt]
        if manifest.get("base_prompts", {}).get(model_id, base) != base:
            raise ValueError(f"{model_id}: {prompt} does not match the recorded base prompt")
        targets = groups[model_id, base, replica]
        if target in targets:
            raise ValueError(f"Duplicate target {target} for {model_id}, {base}, replica {replica}")
        targets[target] = cell
    if not groups:
        raise ValueError("The manifest has no single-target cells")
    for key, targets in groups.items():
        if targets.keys() != FACTORIAL_CATEGORIES:
            raise ValueError(f"{key}: the manifest must define all eight targets")

    contract_ids = [contract["id"] for contract in manifest["contracts"]]
    expected_ids = set(contract_ids)
    cells = []
    prompt_hashes = {}
    destination.mkdir(parents=True, exist_ok=True)
    for (model_id, base, replica), targets in groups.items():
        rows_by_target = {
            target: load_target_rows(source / cell["filename"], cell["prompt"], replica, target, expected_ids)
            for target, cell in sorted(targets.items())
        }
        rows = recompose_replica(rows_by_target, contract_ids, base, replica,
                                 manifest["models"][model_id]["model"], manifest["dataset"])
        filename = f"{replica}_{base}_{model_id}.json"
        save_results(destination / filename, rows)
        cells.append({
            "model_id": model_id, "prompt": base, "replica": replica, "filename": filename,
            "source_files": {target: cell["filename"] for target, cell in sorted(targets.items())},
        })
        hashes = [manifest["prompt_hashes"][cell["prompt"]] for _, cell in sorted(targets.items())]
        prompt_hashes[base] = sha256("\n".join(hashes).encode("utf-8")).hexdigest()

    save_results(destination / "matrix_manifest.json", {
        **manifest,
        "design": "recomposed_single_target",
        "response_format": DETECTION_RESPONSE_FORMAT,
        "cells": cells,
        "prompt_hashes": prompt_hashes,
    })


def baseline_exclusions(report_path, manifest):
    reports = json.loads(report_path.read_text(encoding="utf-8"))["models"]
    contract_ids = {contract["id"] for contract in manifest["contracts"]}
    exclusions = {}
    for model_id in manifest["models"]:
        report = reports[model_id]
        excluded = set(report["excluded_contract_ids"])
        if not excluded <= contract_ids or report["contracts"] != len(contract_ids - excluded):
            raise ValueError(f"{model_id}: RQ1a report does not match the single-target contract set")
        exclusions[model_id] = excluded
    return exclusions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results_extension_1x1"),
                        help="Directory with the single-target manifest and prediction files")
    parser.add_argument("--output-dir", type=Path, help="Derived matrix directory (default: multilabel inside results-dir)")
    parser.add_argument("--rq1a-report", type=Path,
                        help="Score each model on the same contract subset as in this RQ1a report")
    args = parser.parse_args()
    source = args.results_dir.expanduser()
    destination = args.output_dir.expanduser() if args.output_dir else source / "multilabel"
    try:
        if destination.resolve() == source.resolve():
            raise ValueError("Use a separate output directory for recomposed results")
        manifest = json.loads((source / "matrix_manifest.json").read_text(encoding="utf-8"))
        exclusions = baseline_exclusions(args.rq1a_report.expanduser(), manifest) if args.rq1a_report else None
        recompose_matrix(source, destination, manifest)
        summarize_matrix(destination, excluded_by_model=exclusions)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
