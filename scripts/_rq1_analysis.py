"""Load the factorial matrix and compute contract-level paired statistics."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from paired_tests import contract_f1_values, mean_prediction_rates


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prompts"))
from eval_RP import DEFAULT_ANNOTATIONS, annotation_contract_id
from prompts import FACTORIAL_DETECTION_PROMPTS
from vulnerabilities import FACTORIAL_CATEGORIES


def analysis_parser(description, seed):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results_extension")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output", type=Path, help="Override the report path inside the results directory")
    parser.add_argument("--permutations", type=int, default=200_000)
    parser.add_argument("--bootstrap", type=int, default=20_000, help="Number of paired bootstrap resamples")
    parser.add_argument("--seed", type=int, default=seed)
    return parser


def load_matrix(results_dir, annotations_path):
    manifest = json.loads((results_dir / "matrix_manifest.json").read_text(encoding="utf-8"))
    prompt_ids = list(manifest["prompt_hashes"])
    if set(prompt_ids) != FACTORIAL_DETECTION_PROMPTS.keys():
        raise ValueError("The manifest must contain all eight factorial prompt configurations")
    contracts = {entry["id"] for entry in manifest["contracts"]}
    categories = sorted(FACTORIAL_CATEGORIES)
    gold = {}
    for annotation in json.loads(annotations_path.read_text(encoding="utf-8")):
        contract_id = annotation_contract_id(annotation)
        if contract_id in contracts:
            if contract_id in gold:
                raise ValueError(f"Duplicate annotation for {contract_id}")
            positives = {entry["category"] for entry in annotation.get("vulnerabilities", [])}
            gold[contract_id] = {category: int(category in positives) for category in categories}
    if missing := contracts - gold.keys():
        raise ValueError(f"Missing annotations for {', '.join(sorted(missing))}")

    cells_by_model = defaultdict(list)
    for cell in manifest["cells"]:
        cells_by_model[cell["model_id"]].append(cell)

    models = {}
    for model_id in manifest["models"]:
        cells = cells_by_model[model_id]
        if not any((results_dir / cell["filename"]).is_file() for cell in cells):
            continue
        runs = defaultdict(dict)
        for cell in cells:
            source = results_dir / cell["filename"]
            prompt_id, replica = cell["prompt"], cell["replica"]
            if replica in runs[prompt_id]:
                raise ValueError(f"Duplicate cell for {model_id}, {prompt_id}, replica {replica}")
            runs[prompt_id][replica] = load_valid_predictions(source, contracts)
        if runs.keys() != set(prompt_ids) or any(set(reps) != {1, 2, 3} for reps in runs.values()):
            raise ValueError(f"Expected three replicas of each factorial prompt for {model_id}")

        valid = contracts.intersection(*(run for reps in runs.values() for run in reps.values()))
        if not valid:
            raise ValueError(f"No contracts have valid predictions in every cell for {model_id}")
        keys = sorted(valid)
        scores = {}
        for prompt_id, reps in runs.items():
            rates = mean_prediction_rates(list(reps.values()), keys, categories)
            scores[prompt_id] = contract_f1_values(gold, rates, keys, categories)
        models[model_id] = {"contracts": keys, "scores": scores}

    if not models:
        raise ValueError("No factorial model results found")
    return models, contracts, prompt_ids, categories


def load_valid_predictions(path, contracts):
    predictions = {}
    seen = set()
    for row in json.loads(path.read_text(encoding="utf-8")):
        contract_id = row["contract_id"]
        if contract_id not in contracts or contract_id in seen:
            raise ValueError(f"{path}: unexpected or duplicate contract {contract_id}")
        seen.add(contract_id)
        if row.get("status") != "valid":
            continue
        prediction = row.get("prediction")
        if (not isinstance(prediction, dict) or prediction.keys() != FACTORIAL_CATEGORIES
                or any(type(value) is not int or value not in (0, 1) for value in prediction.values())):
            raise ValueError(f"{path}: malformed valid prediction for {contract_id}")
        predictions[contract_id] = prediction
    return predictions


def paired_statistics(differences, permutations, bootstrap, rng):
    """Use columns as comparisons and rows as paired contracts."""
    n_contracts, n_comparisons = differences.shape
    observed = differences.mean(axis=0)
    extreme = np.zeros(n_comparisons, dtype=int)
    for start in range(0, permutations, 5000):
        count = min(5000, permutations - start)
        signs = 2.0 * rng.integers(0, 2, (count, n_contracts), dtype=np.int8) - 1.0
        permuted = (signs @ differences) / n_contracts
        extreme += np.count_nonzero(np.abs(permuted) >= np.abs(observed) - 1e-12, axis=0)

    index_type = np.int16 if n_contracts <= np.iinfo(np.int16).max else np.int64
    samples = rng.integers(0, n_contracts, (bootstrap, n_contracts), dtype=index_type)
    return [
        {
            "delta_f1_a_minus_b": float(observed[index]),
            "ci_95_percent": np.quantile(differences[samples, index].mean(axis=1), (0.025, 0.975)).tolist(),
            "p_value": float((extreme[index] + 1) / (permutations + 1)),
            "permutations": permutations,
        }
        for index in range(n_comparisons)
    ]


def apply_holm(comparisons, alpha=0.05):
    ordered = sorted(comparisons, key=lambda row: row["p_value"])
    adjusted = 0.0
    for remaining, row in zip(range(len(ordered), 0, -1), ordered):
        adjusted = min(1.0, max(adjusted, remaining * row["p_value"]))
        row["p_value_holm"] = adjusted
        row["significant"] = adjusted < alpha


def validate_sampling(parser, args):
    if args.permutations < 1 or args.bootstrap < 1 or args.seed < 0:
        parser.error("permutations and bootstrap must be positive, and seed must be non-negative")


def write_report(destination, report):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
