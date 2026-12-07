import argparse
import fcntl
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

import main_vd
from inference import DEFAULT_BASE_URL, save_results
from prompts import FACTORIAL_DETECTION_PROMPTS, ONE_SHOT_DETECTION_PROMPTS, detection_prompt
from vulnerabilities import DETECTION_RESPONSE_FORMAT, FACTORIAL_CATEGORIES, detection_response_format


def nonempty_string(value, field):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a non-empty string without surrounding whitespace")
    return value


def unique_strings(values, field):
    if not isinstance(values, list) or not values:
        raise ValueError(f"{field} must be a non-empty list")
    values = [nonempty_string(value, field) for value in values]
    if len(set(values)) != len(values):
        raise ValueError(f"{field} contains duplicate values")
    return values


def positive_integer(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def load_models(config_models):
    if not isinstance(config_models, list) or not config_models:
        raise ValueError("models must be a non-empty list")
    models = {}
    for spec in config_models:
        if not isinstance(spec, dict):
            raise ValueError("each entry in models must be an object")
        model_id = nonempty_string(spec.get("id"), "models[].id")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", model_id) or model_id in models:
            raise ValueError(f"Model ID must be unique and use lowercase letters, digits, - or _: {model_id}")

        base_url = nonempty_string(spec.get("base_url", DEFAULT_BASE_URL), f"{model_id}.base_url")
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
            raise ValueError(f"{model_id}.base_url must be an HTTP(S) URL without embedded credentials")

        temperature = spec.get("temperature")
        if temperature is not None:
            if type(temperature) not in (int, float):
                raise ValueError(f"{model_id}.temperature must be a number or null")
            temperature = main_vd.parse_temperature(temperature)
        models[model_id] = {
            "model": nonempty_string(spec.get("model"), f"{model_id}.model"),
            "architecture": nonempty_string(spec.get("architecture"), f"{model_id}.architecture"),
            "base_url": base_url,
            "temperature": temperature,
        }
    return models


def text_hash(source):
    return sha256(source.encode("utf-8")).hexdigest()


def build_matrix(config_path, *, one_shot=False):
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError("Matrix configuration must be a JSON object")

    dataset = (config_path.parent / Path(nonempty_string(config.get("dataset"), "dataset")).expanduser()).resolve()
    output_dir = (
        config_path.parent / Path(nonempty_string(config.get("output_dir"), "output_dir")).expanduser()
    ).resolve()
    models = load_models(config.get("models"))
    if one_shot:
        output_dir = output_dir.with_name(f"{output_dir.name}_1x1")
        conditions = list(ONE_SHOT_DETECTION_PROMPTS)
        response_format = {
            prompt: detection_response_format({category})
            for prompt, category in ONE_SHOT_DETECTION_PROMPTS.items()
        }
    else:
        conditions = unique_strings(config.get("prompts", list(FACTORIAL_DETECTION_PROMPTS)), "prompts")
        unknown_prompts = set(conditions) - FACTORIAL_DETECTION_PROMPTS.keys()
        if unknown_prompts:
            raise ValueError(f"Unknown factorial prompt conditions: {sorted(unknown_prompts)}")
        response_format = DETECTION_RESPONSE_FORMAT
    replicas = positive_integer(config.get("replicas", 1), "replicas")
    concurrency = positive_integer(config.get("concurrency", 1), "concurrency")

    catalog = {
        contract_id: path
        for _, path, contract_id in main_vd.pending_contracts(dataset, set(), FACTORIAL_CATEGORIES)
    }
    contract_ids = unique_strings(config.get("contract_ids", sorted(catalog)), "contract_ids")
    unknown_contracts = set(contract_ids) - catalog.keys()
    if unknown_contracts:
        raise ValueError(f"Contract IDs missing from dataset: {sorted(unknown_contracts)}")
    sources = {contract_id: catalog[contract_id].read_text(encoding="utf-8") for contract_id in contract_ids}

    cells = [
        {
            "model_id": model_id,
            "prompt": prompt,
            "replica": replica,
            "filename": main_vd.results_path(output_dir, replica, prompt, model_id).name,
        }
        for model_id in models
        for prompt in conditions
        for replica in range(1, replicas + 1)
    ]
    manifest = {
        "version": 1,
        "dataset": str(dataset),
        "models": models,
        "concurrency": concurrency,
        "response_format": response_format,
        "prompt_hashes": {
            prompt: text_hash(json.dumps(detection_prompt(prompt), ensure_ascii=False))
            for prompt in conditions
        },
        "contracts": [{"id": contract_id, "sha256": text_hash(sources[contract_id])}
                      for contract_id in contract_ids],
        "cells": cells,
    }
    return output_dir, manifest, sources


def prepare_manifest(output_dir, manifest):
    path = output_dir / "matrix_manifest.json"
    new_cells = manifest["cells"]
    if path.exists():
        with path.open(encoding="utf-8") as file:
            previous = json.load(file)
        if previous == manifest:
            return

        # A model addition can reuse the output directory if the saved experiment still matches.
        previous_models = previous["models"]
        existing_plan = {
            **manifest,
            "models": {model_id: model for model_id, model in manifest["models"].items()
                       if model_id in previous_models},
            "cells": [cell for cell in manifest["cells"] if cell["model_id"] in previous_models],
        }
        if previous != existing_plan:
            raise ValueError(f"Matrix settings, response format, prompts or dataset changed since {path}; use a new output_dir")
        new_cells = [cell for cell in manifest["cells"] if cell["model_id"] not in previous_models]

    for cell in new_cells:
        checkpoint = output_dir / cell["filename"]
        if checkpoint.exists():
            raise ValueError(f"Existing checkpoint is not covered by the saved matrix: {checkpoint}; use a new output_dir")
    save_results(path, manifest)


def run_matrix(config_path, dry_run=False, *, model_id=None, one_shot=False):
    output_dir, manifest, sources = build_matrix(config_path, one_shot=one_shot)
    cells = manifest["cells"]
    if model_id is not None:
        if model_id not in manifest["models"]:
            available_ids = ", ".join(manifest["models"])
            raise ValueError(f"Unknown model ID {model_id!r}. Available IDs: {available_ids}")
        cells = [cell for cell in cells if cell["model_id"] == model_id]

    print(f"{len(cells)} cells × {len(sources)} contracts ({len(cells) * len(sources)} planned requests)")
    print(f"Output directory: {output_dir}")
    if dry_run:
        for cell in cells:
            print(cell["filename"])
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    with (output_dir / ".matrix.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another matrix run is writing to {output_dir}") from error
        prepare_manifest(output_dir, manifest)

        for index, cell in enumerate(cells, start=1):
            cell_model_id = cell["model_id"]
            model = manifest["models"][cell_model_id]
            print(f"[{index}/{len(cells)}] {cell['filename']}", flush=True)
            results = main_vd.main(
                iteration=cell["replica"], prompt=cell["prompt"], dataset=manifest["dataset"],
                output=cell_model_id, model=model["model"], base_url=model["base_url"],
                temperature=model["temperature"], concurrency=manifest["concurrency"],
                output_dir=output_dir, contract_sources=sources,
            )
            statuses = Counter(row["status"] for row in results)
            failures += statuses["failed"]
            print(f"{cell['filename']}: {dict(statuses)}", flush=True)
    if failures:
        print(f"{failures} requests failed. Rerun the same configuration to retry them.")
    return int(failures > 0)


def cli(*, one_shot=False):
    description = (
        "Run one single-vulnerability prompt per vulnerability on every contract."
        if one_shot else "Run the crossed model × prompt detection experiment."
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True, help="Path to the JSON matrix configuration")
    parser.add_argument("--model", metavar="ID", help="Run only the model with this ID in the matrix")
    parser.add_argument("--dry-run", action="store_true", help="List planned cells without running inference")
    args = parser.parse_args()
    try:
        return run_matrix(args.config.expanduser().resolve(), dry_run=args.dry_run, model_id=args.model,
                          one_shot=one_shot)
    except (OSError, ValueError, argparse.ArgumentTypeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(cli())
