import argparse
import json
import math
from pathlib import Path

from inference import (
    DEFAULT_BASE_URL, DEFAULT_MODEL, completed_requests, is_legacy_error, open_client, positive_int,
    request_completion, save_results,
)
from prompts import (
    LEGACY_DETECTION_PROMPTS, MULTI_TARGET_DETECTION_PROMPTS, SINGLE_TARGET_DETECTION_PROMPTS, detection_prompt,
)
from vulnerabilities import (
    DETECTION_RESPONSE_FORMAT, FACTORIAL_CATEGORIES, LEGACY_LABELS, assess_prediction, detection_response_format,
)


DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "smartbugs-curated" / "dataset_cleaned"


def pending_contracts(dataset, completed, categories=LEGACY_LABELS):
    dataset = Path(dataset)
    for category in sorted(categories):
        for path in (dataset / category).iterdir():
            contract_id = path.relative_to(dataset).as_posix()
            if path.suffix == ".sol" and contract_id not in completed:
                yield category, path, contract_id


def parse_temperature(value):
    temperature = float(value)
    if not math.isfinite(temperature) or temperature < 0:
        raise argparse.ArgumentTypeError("temperature must be finite and non-negative")
    return temperature


def is_completed(item, structured):
    if structured:
        return item.get("status") in {"valid", "invalid", "truncated"}
    return not is_legacy_error(item["result"])


def results_path(output_dir, iteration, prompt, output):
    return Path(output_dir).expanduser() / f"{iteration}_{prompt}_{output}.json"


def main(iteration, prompt, dataset, output, model, temperature=None, concurrency=1,
         output_dir="../results", base_url=DEFAULT_BASE_URL, *, contract_sources=None):
    system_message, template = detection_prompt(prompt)
    _, target_category = SINGLE_TARGET_DETECTION_PROMPTS.get(prompt, (None, None))
    structured = prompt in MULTI_TARGET_DETECTION_PROMPTS or target_category is not None
    prediction_categories = FACTORIAL_CATEGORIES
    response_format = DETECTION_RESPONSE_FORMAT if structured else None
    if target_category is not None:
        prediction_categories = {target_category}
        response_format = detection_response_format(prediction_categories)
    output_file = results_path(output_dir, iteration, prompt, output)

    if output_file.exists():
        try:
            with output_file.open(encoding="utf-8") as file:
                results = json.load(file)
        except json.JSONDecodeError:
            if contract_sources is not None:
                raise
            print("Warning: Failed to decode existing JSON file. Starting fresh.")
            results = []
    else:
        results = []
        output_file.parent.mkdir(parents=True, exist_ok=True)
        save_results(output_file, results)

    if structured and any(
        item.get("category") not in FACTORIAL_CATEGORIES
        or (item.get("status") == "valid" and (item.get("prediction") or {}).keys() != prediction_categories)
        for item in results
    ):
        raise ValueError(f"Existing results use different categories in {output_file}; use a new output file")
    if structured and any(
        is_completed(item, structured)
        and (item.get("inference") or {}).get("parameters", {}).get("response_format") != response_format
        for item in results
    ):
        raise ValueError(f"Existing results use a different response format in {output_file}; use a new output file")

    positions = {
        item.get("contract_id") or f"{item['category']}/{item['file_name']}": index
        for index, item in enumerate(results)
    }
    if contract_sources is not None and (
        len(positions) != len(results) or not positions.keys() <= contract_sources.keys()
    ):
        raise ValueError(f"Unexpected or duplicate contract IDs in {output_file}")

    completed = {
        key for key, index in positions.items()
        if is_completed(results[index], structured)
    }
    with open_client(base_url) as client:
        def detect(contract):
            _, path, contract_id = contract
            if contract_sources is None:
                source = path.read_text(encoding="utf-8")
            else:
                source = contract_sources[contract_id]
            formatted_prompt = template.replace("{input}", source)
            return request_completion(
                client, system_message, formatted_prompt,
                model=model, temperature=temperature, preserve_raw=structured, response_format=response_format,
            )

        if contract_sources is None:
            categories = FACTORIAL_CATEGORIES if structured else LEGACY_LABELS
            pending = pending_contracts(dataset, completed, categories)
        else:
            dataset_path = Path(dataset)
            pending = (
                (contract_id.split("/", 1)[0], dataset_path / contract_id, contract_id)
                for contract_id in contract_sources
                if contract_id not in completed
            )
        for (category, path, contract_id), future in completed_requests(pending, detect, concurrency):
            item = {
                "iteration": iteration,
                "model": model,
                "dataset": dataset,
                "prompt": prompt,
                "contract_id": contract_id,
                "file_name": path.name,
                "category": category,
                "findings": [],
            }
            if target_category is not None:
                item["target_category"] = target_category
            try:
                result, inference_metadata = future.result()
            except Exception as error:
                if not structured:
                    print(f"Error while processing {category}/{path.name}: {error}")
                    continue
                item.update(
                    result=None, inference=None, prediction=None, status="failed", error=str(error)
                )
            else:
                item.update(result=result, inference=inference_metadata)
                if structured:
                    item.update(assess_prediction(result, inference_metadata["finish_reason"], prediction_categories))

            if contract_id in positions:
                results[positions[contract_id]] = item
            else:
                results.append(item)
            save_results(output_file, results)
            if structured:
                print(f"{category}/{path.name}: {item['status']}")
            else:
                print(f"Processed {category}/{path.name}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Threats in the dataset.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Input dataset (default: dataset_cleaned in this checkout)")
    parser.add_argument('--output', type=str, help='Output file name for the experiment', default="output")
    parser.add_argument("--output-dir", default="../results",
                        help="Folder for the results JSON (default: ../results)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model ID exposed by the inference server")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL,
                        help=f"OpenAI-compatible API URL (default: {DEFAULT_BASE_URL})")
    parser.add_argument('--iteration', type=int, help='Number of the iteration of the experiment, e.g., 1, 2, ..., 5')
    parser.add_argument("--prompt", required=True,
                        choices=(*MULTI_TARGET_DETECTION_PROMPTS, *LEGACY_DETECTION_PROMPTS),
                        help="Prompt condition. TASK_* selects a structured detection prompt.")
    parser.add_argument("--temperature", type=parse_temperature,
                        help="Sampling temperature (by default, use the server's settings)")

    parser.add_argument("--concurrency", type=positive_int, default=1,
                        help="Maximum number of simultaneous model requests (default: 1)")

    args = parser.parse_args()
    main(args.iteration, args.prompt, args.dataset, args.output, args.model,
         args.temperature, args.concurrency, output_dir=args.output_dir, base_url=args.base_url)
