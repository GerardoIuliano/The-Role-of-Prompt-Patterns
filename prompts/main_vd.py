import argparse
import json
from pathlib import Path

from inference import (
    completed_requests, is_legacy_error, open_client, positive_int, request_completion, save_results,
)
from prompts import (
    ORIGINAL_PROMPT_VD, ORIGINAL_PROMPT_VD_RP, PROMPT_VD_FEW_SHOTS, PROMPT_VD_FEW_SHOTS_1,
    PROMPT_VD_FEW_SHOTS_2, PROMPT_VD_FEW_SHOTS_3, PROMPT_VD_VARIANT_1, PROMPT_VD_VARIANT_2,
    PROMPT_VD_VARIANT_3,
)


def pending_contracts(dataset, completed):
    for category in (
        "access_control", "arithmetic", "bad_randomness", "denial_of_service",
        "front_running", "reentrancy", "short_addresses", "time_manipulation",
        "unchecked_low_level_calls",
    ):
        for path in (Path(dataset) / category).iterdir():
            if path.suffix == ".sol" and (category, path.name) not in completed:
                yield category, path


def main(iteration, prompt, dataset, output, model, temperature, concurrency=1, output_dir="../results"):
    PROMPTS = {
        "RP": ORIGINAL_PROMPT_VD_RP,
        "ORIGINAL": ORIGINAL_PROMPT_VD,
        "VARIANT_1": PROMPT_VD_VARIANT_1,
        "VARIANT_2": PROMPT_VD_VARIANT_2,
        "VARIANT_3": PROMPT_VD_VARIANT_3,
        "FEWSHOTS_1": PROMPT_VD_FEW_SHOTS_1,
        "FEWSHOTS_2": PROMPT_VD_FEW_SHOTS_2,
        "FEWSHOTS_3": PROMPT_VD_FEW_SHOTS_3,
        "FEWSHOTS": PROMPT_VD_FEW_SHOTS
    }
    output_file = Path(output_dir).expanduser() / f"{iteration}_{prompt}_{output}.json"

    if output_file.exists():
        try:
            with output_file.open(encoding="utf-8") as file:
                results = json.load(file)
        except json.JSONDecodeError:
            print("Warning: Failed to decode existing JSON file. Starting fresh.")
            results = []
    else:
        results = []
        output_file.parent.mkdir(parents=True, exist_ok=True)
        save_results(output_file, results)

    positions = {
        (item["category"], item["file_name"]): index
        for index, item in enumerate(results)
    }
    completed = {
        key for key, index in positions.items()
        if not is_legacy_error(results[index]["result"])
    }
    template = PROMPTS[prompt]

    with open_client() as client:
        def detect(contract):
            _, path = contract
            formatted_prompt = template.replace("{input}", path.read_text(encoding="utf-8"))
            return request_completion(
                client, "You are a vulnerability detector for a smart contract.", formatted_prompt
            )

        pending = pending_contracts(dataset, completed)
        for (category, path), future in completed_requests(pending, detect, concurrency):
            try:
                result = future.result()
            except Exception as error:
                print(f"Error while processing {category}/{path.name}: {error}")
                continue

            item = {
                "iteration": iteration,
                "model": model,
                "dataset": dataset,
                "prompt": prompt,
                "file_name": path.name,
                "category": category,
                "result": result,
                "findings": [],
            }
            key = (category, path.name)
            if key in positions:
                results[positions[key]] = item
            else:
                results.append(item)
            save_results(output_file, results)
            print(f"Processed {category}/{path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Threats in the dataset.")
    parser.add_argument('--dataset', type=str, help='Input dataset', default="/Users/gerardo/Desktop/The-Role-of-Prompt-Patterns/smartbugs-curated/dataset_cleaned/")
    parser.add_argument('--output', type=str, help='Output file name for the experiment', default="output")
    parser.add_argument("--output-dir", default="../results",
                        help="Folder for the results JSON (default: ../results)")
    parser.add_argument('--model', type=str, help='Model to use for the classification.', default='qwen/qwen3.5-9b')
    parser.add_argument('--iteration', type=int, help='Number of the iteration of the experiment, e.g., 1, 2, ..., 5')
    parser.add_argument('--prompt', type=str, help='Prompt to use for the experiment, e.g., VARIANT_1, VARIANT_2, VARIANT_3')
    parser.add_argument('--temperature', type=str, help='temperature', default="0.7")

    parser.add_argument("--concurrency", type=positive_int, default=1,
                        help="Maximum number of simultaneous model requests (default: 1)")

    args = parser.parse_args()
    main(args.iteration, args.prompt, args.dataset, args.output, args.model,
         args.temperature, args.concurrency, output_dir=args.output_dir)
