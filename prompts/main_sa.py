import argparse
import json
from pathlib import Path

from inference import (
    DEFAULT_BASE_URL, DEFAULT_MODEL, completed_requests, is_legacy_error, open_client, positive_int,
    request_completion, save_results,
)
from prompts import MULTI_TARGET_DETECTION_PROMPTS, ORIGINAL_PROMPT_SA_RP


def main(filename, model, concurrency=1, output_dir="../results", base_url=DEFAULT_BASE_URL):
    output_file = Path(output_dir).expanduser() / f"{filename}.json"

    try:
        with open(output_file, encoding="utf-8") as file:
            results = json.load(file)
    except json.JSONDecodeError:
        print("Warning: Failed to decode existing JSON file.")
        return

    pending = (
        item for item in results
        if item.get("prompt") not in MULTI_TARGET_DETECTION_PROMPTS
        and not is_legacy_error(item["result"])
        and (item["findings"] == [] or is_legacy_error(item["findings"]))
    )
    with open_client(base_url) as client:
        def format_result(item):
            formatted_prompt = ORIGINAL_PROMPT_SA_RP.format(input=item["result"])
            return request_completion(
                client, "You are a semantic analyzer of text.", formatted_prompt, model=model
            )

        for item, future in completed_requests(pending, format_result, concurrency):
            try:
                findings, inference_metadata = future.result()
            except Exception as error:
                print(f"Error while processing {item['file_name']}: {error}")
                continue

            item["findings"] = findings
            item["formatting_inference"] = inference_metadata
            save_results(output_file, results)
            print(f"Processed {item['file_name']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Threats in the dataset.")
    parser.add_argument('--filename', type=str, help='Filename to process', required=True)
    parser.add_argument("--output-dir", default="../results",
                        help="Folder containing the results JSON to update (default: ../results)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model ID exposed by the inference server")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL,
                        help=f"OpenAI-compatible API URL (default: {DEFAULT_BASE_URL})")

    parser.add_argument("--concurrency", type=positive_int, default=1,
                        help="Maximum number of simultaneous model requests (default: 1)")

    args = parser.parse_args()
    main(args.filename, args.model, args.concurrency, output_dir=args.output_dir, base_url=args.base_url)
