import argparse
import json
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import NamedTemporaryFile

from openai import OpenAI


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("concurrency must be at least 1")
    return number


def open_client():
    return OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="lm-studio")


def request_completion(client, system_message, prompt):
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": prompt},
    ]
    response = client.chat.completions.create(model="qwen/qwen3.5-9b", messages=messages)
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("Il modello ha restituito una risposta vuota")
    return content.strip()


def completed_requests(items, request, concurrency):
    """Keep at most concurrency requests in flight and yield finished futures."""
    items = iter(items)
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        pending = {}
        exhausted = False
        while pending or not exhausted:
            while len(pending) < concurrency and not exhausted:
                try:
                    item = next(items)
                except StopIteration:
                    exhausted = True
                    break
                pending[executor.submit(request, item)] = item
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield pending.pop(future), future


def is_legacy_error(value):
    return isinstance(value, str) and value.startswith("Errore durante l'esecuzione del prompt:")


def save_results(filename, results):
    path = Path(filename)
    file = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    temporary_path = Path(file.name)
    try:
        with file:
            json.dump(results, file, indent=2)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
