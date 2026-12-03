import argparse
import json
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit, urlunsplit

from openai import OpenAI


DEFAULT_BASE_URL = "http://127.0.0.1:1234/v1"
DEFAULT_MODEL = "qwen/qwen3.5-9b"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("concurrency must be at least 1")
    return number


def open_client(base_url=DEFAULT_BASE_URL):
    return OpenAI(base_url=base_url, api_key="lm-studio")


def request_completion(client, system_message, prompt, *, model, temperature=None, preserve_raw=False,
                       response_format=None):
    messages = []
    if system_message is not None:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": prompt})
    parameters = {}
    if temperature is not None:
        parameters["temperature"] = temperature
    if response_format is not None:
        parameters["response_format"] = response_format
    response = client.chat.completions.create(model=model, messages=messages, **parameters)
    choice = response.choices[0]
    content = choice.message.content
    if not preserve_raw:
        if not content or not content.strip():
            raise ValueError("Il modello ha restituito una risposta vuota")
        content = content.strip()

    url = urlsplit(str(client.base_url))
    metadata = {
        "base_url": urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", "")),
        "requested_model": model,
        "response_model": getattr(response, "model", None),
        "parameters": parameters,
        "finish_reason": choice.finish_reason,
    }
    return content, metadata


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
