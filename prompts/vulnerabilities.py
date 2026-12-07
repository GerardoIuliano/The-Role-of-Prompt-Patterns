import json


LEGACY_LABELS = {
    "access_control": "Access Control",
    "arithmetic": "Arithmetic",
    "front_running": "Front Running",
    "reentrancy": "Reentrancy",
    "time_manipulation": "Time Manipulation",
    "unchecked_low_level_calls": "Unchecked Low Level Calls",
    "denial_of_service": "Denial Of Service",
    "bad_randomness": "Bad Randomness",
    "short_addresses": "Short Addresses",
}
CATEGORY_BY_LEGACY_LABEL = {label: category for category, label in LEGACY_LABELS.items()}
FACTORIAL_CATEGORIES = LEGACY_LABELS.keys() - {"short_addresses"}


def detection_response_format(categories):
    keys = sorted(categories)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "vulnerability_detection",
            "schema": {
                "type": "object",
                "properties": {category: {"type": "integer", "enum": [0, 1]} for category in keys},
                "required": keys,
                "additionalProperties": False,
            },
        },
    }


DETECTION_RESPONSE_FORMAT = detection_response_format(FACTORIAL_CATEGORIES)


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value
    return result


def parse_prediction(content, categories=FACTORIAL_CATEGORIES):
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Empty model response")
    prediction = json.loads(content, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(prediction, dict):
        raise ValueError("Expected a JSON object")

    missing = categories - prediction.keys()
    extra = prediction.keys() - categories
    if missing or extra:
        raise ValueError(f"Incorrect category keys (missing: {sorted(missing)}, extra: {sorted(extra)})")
    for category, verdict in prediction.items():
        if type(verdict) is not int or verdict not in (0, 1):
            raise ValueError(f"{category}: expected the integer 0 or 1")
    return prediction


def assess_prediction(content, finish_reason, categories=FACTORIAL_CATEGORIES):
    if finish_reason == "length":
        return {"prediction": None, "status": "truncated"}
    try:
        prediction = parse_prediction(content, categories)
    except ValueError as error:
        return {"prediction": None, "status": "invalid", "error": str(error)}
    return {"prediction": prediction, "status": "valid"}
