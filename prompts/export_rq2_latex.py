"""Export paired RQ2 confusion counts from the multi-target and recomposed JSON files."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from eval_RP import DEFAULT_ANNOTATIONS, evaluate_results
from export_metrics_latex import LATEX_ESCAPES, prompt_label
from export_rq1a_latex import MODEL_LABELS
from summarize_matrix_1x1 import baseline_exclusions
from vulnerabilities import FACTORIAL_CATEGORIES, LEGACY_LABELS


CLASSES = {
    "access_control": "AC", "arithmetic": "AR", "bad_randomness": "BR",
    "denial_of_service": "DoS", "front_running": "FR", "reentrancy": "RE",
    "time_manipulation": "TM", "unchecked_low_level_calls": "ULC",
}
COUNTS = ("tp", "fp", "tn", "fn")
ROW_END = r" \\"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_replicas(directory, manifest, model_id, prompt, contract_ids):
    replicas = {}
    for cell in manifest["cells"]:
        if (cell["model_id"], cell["prompt"]) != (model_id, prompt):
            continue
        replica = cell["replica"]
        path = directory / cell["filename"]
        if replica in replicas:
            raise ValueError(f"{path}: duplicate replica {replica} for {model_id}, {prompt}")
        valid = {}
        seen = set()
        for row in load_json(path):
            contract_id = row["contract_id"]
            if contract_id not in contract_ids or contract_id in seen:
                raise ValueError(f"{path}: unexpected or duplicate contract ID {contract_id}")
            seen.add(contract_id)
            if (row["prompt"], row["iteration"]) != (prompt, replica):
                raise ValueError(f"{path}: unexpected prompt or replica for {contract_id}")
            if row["status"] == "valid":
                prediction = row.get("prediction")
                if (not isinstance(prediction, dict) or prediction.keys() != FACTORIAL_CATEGORIES
                        or any(type(value) is not int or value not in (0, 1) for value in prediction.values())):
                    raise ValueError(f"{path}: malformed multilabel prediction marked valid for {contract_id}")
                valid[contract_id] = row
        replicas[replica] = valid
    return replicas


def pooled_counts(replicas, contracts, annotations):
    pooled = {category: Counter() for category in CLASSES}
    for replica, valid in sorted(replicas.items()):
        scored = evaluate_results([valid[contract_id] for contract_id in contracts], annotations)
        if scored["annotation_matching"]["matched"] != len(contracts):
            raise ValueError(f"Replica {replica}: some paired contracts lack a unique reference annotation")
        for row in scored["per_class"]:
            if sum(row[key] for key in COUNTS) != len(contracts):
                raise ValueError(f"Replica {replica}: incomplete confusion counts for {row['class']}")
            pooled[row["class"]].update({key: row[key] for key in COUNTS})
    return pooled


def compare_predictions(multi_dir, single_dir, report_path):
    multi_manifest = load_json(multi_dir / "matrix_manifest.json")
    single_manifest = load_json(single_dir / "matrix_manifest.json")
    if single_manifest.get("design") != "recomposed_single_target":
        raise ValueError("Run summarize_matrix_1x1.py first and use its multilabel directory")
    multi_hashes = {item["id"]: item["sha256"] for item in multi_manifest["contracts"]}
    single_hashes = {item["id"]: item["sha256"] for item in single_manifest["contracts"]}
    if multi_hashes != single_hashes:
        raise ValueError("The two manifests must describe the same contract IDs and source hashes")

    scores_by_model = load_json(report_path)["models"]
    exclusions = baseline_exclusions(report_path, single_manifest)
    annotations = load_json(DEFAULT_ANNOTATIONS)
    comparisons = []
    for model_id, prompt in single_manifest["base_prompts"].items():
        scores = scores_by_model[model_id]["mean_f1_by_prompt"]
        if prompt != max(scores, key=scores.__getitem__):
            raise ValueError(f"{model_id}: {prompt} is not the highest-F1 prompt in the RQ1a report")
        multi = load_replicas(multi_dir, multi_manifest, model_id, prompt, multi_hashes)
        single = load_replicas(single_dir, single_manifest, model_id, prompt, single_hashes)
        if not multi or multi.keys() != single.keys():
            raise ValueError(f"{model_id}: expected the same replica IDs in both configurations")
        eligible = set(multi_hashes) - exclusions[model_id]
        common = sorted(eligible.intersection(*multi.values(), *single.values()))
        if not common:
            raise ValueError(f"{model_id}: no eligible contracts have valid predictions across both configurations")

        comparisons.append({
            "label": MODEL_LABELS.get(model_id, model_id).translate(LATEX_ESCAPES),
            "prompt": prompt_label(prompt).translate(LATEX_ESCAPES),
            "contracts": len(common),
            "replicas": len(multi),
            "multi": pooled_counts(multi, common, annotations),
            "single": pooled_counts(single, common, annotations),
        })
    return comparisons


def render_table(comparisons):
    replica_counts = {model["replicas"] for model in comparisons}
    if len(replica_counts) != 1:
        raise ValueError("Expected the same number of replicas for all models")
    replicas = replica_counts.pop()
    runs = "three" if replicas == 3 else str(replicas)
    sizes = Counter(model["contracts"] for model in comparisons)
    usual, _ = sizes.most_common(1)[0]
    sample = f"{usual} contracts per model"
    exceptions = [f"{model['contracts']} for {model['label']}" for model in comparisons if model["contracts"] != usual]
    if exceptions:
        sample += ", with " + ", ".join(exceptions)

    glossary = [
        f"{short} = {LEGACY_LABELS[category].lower().replace('low level', 'low-level')}"
        for category, short in CLASSES.items()
    ]
    glossary[-1] = "and " + glossary[-1]
    caption = (
        "Confusion counts for the best multi-target prompt and its recomposed single-target variants (RQ2). "
        "For each model, both configurations are evaluated on the same contracts. "
        rf"Counts are summed over {runs} runs per contract ({sample}). " + ", ".join(glossary) + "."
    )
    columns = [r"\shortstack[l]{Best prompt \\ Model}", "Target", r"\shortstack{Confusion \\ matrix}", *CLASSES.values()]
    lines = [
        r"% Requires \usepackage{booktabs,multirow}", r"\begin{table*}[tp]", r"\centering", rf"\caption{{{caption}}}",
        r"\label{tab:rq2-confusion-counts}", r"\footnotesize", r"\renewcommand{\arraystretch}{0.86}",
        r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llc*{8}{r}@{}}", r"\toprule",
        " & ".join(columns) + ROW_END, r"\midrule",
    ]
    for index, model in enumerate(comparisons):
        if index:
            lines.append(r"\midrule")
        model_label = rf"\shortstack[l]{{{model['prompt']} \\ {model['label']}}}"
        shared = rf"\multirow{{{2 * len(COUNTS)}}}{{*}}{{{model_label}}}"
        for config, key in [("Multi-target", "multi"), ("Single-target", "single")]:
            target = rf"\multirow{{{len(COUNTS)}}}{{*}}{{{config}}}"
            for row_index, count in enumerate(COUNTS):
                labels = [shared if row_index == 0 and key == "multi" else "", target if row_index == 0 else ""]
                row = [*labels, count.upper(), *(str(model[key][category][count]) for category in CLASSES)]
                lines.append(" & ".join(row) + ROW_END)
            if key == "multi":
                lines.append(rf"\cmidrule(l){{2-{len(columns)}}}")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multi-target-dir", type=Path, default=Path("results_extension"))
    parser.add_argument("--single-target-dir", type=Path, default=Path("results_extension_1x1/multilabel"),
                        help="Directory with the recomposed multilabel JSON files and manifest")
    parser.add_argument("--rq1a-report", type=Path, help="Default: paired_permutation_holm.json in multi-target-dir")
    parser.add_argument("--output", type=Path, default=Path("results_extension_1x1/rq2_confusion_matrix.tex"))
    args = parser.parse_args()
    multi_dir = args.multi_target_dir.expanduser()
    report_path = args.rq1a_report.expanduser() if args.rq1a_report else multi_dir / "paired_permutation_holm.json"
    output = args.output.expanduser()
    try:
        comparisons = compare_predictions(multi_dir, args.single_target_dir.expanduser(), report_path)
        table = render_table(comparisons)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(table, encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
