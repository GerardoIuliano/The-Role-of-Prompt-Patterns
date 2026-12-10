"""Export the matrix's per-model metrics as a LaTeX table."""

import argparse
import json
from pathlib import Path
from textwrap import wrap


AVERAGES = ("macro", "micro", "weighted")
METRICS = (("Prec", "precision"), ("Rec", "recall"), ("F1", "f1_score"), ("MCC", "mcc"))
LATEX_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
})


def prompt_label(prompt_id):
    if prompt_id == "TASK_ONLY":
        return "T"
    return (prompt_id.replace("TASK_", "T_").replace("FEW_SHOT", "FS")
            .replace("PERSONA", "P").replace("COT", "CoT").replace("_", "-"))


def latex_label(label):
    # Allow line breaks after hyphens in long model and prompt labels.
    lines = wrap(label.replace("-", "- "), width=15, break_long_words=False)
    escaped = [line.replace("- ", "-").translate(LATEX_ESCAPES) for line in lines]
    if len(escaped) <= 1:
        return label.translate(LATEX_ESCAPES)
    return r"\shortstack[l]{" + r" \\ ".join(escaped) + "}"


def render_table(prompt_ids, reports):
    metric_count = len(METRICS)
    alignment = "ll" + "r" * metric_count * len(reports)
    headings = ["Prompt", "Average"]
    rules = []
    for column, model_id in enumerate(reports):
        headings.append(rf"\multicolumn{{{metric_count}}}{{c}}{{{latex_label(model_id)}}}")
        first = 3 + column * metric_count
        rules.append(rf"\cmidrule(lr){{{first}-{first + metric_count - 1}}}")

    row_end = r" \\"
    metric_headers = [label for label, _ in METRICS] * len(reports)
    lines = [
        r"% Requires \usepackage{booktabs}",
        rf"\begin{{tabular}}{{{alignment}}}",
        r"\toprule",
        " & ".join(headings) + row_end,
        " ".join(rules),
        " & ".join(["", "", *metric_headers]) + row_end,
    ]

    for prompt_id in prompt_ids:
        lines.append(r"\midrule")
        label = latex_label(prompt_label(prompt_id))
        for average in AVERAGES:
            row = [label, average]
            for report in reports.values():
                prompt = report["prompts"].get(prompt_id, {})
                metrics = prompt.get(f"{average}_avg") or {}
                for _, key in METRICS:
                    value = metrics.get(key)
                    row.append("---" if value is None else str(round(value * 100)))
            lines.append(" & ".join(row) + row_end)

    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results_extension"),
                        help="Directory containing matrix_manifest.json and metrics_by_model/")
    parser.add_argument("--output", type=Path,
                        help="Output path (default: metrics_by_model/metrics_by_prompt.tex inside the results directory)")
    args = parser.parse_args()
    results_dir = args.results_dir.expanduser()
    metrics_dir = results_dir / "metrics_by_model"
    output = args.output.expanduser() if args.output else metrics_dir / "metrics_by_prompt.tex"

    try:
        manifest = json.loads((results_dir / "matrix_manifest.json").read_text(encoding="utf-8"))
        reports = {}
        for model_id in manifest["models"]:
            path = metrics_dir / f"{model_id}.json"
            if path.is_file():
                reports[model_id] = json.loads(path.read_text(encoding="utf-8"))
        if not reports:
            raise ValueError(f"No per-model metrics found in {metrics_dir}. Run summarize_matrix.py first.")
        table = render_table(manifest["prompt_hashes"], reports)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(table, encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
