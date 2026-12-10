"""Export the RQ1b mean prompt-pattern effects as a LaTeX table."""

import argparse
import json
from pathlib import Path

from export_metrics_latex import LATEX_ESCAPES
from export_rq1a_latex import MODEL_LABELS


PATTERNS = (("Persona", "persona"), ("CoT", "cot"), ("Few-shot", "few_shot"))
ROW_END = r" \\"


def render_table(report):
    models = report["mean_effect_by_model"]
    if not models:
        raise ValueError("The RQ1b report contains no model effects")

    lines = [
        r"% Requires \usepackage{booktabs}",
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Model & \multicolumn{3}{c}{Mean $\Delta$F1}" + ROW_END,
        r"\cmidrule(lr){2-4}",
        " & ".join(["", *(label for label, _ in PATTERNS)]) + ROW_END,
        r"\midrule",
    ]
    for model_id, effects in models.items():
        label = MODEL_LABELS.get(model_id, model_id).translate(LATEX_ESCAPES)
        values = [f"${effects[key]:+.3f}$" for _, key in PATTERNS]
        lines.append(" & ".join([label, *values]) + ROW_END)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("results_extension/paired_pattern_effects_holm.json"),
                        help="Path to the JSON report produced by rq1b_pattern_effects.py")
    parser.add_argument("--output", type=Path, help="Output path (default: rq1b_pattern_effects.tex beside the report)")
    args = parser.parse_args()
    source = args.report.expanduser()
    output = args.output.expanduser() if args.output else source.with_name("rq1b_pattern_effects.tex")
    try:
        if source.resolve() == output.resolve():
            raise ValueError("The output must be separate from the input report")
        table = render_table(json.loads(source.read_text(encoding="utf-8")))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(table, encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
