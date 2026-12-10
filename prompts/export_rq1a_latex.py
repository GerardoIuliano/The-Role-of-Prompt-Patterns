"""Export the RQ1a pairwise comparison report as a LaTeX table."""

import argparse
import json
from pathlib import Path

from export_metrics_latex import LATEX_ESCAPES, prompt_label


MODEL_LABELS = {
    "gemma4-12b-it": "Gemma 4",
    "deepseek-coder-v2-lite-instruct": "DeepSeek",
    "rwkv7-g1m-13-3b-lmstudio": "RWKV-7",
    "qwen36-35b-a3b": "Qwen3.6",
    "dory1-0-4b-bf16": "Dory",
    "nemotron-3-nano-30b-a3b-fp8": "Nemotron 3 Nano",
}
ROW_END = r" \tabularnewline"


def prompt_list(prompts):
    return ", ".join(prompt_label(prompt).translate(LATEX_ESCAPES) for prompt in prompts)


def render_table(report):
    models = report["models"]
    if not models:
        raise ValueError("The RQ1a report contains no model results")

    lines = [
        r"% Requires \usepackage{booktabs}",
        r"\begingroup",
        r"\small",
        r"\setlength{\tabcolsep}{0.008\linewidth}",
        r"\begin{tabular}{@{}p{0.12\linewidth}p{0.15\linewidth}p{0.10\linewidth}"
        r"p{0.16\linewidth}p{0.40\linewidth}@{}}",
        r"\toprule",
        r"\raggedright Model & \raggedright Highest-F1 prompt & \raggedright Mean F1 per contract & "
        r"\raggedright Significantly outperformed & \raggedright Maximal groups with no significant pairwise differences"
        + ROW_END,
        r"\midrule",
    ]
    for model_id, model in models.items():
        scores = model["mean_f1_by_prompt"]
        best = max(scores, key=scores.__getitem__)
        defeated = [
            pair["prompt_b"] for pair in model["pairwise_comparisons"]
            if pair["prompt_a"] == best and pair["significant"]
        ]
        groups = [
            "All eight configurations" if len(group) == len(scores) == 8
            else r"\{" + prompt_list(group) + r"\}"
            for group in model["maximal_nonsignificant_groups"]
        ]
        label = MODEL_LABELS.get(model_id, model_id).translate(LATEX_ESCAPES)
        row = [label, prompt_list([best]), f"{scores[best]:.3f}",
               prompt_list(defeated) or "None", r"\newline ".join(groups)]
        lines.append(" & ".join(rf"\raggedright {cell}" for cell in row) + ROW_END)
        lines.append(r"\addlinespace")

    lines[-1:] = [r"\bottomrule", r"\end{tabular}", r"\endgroup"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("results_extension/paired_permutation_holm.json"),
                        help="Path to the JSON report produced by rq1a_prompt_comparisons.py")
    parser.add_argument("--output", type=Path, help="Output path (default: rq1a_prompt_comparisons.tex beside the report)")
    args = parser.parse_args()
    source = args.report.expanduser()
    output = args.output.expanduser() if args.output else source.with_name("rq1a_prompt_comparisons.tex")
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
