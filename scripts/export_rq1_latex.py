"""Compute RQ1 full-prompt ablation contrasts and export the results to LaTeX."""

from pathlib import Path

import numpy as np

from _rq1_analysis import (
    analysis_parser, apply_holm, load_matrix, paired_statistics, validate_sampling, write_report,
)
from export_metrics_latex import LATEX_ESCAPES, prompt_label


MODEL_LABELS = {
    "gemma4-12b-it": "Gemma",
    "deepseek-coder-v2-lite-instruct": "DeepSeek",
    "rwkv7-g1m-13-3b-lmstudio": "RWKV",
    "qwen36-35b-a3b": "Qwen",
    "dory1-0-4b-bf16": "Dory",
    "nemotron-3-nano-30b-a3b-fp8": "Nemotron",
}
REFERENCE = "TASK_PERSONA_COT_FEW_SHOT"
VARIANTS = (
    "TASK_COT_FEW_SHOT", "TASK_PERSONA_FEW_SHOT", "TASK_PERSONA_COT",
    "TASK_FEW_SHOT", "TASK_COT", "TASK_PERSONA", "TASK_ONLY",
)


def analyze(args):
    models, contract_ids, _, categories = load_matrix(args.results_dir.expanduser(), args.annotations.expanduser())
    rng = np.random.default_rng(args.seed)
    results = {}
    for model_id, model in models.items():
        keys = model["contracts"]
        scores = {
            prompt: np.array([values[key] for key in keys])
            for prompt, values in model["scores"].items()
        }
        differences = np.column_stack([scores[REFERENCE] - scores[prompt] for prompt in VARIANTS])
        contrasts = [
            {"variant": number, "prompt": prompt, "mean_f1": float(scores[prompt].mean()), **statistics}
            for number, (prompt, statistics) in enumerate(
                zip(VARIANTS, paired_statistics(differences, args.permutations, args.bootstrap, rng)),
                start=1,
            )
        ]
        apply_holm(contrasts)
        results[model_id] = {
            "contracts": len(keys),
            "excluded_contract_ids": sorted(contract_ids.difference(keys)),
            "reference_mean_f1": float(scores[REFERENCE].mean()),
            "contrasts": contrasts,
        }

    return {
        "reference_prompt": REFERENCE,
        "metric": "Mean per-contract multilabel F1 from per-class prediction rates across three replicas",
        "comparison": "Two-sided paired Monte Carlo permutation test on full-prompt minus ablation F1",
        "multiple_comparison_correction": "Holm across seven contrasts separately for each model",
        "confidence_intervals": "Unadjusted 95% paired percentile bootstrap intervals",
        "alpha": 0.05,
        "permutations": args.permutations,
        "bootstrap_resamples": args.bootstrap,
        "random_seed": args.seed,
        "class_labels": categories,
        "models": results,
    }


def render_table(report):
    row_end = r" \\"
    reference = prompt_label(report["reference_prompt"]).translate(LATEX_ESCAPES)
    lines = [
        r"% Requires \usepackage{booktabs}",
        r"\begin{table*}[tp]",
        r"\centering",
        r"\caption{RQ1 ablation results by model. $\Delta F_1$ is the mean per-contract "
        r"$F_1$ of the full prompt minus that of the variant. Intervals are unadjusted 95\% "
        r"paired bootstrap confidence intervals. Holm adjusts the seven comparisons "
        r"within each model. Bold $p$-values indicate adjusted $p<0.05$.}",
        r"\label{tab:rq1-ablation}",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Model & Prompt & $F_1$ & $\Delta F_1$ & 95\% CI & Holm-adjusted $p$"
        + row_end,
    ]
    for model_id, model in report["models"].items():
        lines.append(r"\midrule")
        label = MODEL_LABELS.get(model_id, model_id).translate(LATEX_ESCAPES)
        full_row = [label, rf"\textbf{{Full}} ({reference})", f"{model['reference_mean_f1']:.2f}", "---", "---", "---"]
        lines.append(" & ".join(full_row) + row_end)
        lines.append(r"\cmidrule(l){2-6}")
        for contrast in model["contrasts"]:
            low, high = (round(bound, 2) or 0.0 for bound in contrast["ci_95_percent"])
            p_value = contrast["p_value_holm"]
            p_label = r"\(<0.001\)" if p_value < 0.001 else f"{p_value:.3f}"
            if contrast["significant"]:
                p_label = rf"{{\bfseries\boldmath {p_label}}}"
            variant = prompt_label(contrast["prompt"]).translate(LATEX_ESCAPES)
            delta = round(contrast["delta_f1_a_minus_b"], 2)
            row = [
                "",
                f"V{contrast['variant']} ({variant})",
                f"{contrast['mean_f1']:.2f}",
                f"{delta:+.2f}" if delta else "0.00",
                f"[{low:.2f}, {high:.2f}]",
                p_label,
            ]
            lines.append(" & ".join(row) + row_end)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def main():
    parser = analysis_parser(__doc__, seed=20261207)
    parser.add_argument("--latex-output", type=Path,
                        help="Override the LaTeX table path inside the results directory")
    args = parser.parse_args()
    validate_sampling(parser, args)
    report_path = (args.output or args.results_dir / "rq1_ablation_holm.json").expanduser()
    table_path = (args.latex_output or args.results_dir / "rq1_ablation.tex").expanduser()
    try:
        if report_path.resolve() == table_path.resolve():
            raise ValueError("Choose different paths for the JSON report and the LaTeX table")
        report = analyze(args)
        table = render_table(report)
        write_report(report_path, report)
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(table, encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(report_path)
    print(table_path)


if __name__ == "__main__":
    main()
