"""RQ1b: compare the effect of each prompt pattern across model pairs."""

from itertools import combinations

import numpy as np

from _rq1_analysis import (
    FACTORIAL_DETECTION_PROMPTS, analysis_parser, apply_holm, load_matrix, paired_statistics,
    validate_sampling, write_report,
)


def pattern_pairs(prompt_ids):
    """For each pattern, pair every configuration with its pattern-absent counterpart."""
    configurations = {frozenset(FACTORIAL_DETECTION_PROMPTS[prompt]): prompt for prompt in prompt_ids}
    patterns = sorted(set().union(*configurations))
    return {
        pattern: [(prompt, configurations[factors - {pattern}])
                  for factors, prompt in configurations.items() if pattern in factors]
        for pattern in patterns
    }


def analyze(args):
    models, contracts, prompt_ids, categories = load_matrix(args.results_dir, args.annotations)
    if len(models) < 2:
        raise ValueError("At least two evaluated models are required")
    keys = sorted(contracts.intersection(*(model["contracts"] for model in models.values())))
    if not keys:
        raise ValueError("No contracts have valid predictions across all evaluated models")

    prompt_pairs = pattern_pairs(prompt_ids)
    effects = {}
    for model_id, model in models.items():
        scores = {prompt: np.array([values[key] for key in keys]) for prompt, values in model["scores"].items()}
        effects[model_id] = {
            pattern: np.mean([scores[present] - scores[absent] for present, absent in pairs], axis=0)
            for pattern, pairs in prompt_pairs.items()
        }
    model_pairs = list(combinations(models, 2))
    contrasts = [(pattern, a, b) for pattern in prompt_pairs for a, b in model_pairs]
    differences = np.column_stack([effects[a][pattern] - effects[b][pattern] for pattern, a, b in contrasts])
    statistics = paired_statistics(differences, args.permutations, args.bootstrap, np.random.default_rng(args.seed))
    comparisons = [
        {"pattern": pattern, "model_a": a, "model_b": b, **row}
        for (pattern, a, b), row in zip(contrasts, statistics)
    ]
    apply_holm(comparisons)
    return {
        "metric": "Difference in mean pattern effects across models, measured in per-contract multilabel F1",
        "effect": "Mean F1 with the pattern minus F1 without it across four matched prompt pairs",
        "comparison": "Two-sided paired Monte Carlo permutation test, swapping model effects within each contract",
        "multiple_comparison_correction": f"Holm across all {len(comparisons)} pattern-by-model-pair comparisons",
        "confidence_intervals": "Unadjusted paired percentile bootstrap intervals for the mean difference in effects",
        "alpha": 0.05,
        "default_permutations": args.permutations,
        "bootstrap_resamples": args.bootstrap,
        "random_seed": args.seed,
        "class_labels": categories,
        "contracts": len(keys),
        "excluded_contract_ids": sorted(contracts - set(keys)),
        "prompt_pairs_by_pattern": {
            pattern: [{"present": present, "absent": absent} for present, absent in pairs]
            for pattern, pairs in prompt_pairs.items()
        },
        "mean_effect_by_model": {
            model_id: {pattern: float(values.mean()) for pattern, values in pattern_effect.items()}
            for model_id, pattern_effect in effects.items()
        },
        "significant_pairs": sum(row["significant"] for row in comparisons),
        "pairwise_comparisons": comparisons,
    }


def main():
    parser = analysis_parser(__doc__, seed=20261209)
    args = parser.parse_args()
    validate_sampling(parser, args)
    destination = args.output or args.results_dir / "paired_pattern_effects_holm.json"
    try:
        write_report(destination, analyze(args))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(destination)


if __name__ == "__main__":
    main()
