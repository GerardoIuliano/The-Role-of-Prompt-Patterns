"""RQ1a: compare every pair of prompt configurations within each model."""

from itertools import combinations

import numpy as np

from _rq1_analysis import (
    analysis_parser, apply_holm, load_matrix, paired_statistics, validate_sampling, write_report,
)


def refine_p_value(differences, permutations, seed):
    """Re-estimate a single p-value with additional Monte Carlo draws."""
    nonzero = differences[differences != 0]
    threshold = abs(nonzero.sum()) - 1e-12
    extreme = 0
    rng = np.random.default_rng(seed)
    for start in range(0, permutations, 20_000):
        count = min(20_000, permutations - start)
        signs = 2.0 * rng.integers(0, 2, (count, len(nonzero)), dtype=np.int8) - 1.0
        extreme += int(np.count_nonzero(np.abs(signs @ nonzero) >= threshold))
    return (extreme + 1) / (permutations + 1)


def maximal_groups(ranking, comparisons):
    significant = {
        frozenset((row["prompt_a"], row["prompt_b"])) for row in comparisons if row["significant"]
    }
    compatible = [
        frozenset(group)
        for size in range(1, len(ranking) + 1)
        for group in combinations(ranking, size)
        if all(frozenset(pair) not in significant for pair in combinations(group, 2))
    ]
    return [sorted(group, key=ranking.index) for group in compatible if not any(group < other for other in compatible)]


def analyze(args):
    models, contracts, prompt_ids, categories = load_matrix(args.results_dir, args.annotations)
    if args.refine:
        model_id, prompt_a, prompt_b = args.refine
        if model_id not in models or prompt_a == prompt_b or not {prompt_a, prompt_b} <= set(prompt_ids):
            raise ValueError("--refine requires an evaluated model ID and two distinct prompt IDs")

    report = {
        "metric": "Mean per-contract multilabel F1 from per-class prediction rates across three replicas",
        "comparison": "Two-sided paired Monte Carlo permutation test, swapping scores within each contract",
        "multiple_comparison_correction": "Holm across the 28 prompt pairs within each model",
        "confidence_intervals": "Unadjusted paired percentile bootstrap intervals for the mean F1 difference",
        "alpha": 0.05,
        "default_permutations": args.permutations,
        "bootstrap_resamples": args.bootstrap,
        "random_seed": args.seed,
        "refinement_seed": args.refinement_seed if args.refine else None,
        "class_labels": categories,
        "models": {},
    }
    rng = np.random.default_rng(args.seed)
    for model_id, model in models.items():
        keys = model["contracts"]
        scores = {prompt: np.array(list(values.values())) for prompt, values in model["scores"].items()}
        ranking = sorted(scores, key=lambda prompt: -scores[prompt].mean())
        pairs = list(combinations(ranking, 2))
        differences = np.column_stack([scores[left] - scores[right] for left, right in pairs])
        statistics = paired_statistics(differences, args.permutations, args.bootstrap, rng)
        comparisons = [{"prompt_a": a, "prompt_b": b, **row} for (a, b), row in zip(pairs, statistics)]
        if args.refine and model_id == args.refine[0]:
            target = set(args.refine[1:])
            index = next(index for index, pair in enumerate(pairs) if set(pair) == target)
            comparisons[index]["p_value"] = refine_p_value(
                differences[:, index], args.refine_permutations, args.refinement_seed,
            )
            comparisons[index]["permutations"] = args.refine_permutations
        apply_holm(comparisons)
        report["models"][model_id] = {
            "contracts": len(keys),
            "excluded_contract_ids": sorted(contracts - set(keys)),
            "mean_f1_by_prompt": {prompt: float(scores[prompt].mean()) for prompt in ranking},
            "significant_pairs": sum(row["significant"] for row in comparisons),
            "maximal_nonsignificant_groups": maximal_groups(ranking, comparisons),
            "pairwise_comparisons": comparisons,
        }
    return report


def main():
    parser = analysis_parser(__doc__, seed=20261207)
    parser.add_argument("--refine", nargs=3, metavar=("MODEL", "PROMPT_A", "PROMPT_B"),
                        help="Re-estimate one comparison's p-value before Holm correction")
    parser.add_argument("--refine-permutations", type=int, default=10_000_000)
    parser.add_argument("--refinement-seed", type=int, default=20261208)
    args = parser.parse_args()
    validate_sampling(parser, args)
    if args.refine and (args.refine_permutations <= args.permutations or args.refinement_seed < 0):
        parser.error("refinement requires more permutations than the default test and a non-negative seed")
    destination = args.output or args.results_dir / "paired_permutation_holm.json"
    try:
        write_report(destination, analyze(args))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(destination)


if __name__ == "__main__":
    main()
