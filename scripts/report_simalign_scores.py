import logging

from transformers import logging as transformers_logging

from lexical_alignment.simalign_probe import (
    DEVICE,
    MODEL,
    create_aligner,
    score_probes,
    summarize_results,
)


def main():
    logging.getLogger("simalign").setLevel(logging.WARNING)
    logging.getLogger("simalign.simalign").setLevel(logging.WARNING)
    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()
    aligner = create_aligner()
    rows = score_probes(aligner)
    summary = summarize_results(rows)

    print(f"Model: {MODEL}")
    print(f"Device: {DEVICE}")
    print(f"Wins: {summary['wins']}/{summary['total']} ({summary['win_rate']:.1%})")
    print()
    print(
        f"{'English':<10} {'Match':<10} {'Distractor':<12} "
        f"{'Match':>9} {'Distractor':>11} {'Margin':>9} Result"
    )
    print("-" * 79)
    for row in rows:
        result = "WIN" if row["win"] else "LOSS"
        print(
            f"{row['english']:<10} {row['latin_match']:<10} {row['latin_nonmatch']:<12} "
            f"{row['match_score']:>9.4f} {row['nonmatch_score']:>11.4f} "
            f"{row['margin']:>9.4f} {result}"
        )


if __name__ == "__main__":
    main()
