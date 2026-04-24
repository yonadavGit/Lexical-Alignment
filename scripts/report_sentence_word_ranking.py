import argparse
import logging

from transformers import logging as transformers_logging

from lexical_alignment.datasets import load_word_gloss_csv
from lexical_alignment.ranking import rank_word_glosses, summarize_ranking
from lexical_alignment.simalign_probe import DEVICE
from scripts.report_sentence_embedding_scores import MODEL_CONFIGS, _load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_CONFIGS),
        default="labse",
        help="Sentence embedding model to evaluate.",
    )
    parser.add_argument(
        "--dataset",
        default="data/seneca_providence_sentence_words.csv",
        help="CSV with latin, english columns.",
    )
    parser.add_argument(
        "--losses-only",
        action="store_true",
        help="Print only rows where the correct Latin word is not rank 1.",
    )
    args = parser.parse_args()

    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()

    model, model_path, config = _load_model(args.model)
    word_glosses = load_word_gloss_csv(args.dataset)
    rows = rank_word_glosses(model, config, word_glosses)
    summary = summarize_ranking(rows)
    display_rows = [row for row in rows if row["rank"] != 1] if args.losses_only else rows

    print(f"Model: {model_path}")
    print(f"Device: {DEVICE}")
    print(f"Dataset: {args.dataset}")
    print(
        f"Top-1: {summary['top1']}/{summary['total']} ({summary['top1_rate']:.1%}) | "
        f"Top-3: {summary['top3']}/{summary['total']} ({summary['top3_rate']:.1%}) | "
        f"Top-5: {summary['top5']}/{summary['total']} ({summary['top5_rate']:.1%}) | "
        f"Mean rank: {summary['mean_rank']:.2f}"
    )
    print()
    print(
        f"{'Latin':<16} {'English':<18} {'Rank':>4} {'Match':>8} "
        f"{'Best Latin':<16} {'Best English':<18} {'Best':>8}"
    )
    print("-" * 99)
    for row in display_rows:
        print(
            f"{row['latin']:<16} {row['english']:<18} {row['rank']:>4} "
            f"{row['match_score']:>8.4f} {row['best_latin']:<16} "
            f"{row['best_english']:<18} {row['best_score']:>8.4f}"
        )


if __name__ == "__main__":
    main()
