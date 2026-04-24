import argparse
import logging
from pathlib import Path

from sentence_transformers import SentenceTransformer
from transformers import logging as transformers_logging

from lexical_alignment.datasets import load_probe_csv
from lexical_alignment.simalign_probe import DEVICE, LEXICAL_PROBES, PROJECT_ROOT, summarize_results


MODEL_CONFIGS = {
    "labse": {
        "model_id": "sentence-transformers/LaBSE",
        "source_prefix": "",
        "target_prefix": "",
    },
    "e5": {
        "model_id": "intfloat/multilingual-e5-large",
        "source_prefix": "query: ",
        "target_prefix": "passage: ",
    },
}


def _local_model_dir(model_id):
    return PROJECT_ROOT / "models" / model_id.replace("/", "--")


def _load_model(model_key):
    config = MODEL_CONFIGS[model_key]
    model_id = config["model_id"]
    local_dir = _local_model_dir(model_id)

    if local_dir.exists():
        return SentenceTransformer(str(local_dir), device=DEVICE), str(local_dir), config

    model = SentenceTransformer(model_id, device=DEVICE)
    local_dir.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(local_dir))
    return model, str(local_dir), config


def _score_probe(model, config, english, latin_match, latin_nonmatch):
    texts = [
        config["source_prefix"] + english,
        config["target_prefix"] + latin_match,
        config["target_prefix"] + latin_nonmatch,
    ]
    embeddings = model.encode(texts, normalize_embeddings=True)
    match_score = float(embeddings[0] @ embeddings[1])
    nonmatch_score = float(embeddings[0] @ embeddings[2])
    return {
        "english": english,
        "latin_match": latin_match,
        "latin_nonmatch": latin_nonmatch,
        "match_score": match_score,
        "nonmatch_score": nonmatch_score,
        "margin": match_score - nonmatch_score,
        "win": match_score > nonmatch_score,
    }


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
        help="Optional CSV with english, latin_match, latin_nonmatch columns.",
    )
    parser.add_argument(
        "--losses-only",
        action="store_true",
        help="Print only losing rows after the summary.",
    )
    args = parser.parse_args()

    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()

    model, model_path, config = _load_model(args.model)
    probes = load_probe_csv(args.dataset) if args.dataset else LEXICAL_PROBES
    rows = [_score_probe(model, config, *probe) for probe in probes]
    summary = summarize_results(rows)
    display_rows = [row for row in rows if not row["win"]] if args.losses_only else rows

    print(f"Model: {model_path}")
    print(f"Device: {DEVICE}")
    if args.dataset:
        print(f"Dataset: {args.dataset}")
    print(f"Wins: {summary['wins']}/{summary['total']} ({summary['win_rate']:.1%})")
    print()
    print(
        f"{'English':<10} {'Match':<12} {'Distractor':<12} "
        f"{'Match':>9} {'Distractor':>11} {'Margin':>9} Result"
    )
    print("-" * 81)
    for row in display_rows:
        result = "WIN" if row["win"] else "LOSS"
        print(
            f"{row['english']:<10} {row['latin_match']:<12} {row['latin_nonmatch']:<12} "
            f"{row['match_score']:>9.4f} {row['nonmatch_score']:>11.4f} "
            f"{row['margin']:>9.4f} {result}"
        )


if __name__ == "__main__":
    main()
