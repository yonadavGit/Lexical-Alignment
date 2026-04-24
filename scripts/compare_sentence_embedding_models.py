import logging

from transformers import logging as transformers_logging

from lexical_alignment.simalign_probe import DEVICE, LEXICAL_PROBES, summarize_results
from scripts.report_sentence_embedding_scores import MODEL_CONFIGS, _load_model, _score_probe


def main():
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()

    model_keys = ["labse", "e5"]
    results_by_model = {}

    print(f"Device: {DEVICE}")
    for model_key in model_keys:
        model, model_path, config = _load_model(model_key)
        rows = [_score_probe(model, config, *probe) for probe in LEXICAL_PROBES]
        results_by_model[model_key] = rows
        summary = summarize_results(rows)
        print(f"{model_key}: {summary['wins']}/{summary['total']} ({summary['win_rate']:.1%})")
        print(f"  {model_path}")

    print()
    print(
        f"{'English':<10} {'Match':<12} {'Distractor':<12} "
        f"{'LaBSE':>9} {'E5':>9} {'Best':<5}"
    )
    print("-" * 65)

    for labse_row, e5_row in zip(results_by_model["labse"], results_by_model["e5"]):
        labse_margin = labse_row["margin"]
        e5_margin = e5_row["margin"]
        best = "labse" if labse_margin >= e5_margin else "e5"
        print(
            f"{labse_row['english']:<10} {labse_row['latin_match']:<12} "
            f"{labse_row['latin_nonmatch']:<12} {labse_margin:>9.4f} "
            f"{e5_margin:>9.4f} {best:<5}"
        )


if __name__ == "__main__":
    main()
