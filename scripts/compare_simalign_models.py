import logging
from pathlib import Path

from transformers import logging as transformers_logging

from lexical_alignment.simalign_probe import (
    DEVICE,
    MODEL_ALIASES,
    PROJECT_ROOT,
    create_aligner,
    score_probes,
    summarize_results,
)


def _resolve_model(model_name):
    model_id = MODEL_ALIASES.get(model_name, model_name)
    local_model = PROJECT_ROOT / "models" / model_id
    return str(local_model) if local_model.exists() else model_name


def main():
    logging.getLogger("simalign").setLevel(logging.WARNING)
    logging.getLogger("simalign.simalign").setLevel(logging.WARNING)
    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()

    model_names = ["bert", "xlmr"]
    results_by_model = {}

    print(f"Device: {DEVICE}")
    for model_name in model_names:
        model = _resolve_model(model_name)
        aligner = create_aligner(model=model)
        rows = score_probes(aligner)
        results_by_model[model_name] = rows
        summary = summarize_results(rows)
        print(f"{model_name}: {summary['wins']}/{summary['total']} ({summary['win_rate']:.1%})")

    print()
    print(
        f"{'English':<10} {'Match':<12} {'Distractor':<12} "
        f"{'bert':>9} {'xlmr':>9} {'Best':<5}"
    )
    print("-" * 65)

    for bert_row, xlmr_row in zip(results_by_model["bert"], results_by_model["xlmr"]):
        bert_margin = bert_row["margin"]
        xlmr_margin = xlmr_row["margin"]
        if bert_margin == xlmr_margin:
            best = "tie"
        else:
            best = "bert" if bert_margin > xlmr_margin else "xlmr"

        print(
            f"{bert_row['english']:<10} {bert_row['latin_match']:<12} "
            f"{bert_row['latin_nonmatch']:<12} {bert_margin:>9.4f} "
            f"{xlmr_margin:>9.4f} {best:<5}"
        )


if __name__ == "__main__":
    main()
