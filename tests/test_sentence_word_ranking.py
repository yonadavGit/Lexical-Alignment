import pytest

from lexical_alignment.datasets import load_word_gloss_csv
from lexical_alignment.ranking import rank_word_glosses, summarize_ranking
from scripts.report_sentence_embedding_scores import _load_model

pytest.importorskip("sentence_transformers")


def test_labse_ranks_seneca_word_glosses_above_most_sentence_peers():
    model, _, config = _load_model("labse")
    word_glosses = load_word_gloss_csv("data/seneca_providence_sentence_words.csv")
    rows = rank_word_glosses(model, config, word_glosses)
    summary = summarize_ranking(rows)
    losses = [row for row in rows if row["rank"] != 1]

    assert summary["top1_rate"] >= 0.60, {
        "summary": summary,
        "losses": losses,
    }
