import pytest

from lexical_alignment.simalign_probe import create_aligner, score_probes, summarize_results

pytest.importorskip("simalign")


@pytest.fixture(scope="session")
def aligner():
    try:
        return create_aligner()
    except Exception as exc:
        pytest.skip(f"SimAlign model could not be loaded: {exc}")


def test_model_scores_matches_above_distractors_for_most_probes(aligner):
    rows = score_probes(aligner)
    summary = summarize_results(rows)
    losses = [row for row in rows if not row["win"]]

    assert summary["win_rate"] >= 0.65, {
        "summary": summary,
        "losses": losses,
    }
