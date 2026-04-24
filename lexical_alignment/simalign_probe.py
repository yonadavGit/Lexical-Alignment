import os
from pathlib import Path

import torch
from simalign import SentenceAligner


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ALIASES = {
    "bert": "bert-base-multilingual-cased",
    "xlmr": "xlm-roberta-base",
}
MODEL_NAME = os.environ.get("SIMALIGN_MODEL", "bert")
LOCAL_MODEL = PROJECT_ROOT / "models" / MODEL_ALIASES.get(MODEL_NAME, MODEL_NAME)
MODEL = str(LOCAL_MODEL) if LOCAL_MODEL.exists() else MODEL_NAME
DEVICE = os.environ.get(
    "SIMALIGN_DEVICE",
    "mps" if torch.backends.mps.is_available() else "cpu",
)

LEXICAL_PROBES = [
    ("water", "aqua", "gladius"),
    ("king", "rex", "via"),
    ("mother", "mater", "gladius"),
    ("city", "urbs", "panis"),
    ("peace", "pax", "equus"),
    ("love", "amor", "lapis"),
    ("book", "liber", "vinum"),
    ("sun", "sol", "porta"),
    ("ash", "cinis", "corona"),
    ("dew", "ros", "ferrum"),
    ("threshold", "limen", "equus"),
    ("plow", "aratrum", "gemma"),
    ("cloak", "pallium", "flumen"),
    ("shield", "scutum", "ficus"),
    ("helmet", "galea", "sal"),
    ("harbor", "portus", "os"),
    ("oath", "iusiurandum", "piscis"),
    ("envy", "invidia", "murus"),
    ("wound", "vulnus", "sidus"),
    ("fever", "febris", "hasta"),
    ("merchant", "mercator", "nubes"),
    ("sailor", "nauta", "ager"),
    ("witness", "testis", "hortus"),
    ("funeral", "funus", "lacus"),
]


def create_aligner(model=MODEL):
    return SentenceAligner(
        model=model,
        token_type="bpe",
        matching_methods="mai",
        device=DEVICE,
    )


def word_pair_score(aligner, english, latin):
    english_tokens = aligner.embed_loader.tokenizer.tokenize(english)
    latin_tokens = aligner.embed_loader.tokenizer.tokenize(latin)
    vectors = aligner.embed_loader.get_embed_list([[english], [latin]]).cpu().detach().numpy()
    english_vectors = vectors[0, : len(english_tokens)]
    latin_vectors = vectors[1, : len(latin_tokens)]
    similarity = aligner.get_similarity(english_vectors, latin_vectors)
    return float(similarity.mean())


def score_probe(aligner, english, latin_match, latin_nonmatch):
    match_score = word_pair_score(aligner, english, latin_match)
    nonmatch_score = word_pair_score(aligner, english, latin_nonmatch)
    return {
        "english": english,
        "latin_match": latin_match,
        "latin_nonmatch": latin_nonmatch,
        "match_score": match_score,
        "nonmatch_score": nonmatch_score,
        "margin": match_score - nonmatch_score,
        "win": match_score > nonmatch_score,
    }


def score_probes(aligner, probes=LEXICAL_PROBES):
    return [score_probe(aligner, *probe) for probe in probes]


def summarize_results(rows):
    wins = sum(row["win"] for row in rows)
    losses = len(rows) - wins
    return {
        "total": len(rows),
        "wins": wins,
        "losses": losses,
        "win_rate": wins / len(rows) if rows else 0.0,
    }
