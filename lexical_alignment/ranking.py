def rank_word_glosses(model, config, word_glosses):
    english_texts = [config["source_prefix"] + english for _, english in word_glosses]
    latin_texts = [config["target_prefix"] + latin for latin, _ in word_glosses]

    english_embeddings = model.encode(english_texts, normalize_embeddings=True)
    latin_embeddings = model.encode(latin_texts, normalize_embeddings=True)
    similarities = english_embeddings @ latin_embeddings.T

    rows = []
    for index, (latin, english) in enumerate(word_glosses):
        scores = similarities[index]
        order = scores.argsort()[::-1]
        rank = int((order == index).nonzero()[0][0]) + 1
        best_index = int(order[0])
        second_index = int(order[1]) if len(order) > 1 else best_index
        rows.append(
            {
                "latin": latin,
                "english": english,
                "rank": rank,
                "win": rank == 1,
                "match_score": float(scores[index]),
                "best_latin": word_glosses[best_index][0],
                "best_english": word_glosses[best_index][1],
                "best_score": float(scores[best_index]),
                "second_latin": word_glosses[second_index][0],
                "second_english": word_glosses[second_index][1],
                "second_score": float(scores[second_index]),
                "margin": float(scores[index] - scores[second_index]),
            }
        )
    return rows


def summarize_ranking(rows):
    top1 = sum(row["rank"] == 1 for row in rows)
    top3 = sum(row["rank"] <= 3 for row in rows)
    top5 = sum(row["rank"] <= 5 for row in rows)
    total = len(rows)
    mean_rank = sum(row["rank"] for row in rows) / total if total else 0.0
    return {
        "total": total,
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "top1_rate": top1 / total if total else 0.0,
        "top3_rate": top3 / total if total else 0.0,
        "top5_rate": top5 / total if total else 0.0,
        "mean_rank": mean_rank,
    }
