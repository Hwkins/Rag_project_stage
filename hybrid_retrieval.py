import re
from math import log

STOP_WORDS = {
    "a", "ai", "al", "alla", "alle", "come", "con", "cosa", "devo",
    "del", "della", "di", "e", "è", "gli", "i", "il", "in", "la", "le",
    "lo", "per", "qual", "quale", "quali", "si", "sono", "trova", "un",
    "una",
}
RRF_RANK_CONSTANT = 60


def tokenize(text):
    """Normalizza il testo in termini alfabetici significativi."""
    words = re.findall(r"[^\W\d_]+", text.casefold())
    return set(words) - STOP_WORDS


def lexical_search(question, collection, limit=2):
    """Ordina i chunk con una semplice ponderazione IDF dei termini condivisi."""
    question_words = tokenize(question)
    stored = collection.get(include=["documents", "metadatas"])
    tokenized_documents = [tokenize(document) for document in stored["documents"]]
    document_count = len(tokenized_documents)
    document_frequencies = {
        word: sum(word in document_words for document_words in tokenized_documents)
        for word in question_words
    }
    ranked_results = []

    for chunk_id, document, metadata, document_words in zip(
        stored["ids"],
        stored["documents"],
        stored["metadatas"],
        tokenized_documents,
    ):
        matching_words = question_words & document_words
        score = sum(
            log((document_count + 1) / (document_frequencies[word] + 1)) + 1
            for word in matching_words
        )

        if score > 0:
            ranked_results.append(
                {
                    "id": chunk_id,
                    "document": document,
                    "metadata": metadata,
                    "lexical_score": score,
                    "matching_words": sorted(matching_words),
                }
            )

    ranked_results.sort(
        key=lambda result: (-result["lexical_score"], result["id"])
    )
    return ranked_results[:limit]


def fuse_rankings(vector_ids, lexical_ids, limit=2, weights=(1.0, 1.0)):
    """Combina classifiche vettoriali e lessicali con Reciprocal Rank Fusion."""
    if len(weights) != 2 or any(weight <= 0 for weight in weights):
        raise ValueError("weights deve contenere due valori positivi.")

    scores = {}

    for ranking, weight in zip((vector_ids, lexical_ids), weights):
        for position, chunk_id in enumerate(ranking, start=1):
            contribution = weight / (RRF_RANK_CONSTANT + position)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + contribution

    ordered_ids = sorted(
        scores,
        key=lambda chunk_id: (-scores[chunk_id], chunk_id),
    )
    return ordered_ids[:limit]
