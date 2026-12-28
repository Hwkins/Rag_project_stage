import re
from math import log

from facility_registry import find_facility_in_text

STOP_WORDS = {
    "a", "ai", "al", "alla", "alle", "come", "con", "cosa", "devo",
    "del", "della", "di", "e", "è", "gli", "i", "il", "in", "la", "le",
    "lo", "per", "qual", "quale", "quali", "si", "sono", "trova", "un",
    "una",
}
RRF_RANK_CONSTANT = 60
CONTEXT_SCOPE_PATTERN = re.compile(
    r"\s*\(riferito\s+a\s+[^)]*\)\s*",
    re.IGNORECASE,
)
SCHEDULE_PATTERN = re.compile(
    r"\b(?:orari[oa]?|apertur[ae]|apre|aperto|aperta|chiude|chiusur[ae])\b"
)
SCHEDULE_SERVICES = {
    "cup": re.compile(r"\b(?:cup|centro unico di prenotazione|prenotazion[ei])\b"),
    "visite_degenza": re.compile(r"\b(?:visit[ae]|degent[ei]|visitator[ei])\b"),
}
CUP_CHANNELS = {
    "telefono": re.compile(r"\b(?:telefon\w+|chiamare)\b"),
    "sportello": re.compile(r"\b(?:sportell[oi]|di persona|in presenza)\b"),
    "online": re.compile(r"\b(?:online|portale)\b"),
}


def select_schedule_passages(question, ranking_ids, chunks_by_id, limit):
    """Usa gli orari annotati quando presidio e servizio sono espliciti."""
    fallback = ranking_ids[:limit]
    normalized = question.casefold()
    if not SCHEDULE_PATTERN.search(normalized):
        return fallback
    facility = find_facility_in_text(question)
    services = [
        service for service, pattern in SCHEDULE_SERVICES.items()
        if pattern.search(normalized)
    ]
    if facility is None or len(services) != 1:
        return fallback

    service = services[0]
    candidates = []
    for chunk_id in ranking_ids:
        _, metadata, _ = chunks_by_id[chunk_id]
        if (
            metadata.get("facility_id") == facility.facility_id
            and metadata.get("service") == service
        ):
            candidates.append((chunk_id, metadata.get("channel")))
    if not candidates:
        return fallback
    if service != "cup":
        return [chunk_id for chunk_id, _ in candidates[:limit]]

    channels = {
        channel for channel, pattern in CUP_CHANNELS.items()
        if pattern.search(normalized)
    }
    if channels:
        if not channels <= {channel for _, channel in candidates}:
            return fallback
        candidates = [candidate for candidate in candidates if candidate[1] in channels]

    # Prima un passaggio per canale, poi eventuali integrazioni nello stesso canale.
    first_by_channel = {}
    for chunk_id, channel in candidates:
        first_by_channel.setdefault(channel, chunk_id)
    preferred = list(first_by_channel.values())
    seen = set(preferred)
    preferred.extend(chunk_id for chunk_id, _ in candidates if chunk_id not in seen)
    return preferred[:limit]


def tokenize(text):
    """Normalizza il testo in termini alfabetici significativi."""
    words = re.findall(r"[^\W\d_]+", text.casefold())
    return set(words) - STOP_WORDS


def lexical_content(document, metadata):
    """Esclude dai TXT l'intestazione ripetuta in ogni chunk.

    Titolo e categoria restano disponibili nei metadati e nel filtro per
    presidio, ma non devono falsare la rilevanza lessicale del contenuto.
    """
    if metadata.get("type") != "txt":
        return document
    _header, separator, body = document.partition("\n\n")
    return body if separator else document


def lexical_query(question):
    """Rimuove dal ranking la sola etichetta di contesto aggiunta dall'API."""
    return CONTEXT_SCOPE_PATTERN.sub(" ", question).strip()


def lexical_search(question, collection, limit=2):
    """Ordina i chunk con una semplice ponderazione IDF dei termini condivisi."""
    question_words = tokenize(lexical_query(question))
    stored = collection.get(include=["documents", "metadatas"])
    tokenized_documents = [
        tokenize(lexical_content(document, metadata))
        for document, metadata in zip(
            stored["documents"],
            stored["metadatas"],
        )
    ]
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
