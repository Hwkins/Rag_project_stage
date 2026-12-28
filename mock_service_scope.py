"""Etichette editoriali per il perimetro del verificatore sul solo corpus mock."""

import json
import re
from functools import lru_cache

from settings import PROJECT_DIRECTORY


@lru_cache(maxsize=1)
def load_catalog():
    path = PROJECT_DIRECTORY / "documents" / "demo" / "servizi.json"
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def mock_review_indices(question, metadatas):
    """Seleziona gli indici annotati per tutti i servizi chiaramente nominati."""
    catalog = load_catalog()
    tags_by_passage = []
    for metadata in metadatas:
        tags = catalog["documents"].get(metadata.get("source"))
        chunk = metadata.get("chunk")
        # Se un passaggio non è annotato potrebbe contenere una regola utile.
        if not tags or not isinstance(chunk, int) or not 1 <= chunk <= len(tags):
            return None
        tags_by_passage.append(set(tags[chunk - 1]))

    text = question.casefold()
    requested = {
        service
        for service, aliases in catalog["aliases"].items()
        if any(re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text) for alias in aliases)
    }
    if not requested or not requested <= set().union(*tags_by_passage):
        return None
    return [
        index for index, tags in enumerate(tags_by_passage) if tags & requested
    ]
