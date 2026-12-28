from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from hybrid_retrieval import fuse_rankings, lexical_search, select_schedule_passages, tokenize
from index_database import build_document_chunks
from rag_pipeline import format_source, prioritize_facility_ids
from rag_schemas import GroundedAnswer


def test_tokenize_normalizes_and_removes_stop_words():
    assert tokenize("Dove si trova il CUP del Giglio 123?") == {
        "dove",
        "cup",
        "giglio",
    }


def test_fuse_rankings_rewards_results_present_in_both_lists():
    assert fuse_rankings(
        ["vector-only", "shared"],
        ["shared", "lexical-only"],
        limit=2,
    ) == ["shared", "vector-only"]


def test_lexical_search_ignores_repeated_txt_header():
    collection = Mock()
    collection.get.return_value = {
        "ids": ["header-only", "cup-hours"],
        "documents": [
            "Titolo: Ospedale Giglio - CUP\nCategoria: prenotazioni\n\nEnte: Fondazione Giglio.",
            "Titolo: Ospedale Giglio - CUP\nCategoria: prenotazioni\n\nIl CUP è aperto dalle 8:30 alle 13:00.",
        ],
        "metadatas": [
            {"type": "txt"},
            {"type": "txt"},
        ],
    }

    results = lexical_search(
        "orari apertura CUP (riferito a Fondazione Istituto G. Giglio)",
        collection,
        limit=2,
    )

    assert [result["id"] for result in results] == ["cup-hours"]


def test_facility_name_prevents_cross_hospital_results():
    chunks = {
        "cto": (
            "Il Presidio CTO offre servizi al cittadino.",
            {"title": "Presidio CTO"},
            0.8,
        ),
        "giglio": (
            "Gli orari di visita sono pubblicati online.",
            {"title": "Ospedale Giglio"},
            0.2,
        ),
    }

    result = prioritize_facility_ids(
        "Quali sono gli orari di visita del CTO?",
        ["giglio", "cto"],
        chunks,
    )

    assert result == ["cto"]


def test_grounded_answer_rejects_a_status_as_answer_text():
    with pytest.raises(ValidationError):
        GroundedAnswer(status="answered", answer="answered")


@pytest.mark.parametrize(("question", "expected"), [
    ("Quali sono gli orari del CUP del Giglio?", ["telefono", "sportello"]),
    ("Quali sono gli orari del CUP telefonico del Giglio?", ["telefono", "telefono_extra"]),
    ("Quali sono gli orari dello sportello prenotazioni del Giglio?", ["sportello"]),
    ("Quali sono gli orari di visita ai degenti del Giglio?", ["visite"]),
    ("Quali sono gli orari del CUP al Cervello?", ["guida", "visite"]),
    ("Dove si trova il CUP del Giglio?", ["guida", "visite"]),
])
def test_schedule_retrieval_prioritizes_service_and_covers_channels(question, expected):
    labels = {
        "guida": {},
        "visite": {"service": "visite_degenza", "channel": "in_presenza"},
        "telefono": {"service": "cup", "channel": "telefono"},
        "telefono_extra": {"service": "cup", "channel": "telefono"},
        "sportello": {"service": "cup", "channel": "sportello"},
    }
    chunks = {
        chunk_id: ("", {"facility_id": "giglio_cefalu", **metadata}, 0.1)
        for chunk_id, metadata in labels.items()
    }

    assert select_schedule_passages(question, list(chunks), chunks, 2) == expected


def test_postgresql_documents_are_chunked_for_the_shared_collection():
    document = {
        "id": 7,
        "title": "Documento di prova",
        "content": "uno due tre quattro cinque",
        "updated_at": datetime(2026, 1, 2, tzinfo=timezone.utc),
    }

    chunks = build_document_chunks(document, chunk_size=3, overlap=1)

    assert [chunk["text"] for chunk in chunks] == [
        "uno due tre",
        "tre quattro cinque",
    ]
    assert chunks[0]["metadata"]["type"] == "postgresql"
    assert chunks[0]["metadata"]["source"] == "postgresql:documents:7"


def test_source_formatting_supports_pdf_and_postgresql():
    assert format_source({
        "type": "pdf",
        "source": "manuale.pdf",
        "page": 4,
    }) == "manuale.pdf — pagina 4"
    assert format_source({
        "type": "postgresql",
        "title": "Manuale interno",
    }) == "Manuale interno"
