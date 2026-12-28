from unittest.mock import patch
from route_workflow import RoutePlan
import pytest
from fastapi.testclient import TestClient

from api import app
from grounding import GroundingReview, number_sentences
from rag_pipeline import NoChunksFoundError
from rag_schemas import GroundedAnswer
from route_service import (
    Coordinates,
    GeocodingResult,
    RouteResult,
    RouteStep,
)


client = TestClient(app)
QUESTION = "Dove si trova il CUP del Giglio?"


@pytest.mark.parametrize(
    ("endpoint", "patch_target"),
    [
        ("/search", "api.retrieve_chunks"),
        ("/ask", "rag_pipeline.retrieve_hybrid_chunks"),
    ],
)
def test_missing_collection_returns_service_unavailable(endpoint, patch_target):
    with patch(patch_target, side_effect=NoChunksFoundError("Nessun chunk")):
        response = client.post(endpoint, json={"question": QUESTION})

    assert response.status_code == 503
    assert response.json() == {
        "detail": (
            "Nessun contenuto disponibile per la ricerca. "
            "Verificare l'indicizzazione."
        )
    }


@pytest.mark.parametrize(
    ("endpoint", "patch_target"),
    [("/search", "api.retrieve_chunks"), ("/ask", "api.answer_question")],
)
def test_blank_questions_are_rejected_before_retrieval(endpoint, patch_target):
    with patch(patch_target) as mocked_pipeline:
        response = client.post(endpoint, json={"question": "   "})

    assert response.status_code == 422
    mocked_pipeline.assert_not_called()


def test_search_returns_rounded_distances():
    with patch("api.retrieve_chunks") as mocked_retrieve:
        mocked_retrieve.return_value = (
            ["Il CUP telefonico risponde nei giorni feriali."],
            [{"title": "Ospedale Giglio - prenotazioni", "chunk": 1}],
            [0.123456],
        )
        response = client.post("/search", json={"question": QUESTION})

    assert response.status_code == 200
    assert response.json()["results"] == [
        {
            "title": "Ospedale Giglio - prenotazioni",
            "chunk_number": 1,
            "content": "Il CUP telefonico risponde nei giorni feriali.",
            "distance": 0.1235,
        }
    ]
    mocked_retrieve.assert_called_once_with(QUESTION)


def test_ask_returns_the_structured_pipeline_result():
    pipeline_result = {
        "answer": "Il CUP telefonico risponde nei giorni feriali.",
        "is_relevant": True,
        "sources": ["Ospedale Giglio - prenotazioni"],
        "distances": [0.8, 0.123456],
        "status": "answered",
    }
    with patch("api.answer_question", return_value=pipeline_result):
        response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 200
    assert response.json() == {
        "status": "answered",
        "answer": "Il CUP telefonico risponde nei giorni feriali.",
        "is_relevant": True,
        "sources": ["Ospedale Giglio - prenotazioni"],
        "best_distance": 0.1235,
    }


def test_invalid_model_output_returns_bad_gateway():
    def invalid_answer(_question):
        return GroundedAnswer.model_validate_json(
            '{"status": "answered", "answer": "answered"}'
        )

    with patch("api.answer_question", side_effect=invalid_answer):
        response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 502
    assert response.json() == {
        "detail": "Il modello ha prodotto una risposta non valida. Riprova."
    }


@pytest.mark.parametrize(
    ("question", "status", "answer", "is_relevant", "sources"),
    [
        (
            "Qual è l'indirizzo del Presidio CTO?",
            "answered",
            "Il Presidio CTO si trova in via Antonio Cassarà 2, Palermo.",
            True,
            ["Presidio CTO - orientamento"],
        ),
        (
            "In quale stanza si trova l'Archivio Cartelle Cliniche del CTO?",
            "missing_information",
            "La stanza non è indicata nei documenti.",
            True,
            ["Presidio CTO - orientamento"],
        ),
        (
            "Come cambio uno pneumatico?",
            "not_relevant",
            "I documenti non riguardano la manutenzione dei veicoli.",
            False,
            [],
        ),
    ],
)
def test_pipeline_preserves_the_three_response_states(
    question, status, answer, is_relevant, sources
):
    with (
        patch("rag_pipeline.retrieve_hybrid_chunks") as mocked_retrieve,
        patch("rag_pipeline.generate_structured_answer") as mocked_generate,
        patch("grounding.review_grounding", side_effect=approve_mock_evidence),
    ):
        mocked_retrieve.return_value = (
            [
                "Il Presidio CTO si trova in via Antonio Cassarà 2, Palermo.",
                "L'Archivio Cartelle Cliniche ha gli interni 8403 e 8433.",
            ],
            [
                {"title": "Presidio CTO - orientamento", "chunk": 1},
                {"title": "Presidio CTO - orientamento", "chunk": 2},
            ],
            [0.8, 0.2],
        )
        mocked_generate.return_value = GroundedAnswer(status=status, answer=answer)
        response = client.post("/ask", json={"question": question})

    assert response.status_code == 200
    assert response.json() == {
        "status": status,
        "answer": answer,
        "is_relevant": is_relevant,
        "sources": sources,
        "best_distance": 0.2,
    }
    generated_question, context = mocked_generate.call_args.args
    assert generated_question == question
    assert "via Antonio Cassarà 2" in context
    assert "interni 8403 e 8433" in context


@pytest.mark.parametrize(
    ("status", "expected_sources"),
    [
        (
            "answered",
            [
                "giglio_guida_rapida.pdf — pagina 1",
                "giglio_guida_rapida.pdf — pagina 2",
            ],
        ),
        (
            "missing_information",
            [
                "giglio_guida_rapida.pdf — pagina 1",
                "giglio_guida_rapida.pdf — pagina 2",
            ],
        ),
        ("not_relevant", []),
    ],
)
def test_pdf_sources_are_deduplicated_by_page(status, expected_sources):
    metadatas = [
        {
            "title": "giglio_guida_rapida",
            "source": "giglio_guida_rapida.pdf",
            "page": 1,
            "chunk": 1,
            "type": "pdf",
        },
        {
            "title": "giglio_guida_rapida",
            "source": "giglio_guida_rapida.pdf",
            "page": 1,
            "chunk": 2,
            "type": "pdf",
        },
        {
            "title": "giglio_guida_rapida",
            "source": "giglio_guida_rapida.pdf",
            "page": 2,
            "chunk": 1,
            "type": "pdf",
        },
    ]
    with (
        patch("rag_pipeline.retrieve_hybrid_chunks") as mocked_retrieve,
        patch("rag_pipeline.generate_structured_answer") as mocked_generate,
        patch("grounding.review_grounding", side_effect=approve_mock_evidence),
    ):
        mocked_retrieve.return_value = (
            ["Testo A", "Testo B", "Testo C"],
            metadatas,
            [0.8, 0.3, 0.2],
        )
        mocked_generate.return_value = GroundedAnswer(
            status=status,
            answer="Risposta simulata per il test delle fonti.",
        )
        response = client.post("/ask", json={"question": QUESTION})

    assert response.status_code == 200
    assert response.json()["sources"] == expected_sources
    context = mocked_generate.call_args.args[1]
    assert context.count("Fonte: giglio_guida_rapida.pdf — pagina 1") == 2
    assert "Fonte: giglio_guida_rapida.pdf — pagina 2" in context


def approve_mock_evidence(_question, passages, _answer):
    _, passage_by_id = number_sentences(passages)
    return GroundingReview(
        assessment="Controllo simulato per isolare il contratto dell'API.",
        verdict="supported",
        support_ids=list(passage_by_id),
        issues=[],
    )


def test_routes_returns_normalized_directions():
    origin = GeocodingResult(
        label="Via Principe di Palagonia, Palermo",
        coordinates=Coordinates(
            longitude=13.335503,
            latitude=38.136149,
        ),
        confidence=0.8,
    )
    destination = GeocodingResult(
        label="Piazza Salerno 1, Palermo",
        coordinates=Coordinates(
            longitude=13.338636,
            latitude=38.154775,
        ),
        confidence=0.8,
    )

    directions = RouteResult(
        distance_meters=3050.0,
        duration_seconds=420.0,
        steps=(
            RouteStep(
                instruction="Avanti su Via Principe di Palagonia",
                distance_meters=81.0,
            ),
            RouteStep(
                instruction="Arrivo a Via Villa Sofia",
                distance_meters=0.0,
            ),
        ),
    )

    route_plan = RoutePlan(
        origin=origin,
        destination=destination,
        directions=directions,
    )

    with patch(
        "api.plan_route",
        return_value=route_plan,
    ) as mocked_plan:
        response = client.post(
            "/routes",
            json={
                "origin": "Via Principe di Palagonia, Palermo",
                "destination": "Presidio Villa Sofia, Palermo",
            },
        )
    mocked_plan.assert_called_once_with(
    "Via Principe di Palagonia, Palermo",
    "Presidio Villa Sofia, Palermo",
    )
    assert response.status_code == 200
    assert response.json() == {
        "origin": {
            "label": "Via Principe di Palagonia, Palermo",
            "longitude": 13.335503,
            "latitude": 38.136149,
        },
        "destination": {
            "label": "Piazza Salerno 1, Palermo",
            "longitude": 13.338636,
            "latitude": 38.154775,
        },
        "distance_km": 3.05,
        "duration_minutes": 7.0,
        "steps": [
            {
                "instruction": "Avanti su Via Principe di Palagonia",
                "distance_meters": 81.0,
            },
            {
                "instruction": "Arrivo a Via Villa Sofia",
                "distance_meters": 0.0,
            },
        ],
    }
