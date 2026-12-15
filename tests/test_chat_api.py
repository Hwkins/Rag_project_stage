from datetime import datetime, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app


client = TestClient(app)
NOW = datetime(2026, 11, 30, tzinfo=timezone.utc)


def conversation_record(title="Nuova conversazione"):
    return {
        "id": 12,
        "title": title,
        "created_at": NOW,
        "updated_at": NOW,
    }


def message_record(message_id, role, content, **extra):
    return {
        "id": message_id,
        "conversation_id": 12,
        "role": role,
        "content": content,
        "status": extra.get("status"),
        "is_relevant": extra.get("is_relevant"),
        "best_distance": extra.get("best_distance"),
        "created_at": NOW,
        "sources": extra.get("sources", []),
    }


def test_create_conversation():
    with (
        patch("api.initialize_chat_schema") as initialize_schema,
        patch("api.create_conversation", return_value=conversation_record()),
    ):
        response = client.post("/conversations")

    assert response.status_code == 201
    assert response.json()["id"] == 12
    assert response.json()["message_count"] == 0
    initialize_schema.assert_called_once_with()


def test_unknown_conversation_returns_404_without_running_rag():
    with (
        patch("api.initialize_chat_schema"),
        patch("api.get_conversation", return_value=None),
        patch("api.answer_question") as answer,
    ):
        response = client.post(
            "/conversations/999/messages",
            json={"question": "Dove si trova il CUP del Giglio?"},
        )

    assert response.status_code == 404
    answer.assert_not_called()


def test_chat_uses_previous_questions_for_retrieval_and_saves_exchange():
    previous_messages = [
        message_record(1, "user", "Quali sono gli orari di visita in Oncologia al Giglio?"),
        message_record(
            2,
            "assistant",
            "Le visite sono consentite dalle 13:00 alle 14:00 e dalle 18:30 alle 19:30.",
        ),
    ]
    rag_result = {
        "answer": "La fascia serale è dalle 18:30 alle 19:30.",
        "is_relevant": True,
        "sources": ["Ospedale Giglio di Cefalù - orari di visita ai degenti"],
        "distances": [0.23],
        "status": "answered",
    }
    user_message = message_record(3, "user", "E la sera?")
    assistant_message = message_record(
        4,
        "assistant",
        rag_result["answer"],
        status="answered",
        is_relevant=True,
        best_distance=0.23,
        sources=[{
            "label": "Ospedale Giglio di Cefalù - orari di visita ai degenti",
            "url": None,
            "type": "document",
        }],
    )

    with (
        patch("api.initialize_chat_schema"),
        patch(
            "api.get_conversation",
            side_effect=[
                conversation_record(),
                conversation_record("E la sera?"),
            ],
        ),
        patch("api.get_conversation_messages", return_value=previous_messages),
        patch("api.answer_question", return_value=rag_result) as answer,
        patch(
            "api.save_chat_exchange",
            return_value=(user_message, assistant_message),
        ) as save_exchange,
    ):
        response = client.post(
            "/conversations/12/messages",
            json={"question": "E la sera?"},
        )

    assert response.status_code == 200, response.text
    answer.assert_called_once_with(
        "E la sera?",
        retrieval_query=(
            "Quali sono gli orari di visita in Oncologia al Giglio?\nE la sera?"
        ),
    )
    save_exchange.assert_called_once_with(
        12,
        "E la sera?",
        rag_result,
    )
    assert response.json()["assistant_message"]["sources"] == [{
        "label": "Ospedale Giglio di Cefalù - orari di visita ai degenti",
        "url": None,
        "type": "document",
    }]


def test_hybrid_mode_uses_web_and_documents():
    rag_result = {
        "answer": "Risposta ibrida.",
        "is_relevant": True,
        "sources": [{
            "label": "Fonte web",
            "url": "https://example.com/source",
            "type": "web",
        }],
        "distances": [0.4],
        "status": "answered",
    }
    user_message = message_record(3, "user", "Quali sono le novità?")
    assistant_message = message_record(
        4,
        "assistant",
        "Risposta ibrida.",
        status="answered",
        is_relevant=True,
        best_distance=0.4,
        sources=rag_result["sources"],
    )

    with (
        patch("api.initialize_chat_schema"),
        patch(
            "api.get_conversation",
            side_effect=[conversation_record(), conversation_record("Quali sono le novità?")],
        ),
        patch("api.get_conversation_messages", return_value=[]),
        patch("api.answer_question") as document_answer,
        patch("api.answer_web_question", return_value=rag_result) as web_answer,
        patch(
            "api.save_chat_exchange",
            return_value=(user_message, assistant_message),
        ),
    ):
        response = client.post(
            "/conversations/12/messages",
            json={"question": "Quali sono le novità?", "mode": "hybrid"},
        )

    assert response.status_code == 200, response.text
    document_answer.assert_not_called()
    web_answer.assert_called_once_with(
        "Quali sono le novità?",
        retrieval_query="Quali sono le novità?",
        include_documents=True,
    )
    assert response.json()["assistant_message"]["sources"][0]["url"] == (
        "https://example.com/source"
    )

def test_archive_conversation():
    with (
        patch("api.initialize_chat_schema"),
        patch("api.archive_conversation", return_value=True) as mocked_archive,
    ):
        response = client.post("/conversations/42/archive")

    assert response.status_code == 204
    assert response.content == b""
    mocked_archive.assert_called_once_with(42)


def test_archive_unknown_conversation_returns_404():
    with (
        patch("api.initialize_chat_schema"),
        patch("api.archive_conversation", return_value=False) as mocked_archive,
    ):
        response = client.post("/conversations/999/archive")

    assert response.status_code == 404
    assert response.json() == {"detail": "Conversazione non trovata."}
    mocked_archive.assert_called_once_with(999)