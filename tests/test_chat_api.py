from datetime import datetime, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app
from route_intent import MessageAnalysis, RouteWorkflowState

from route_service import (
    Coordinates,
    GeocodingResult,
    RouteResult,
    RouteStep,
)
from route_workflow import (
    AmbiguousLocationError,
    RoutePlan,
    build_route_chat_result,
)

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
    previous_topic = (
        "Quali sono gli orari di visita in Oncologia al Giglio?"
    )
    previous_messages = [
        message_record(1, "user", previous_topic),
        message_record(
            2,
            "assistant",
            "Le visite sono consentite dalle 13:00 alle 14:00 e dalle 18:30 alle 19:30.",
        ),
    ]
    active_conversation = {
        **conversation_record(),
        "workflow_state": {
            "active_facility_id": "giglio_cefalu",
            "last_information_query": previous_topic,
        },
    }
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
                active_conversation,
                conversation_record("E la sera?"),
            ],
        ),
        patch("api.get_conversation_messages", return_value=previous_messages),
        patch(
            "api.analyze_message",
            return_value=MessageAnalysis(
                intent="information",
                is_follow_up=True,
            ),
        ),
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
    scope = "Fondazione Istituto G. Giglio di Cefalù"
    scoped_question = f"E la sera? (riferito a {scope})"
    scoped_retrieval = f"{previous_topic}\n{scoped_question}"
    answer.assert_called_once_with(
        scoped_question,
        retrieval_query=scoped_retrieval,
    )
    save_exchange.assert_called_once_with(
        12,
        "E la sera?",
        rag_result,
        workflow_state={
            "active_facility_id": "giglio_cefalu",
            "last_information_query": scoped_retrieval,
        },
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
        patch(
            "api.analyze_message",
            return_value=MessageAnalysis(intent="information"),
        ),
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

def test_route_mode_requires_origin_and_destination():
    with patch("api.initialize_chat_schema") as initialize_schema:
        response = client.post(
            "/conversations/12/messages",
            json={
                "question": "Come raggiungo Villa Sofia?",
                "mode": "route",
            },
        )

    assert response.status_code == 422
    initialize_schema.assert_not_called()

def test_route_mode_uses_workflow_and_saves_exchange():
    question = "Come raggiungo Villa Sofia da Via Palagonia?"

    plan = RoutePlan(
        origin=GeocodingResult(
            label="Via Principe di Palagonia, Palermo",
            coordinates=Coordinates(13.335503, 38.136149),
            confidence=0.8,
        ),
        destination=GeocodingResult(
            label="Piazza Salerno 1, Palermo",
            coordinates=Coordinates(13.338636, 38.154775),
            confidence=0.8,
        ),
        directions=RouteResult(
            distance_meters=3050.0,
            duration_seconds=420.0,
            steps=(
                RouteStep(
                    instruction="Prosegui su Via Principe di Palagonia",
                    distance_meters=81.0,
                ),
                RouteStep(
                    instruction="Arrivo a Via Villa Sofia",
                    distance_meters=0.0,
                ),
            ),
        ),
    )
    with patch(
        "route_workflow.generate_route_summary",
        return_value="Ho calcolato il percorso richiesto.",
    ):
        route_result = build_route_chat_result(plan, question)

    user_message = message_record(
        3,
        "user",
        question,
    )
    assistant_message = message_record(
        4,
        "assistant",
        route_result["answer"],
        status="answered",
        is_relevant=True,
        sources=route_result["sources"],
    )

    with (
        patch("api.initialize_chat_schema"),
        patch(
            "api.get_conversation",
            side_effect=[
                conversation_record(),
                conversation_record(question),
            ],
        ),
        patch(
            "api.get_conversation_messages",
            return_value=[],
        ),
        patch(
            "api.plan_route",
            return_value=plan,
        ) as route_planner,
        patch(
            "route_workflow.generate_route_summary",
            return_value="Ho calcolato il percorso richiesto.",
        ),
        patch("api.answer_question") as document_answer,
        patch("api.answer_web_question") as web_answer,
        patch(
            "api.save_chat_exchange",
            return_value=(
                user_message,
                assistant_message,
            ),
        ) as save_exchange,
    ):
        response = client.post(
            "/conversations/12/messages",
            json={
                "question": question,
                "mode": "route",
                "origin": "Via Principe di Palagonia, Palermo",
                "destination": "Presidio Villa Sofia, Palermo",
            },
        )

    assert response.status_code == 200, response.text

    route_planner.assert_called_once_with(
        "Via Principe di Palagonia, Palermo",
        "Presidio Villa Sofia, Palermo",
        prefer_destination_locality=False,
    )
    document_answer.assert_not_called()
    web_answer.assert_not_called()
    save_exchange.assert_called_once_with(
        12,
        question,
        route_result,
        workflow_state={"active_facility_id": "villa_sofia_palermo"},
    )


def test_natural_language_route_is_detected_and_saved():
    question = (
        "Come faccio a raggiungere Villa Sofia dalla mia posizione? "
        "Mi trovo in via Principe di Palagonia."
    )
    intent = MessageAnalysis(
        intent="route",
        origin="via Principe di Palagonia",
        destination="Villa Sofia",
    )
    route_plan = object()
    route_result = {
        "answer": "Percorso calcolato.",
        "status": "answered",
        "is_relevant": True,
        "distances": [],
        "sources": [],
    }
    user_message = message_record(3, "user", question)
    assistant_message = message_record(
        4,
        "assistant",
        route_result["answer"],
        status="answered",
        is_relevant=True,
    )

    with (
        patch("api.initialize_chat_schema"),
        patch(
            "api.get_conversation",
            side_effect=[
                conversation_record(),
                conversation_record(question),
            ],
        ),
        patch("api.get_conversation_messages", return_value=[]),
        patch(
            "api.analyze_message",
            return_value=intent,
        ) as detector,
        patch(
            "api.plan_route",
            return_value=route_plan,
        ) as route_planner,
        patch(
            "api.build_route_chat_result",
            return_value=route_result,
        ),
        patch("api.answer_question") as document_answer,
        patch("api.answer_web_question") as web_answer,
        patch(
            "api.save_chat_exchange",
            return_value=(user_message, assistant_message),
        ) as save_exchange,
    ):
        response = client.post(
            "/conversations/12/messages",
            json={
                "question": question,
                "mode": "documents",
            },
        )

    assert response.status_code == 200, response.text
    detector.assert_called_once_with(
        question,
        route_state=None,
        information_context=None,
    )
    route_planner.assert_called_once_with(
        "via Principe di Palagonia",
        "Villa Sofia",
        prefer_destination_locality=True,
    )
    document_answer.assert_not_called()
    web_answer.assert_not_called()
    save_exchange.assert_called_once_with(
        12,
        question,
        route_result,
        workflow_state={"active_facility_id": "villa_sofia_palermo"},
    )


def test_ambiguous_route_is_saved_as_a_clarification():
    question = "Come raggiungo Villa Sofia da via Roma?"
    intent = MessageAnalysis(
        intent="route",
        origin="via Roma",
        destination="Villa Sofia",
    )
    candidates = [
        GeocodingResult(
            label="Via Roma, Palermo",
            coordinates=Coordinates(13.3, 38.1),
            confidence=1.0,
            locality="Palermo",
        ),
        GeocodingResult(
            label="Via Roma, Monreale",
            coordinates=Coordinates(13.2, 38.0),
            confidence=1.0,
            locality="Monreale",
        ),
    ]
    ambiguity = AmbiguousLocationError("partenza", candidates)
    user_message = message_record(3, "user", question)
    assistant_message = message_record(
        4,
        "assistant",
        "Ho trovato più indirizzi compatibili per il punto di partenza.",
        status="missing_information",
        is_relevant=True,
    )

    with (
        patch("api.initialize_chat_schema"),
        patch(
            "api.get_conversation",
            side_effect=[conversation_record(), conversation_record(question)],
        ),
        patch("api.get_conversation_messages", return_value=[]),
        patch("api.analyze_message", return_value=intent),
        patch("api.plan_route", side_effect=ambiguity),
        patch(
            "api.save_chat_exchange",
            return_value=(user_message, assistant_message),
        ) as save_exchange,
    ):
        response = client.post(
            "/conversations/12/messages",
            json={"question": question, "mode": "documents"},
        )

    assert response.status_code == 200, response.text
    saved_result = save_exchange.call_args.args[2]
    assert saved_result["status"] == "missing_information"
    assert "punto di partenza" in saved_result["answer"]
    assert save_exchange.call_args.kwargs["workflow_state"] == {
        "active_facility_id": "villa_sofia_palermo",
        "route": {
            "origin": "via Roma",
            "destination": "Villa Sofia",
        },
    }


def test_documented_city_route_uses_the_official_corpus():
    question = (
        "Dove si trova il presidio ospedaliero il Giglio, e come lo "
        "raggiungo da Palermo?"
    )
    destination = "Fondazione Istituto G. Giglio di Cefalù"
    intent = MessageAnalysis(
        intent="route",
        origin="Palermo",
        destination=destination,
    )
    rag_result = {
        "answer": "Da Palermo si percorre la A20 verso Messina.",
        "is_relevant": True,
        "sources": ["Ospedale Giglio di Cefalù - come arrivare"],
        "distances": [0.1],
        "status": "answered",
    }
    user_message = message_record(3, "user", question)
    assistant_message = message_record(
        4,
        "assistant",
        rag_result["answer"],
        status="answered",
        is_relevant=True,
    )

    with (
        patch("api.initialize_chat_schema"),
        patch(
            "api.get_conversation",
            side_effect=[conversation_record(), conversation_record(question)],
        ),
        patch("api.get_conversation_messages", return_value=[]),
        patch("api.analyze_message", return_value=intent),
        patch(
            "api.has_documented_general_directions",
            return_value=True,
        ),
        patch("api.answer_question", return_value=rag_result) as answer,
        patch("api.plan_route") as route_planner,
        patch(
            "api.save_chat_exchange",
            return_value=(user_message, assistant_message),
        ),
    ):
        response = client.post(
            "/conversations/12/messages",
            json={"question": question, "mode": "documents"},
        )

    assert response.status_code == 200, response.text
    documented_question = (
        f"Dove si trova {destination} e come si raggiunge in auto da Palermo?"
    )
    answer.assert_called_once_with(
        documented_question,
        retrieval_query=f"{question}\n{documented_question}",
    )
    route_planner.assert_not_called()


def test_persisted_route_state_completes_the_next_message():
    question = "Parto da via Roma 10, Palermo"
    pending_state = {
        "origin": None,
        "destination": "Villa Sofia",
    }
    intent = MessageAnalysis(
        intent="route",
        origin="via Roma 10, Palermo",
        destination="Villa Sofia",
    )
    route_result = {
        "answer": "Percorso calcolato.",
        "status": "answered",
        "is_relevant": True,
        "distances": [],
        "sources": [],
    }
    user_message = message_record(3, "user", question)
    assistant_message = message_record(
        4,
        "assistant",
        route_result["answer"],
        status="answered",
        is_relevant=True,
    )
    active_conversation = {
        **conversation_record(),
        "workflow_state": pending_state,
    }

    with (
        patch("api.initialize_chat_schema"),
        patch(
            "api.get_conversation",
            side_effect=[active_conversation, conversation_record(question)],
        ),
        patch("api.get_conversation_messages", return_value=[]),
        patch(
            "api.analyze_message",
            return_value=intent,
        ) as detector,
        patch(
            "api.answer_route_chat_question",
            return_value=route_result,
        ),
        patch(
            "api.save_chat_exchange",
            return_value=(user_message, assistant_message),
        ) as save_exchange,
    ):
        response = client.post(
            "/conversations/12/messages",
            json={"question": question, "mode": "documents"},
        )

    assert response.status_code == 200, response.text
    detector.assert_called_once_with(
        question,
        route_state=RouteWorkflowState(destination="Villa Sofia"),
        information_context=None,
    )
    assert save_exchange.call_args.kwargs["workflow_state"] == {
        "active_facility_id": "villa_sofia_palermo"
    }


def test_smalltalk_skips_retrieval_and_preserves_active_facility():
    question = "Grazie mille"
    analysis = MessageAnalysis(
        intent="smalltalk",
        smalltalk_kind="thanks",
    )
    active_conversation = {
        **conversation_record(),
        "workflow_state": {"active_facility_id": "giglio_cefalu"},
    }
    user_message = message_record(3, "user", question)
    assistant_message = message_record(
        4,
        "assistant",
        "Prego! Sono qui se hai bisogno.",
        status=None,
        is_relevant=True,
    )

    with (
        patch("api.initialize_chat_schema"),
        patch(
            "api.get_conversation",
            side_effect=[active_conversation, conversation_record(question)],
        ),
        patch("api.get_conversation_messages", return_value=[]),
        patch("api.analyze_message", return_value=analysis),
        patch("api.answer_question") as document_answer,
        patch("api.answer_web_question") as web_answer,
        patch(
            "api.save_chat_exchange",
            return_value=(user_message, assistant_message),
        ) as save_exchange,
    ):
        response = client.post(
            "/conversations/12/messages",
            json={"question": question, "mode": "hybrid"},
        )

    assert response.status_code == 200, response.text
    document_answer.assert_not_called()
    web_answer.assert_not_called()
    assert save_exchange.call_args.kwargs["workflow_state"] == {
        "active_facility_id": "giglio_cefalu"
    }


def test_information_follow_up_is_scoped_to_active_facility():
    question = "Quali sono gli orari di apertura del CUP?"
    analysis = MessageAnalysis(intent="information")
    active_conversation = {
        **conversation_record(),
        "workflow_state": {"active_facility_id": "giglio_cefalu"},
    }
    rag_result = {
        "answer": "Gli orari documentati sono...",
        "is_relevant": True,
        "sources": ["Ospedale Giglio - prenotazioni"],
        "distances": [0.1],
        "status": "answered",
    }
    user_message = message_record(3, "user", question)
    assistant_message = message_record(
        4,
        "assistant",
        rag_result["answer"],
        status="answered",
        is_relevant=True,
    )

    with (
        patch("api.initialize_chat_schema"),
        patch(
            "api.get_conversation",
            side_effect=[active_conversation, conversation_record(question)],
        ),
        patch("api.get_conversation_messages", return_value=[]),
        patch("api.analyze_message", return_value=analysis),
        patch("api.answer_question", return_value=rag_result) as answer,
        patch(
            "api.save_chat_exchange",
            return_value=(user_message, assistant_message),
        ),
    ):
        response = client.post(
            "/conversations/12/messages",
            json={"question": question, "mode": "documents"},
        )

    assert response.status_code == 200, response.text
    scope = "Fondazione Istituto G. Giglio di Cefalù"
    answer.assert_called_once_with(
        f"{question} (riferito a {scope})",
        retrieval_query=f"{question} (riferito a {scope})",
    )
