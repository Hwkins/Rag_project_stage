from unittest.mock import Mock, patch

import pytest

from route_intent import (
    ConversationWorkflowState,
    MessageAnalysis,
    RouteWorkflowState,
    analyze_message,
    build_route_clarification_result,
    build_smalltalk_result,
)


def model_response(content: str) -> Mock:
    response = Mock()
    response.message.content = content
    return response


def test_information_question_is_classified_without_route_slots():
    response = model_response(
        '{"intent":"information","origin":null,'
        '"destination":null,"smalltalk_kind":null}'
    )

    with patch("route_intent.chat", return_value=response):
        analysis = analyze_message("Quali sono gli orari del CUP?")

    assert analysis == MessageAnalysis(intent="information")


def test_smalltalk_produces_a_source_free_reply():
    response = model_response(
        '{"intent":"smalltalk","origin":null,"destination":null,'
        '"smalltalk_kind":"thanks"}'
    )

    with patch("route_intent.chat", return_value=response):
        analysis = analyze_message("Grazie mille")

    result = build_smalltalk_result(analysis)
    assert result["answer"] == "Prego! Sono qui se hai bisogno."
    assert result["status"] is None
    assert result["sources"] == []


def test_known_facility_overrides_incorrect_model_destination():
    response = model_response(
        '{"intent":"route","origin":"Palermo",'
        '"destination":"da Palermo","smalltalk_kind":null}'
    )

    with patch("route_intent.chat", return_value=response):
        analysis = analyze_message(
            "Dove si trova il Giglio e come lo raggiungo da Palermo?"
        )

    assert analysis == MessageAnalysis(
        intent="route",
        origin="Palermo",
        destination="Fondazione Istituto G. Giglio di Cefalù",
    )


def test_pending_destination_is_preserved_when_origin_arrives():
    response = model_response(
        '{"intent":"route","origin":"Via Roma 10, Palermo",'
        '"destination":null,"smalltalk_kind":null}'
    )
    state = RouteWorkflowState(destination="Villa Sofia")

    with patch("route_intent.chat", return_value=response):
        analysis = analyze_message(
            "Parto da via Roma 10, Palermo",
            route_state=state,
        )

    assert analysis == MessageAnalysis(
        intent="route",
        origin="Via Roma 10, Palermo",
        destination="Villa Sofia",
    )


def test_legacy_flat_state_is_migrated_to_nested_route_state():
    state = ConversationWorkflowState.model_validate(
        {"origin": None, "destination": "Villa Sofia"}
    )

    assert state.route == RouteWorkflowState(destination="Villa Sofia")


def test_missing_origin_produces_a_specific_clarification():
    result = build_route_clarification_result(
        MessageAnalysis(
            intent="route",
            destination="Villa Sofia",
        )
    )

    assert result["status"] == "missing_information"
    assert "Da dove vuoi partire?" in result["answer"]


@pytest.mark.parametrize(
    ("raw_origin", "expected"),
    [
        ("Da Palermo", "Palermo"),
        ("partendo da Cefalù", "Cefalù"),
        ("Mi trovo in via Roma 10", "via Roma 10"),
        ("in piazza Politeama", "piazza Politeama"),
        ("Alessandria", "Alessandria"),
    ],
)
def test_origin_prefixes_are_normalized_generically(raw_origin, expected):
    analysis = MessageAnalysis(
        intent="route",
        origin=raw_origin,
        destination="Villa Sofia",
    )
    assert analysis.origin == expected


@pytest.mark.parametrize(
    ("raw_destination", "expected"),
    [
        ("verso Villa Sofia", "Villa Sofia"),
        ("al CTO", "CTO"),
        ("all'ospedale Cervello", "ospedale Cervello"),
        ("Alessandria", "Alessandria"),
    ],
)
def test_destination_prefixes_are_normalized_generically(
    raw_destination,
    expected,
):
    analysis = MessageAnalysis(
        intent="route",
        origin="Palermo",
        destination=raw_destination,
    )
    assert analysis.destination == expected
