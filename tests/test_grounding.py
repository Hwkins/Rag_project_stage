from unittest.mock import Mock, patch

import pytest

from grounding import (
    GroundingIssue,
    GroundingReview,
    number_sentences,
    revision_notes,
    verified_answer,
)
from rag_schemas import GroundedAnswer


@pytest.mark.parametrize("kind", ["contradiction", "omission"])
def test_revises_then_checks_the_new_answer(kind):
    passage = "Lo sportello X è aperto dalle 10:00 alle 12:00."
    other_passage = "Lo sportello Y è aperto dalle 14:00 alle 16:00."
    passages = [other_passage, passage]
    context = "\n\n".join(passages)
    detail = "ora di apertura" if kind == "omission" else "Fino alle 12:00."
    corrected = GroundedAnswer(status="answered", answer="Dalle 10:00 alle 12:00.")
    generate = Mock(side_effect=[
        GroundedAnswer(status="answered", answer="Fino alle 12:00."),
        corrected,
    ])
    with patch("grounding.review_grounding", side_effect=[
        GroundingReview(assessment="Manca una verifica.", verdict="unsupported", support_ids=[99], issues=[
            GroundingIssue(kind=kind, detail=detail, sentence_ids=[2]),
        ]),
        GroundingReview(assessment="Orario completo.", verdict="supported", support_ids=[2], issues=[]),
    ]) as review:
        result, indices = verified_answer("Qual è l'orario?", context, passages, generate)

    assert (result, indices) == (corrected, [1])
    assert review.call_count == 2
    assert generate.call_args.args == ("Qual è l'orario?", passage)
    assert detail in generate.call_args.kwargs["revision"]
    review.assert_called_with("Qual è l'orario?", passages, corrected)


@pytest.mark.parametrize("support_ids", [[], [0], [2]])
def test_never_returns_answer_approved_with_missing_or_invalid_evidence(support_ids):
    passage = "Piano 2."
    generate = Mock(return_value=GroundedAnswer(status="answered", answer="Al piano 5."))
    review = GroundingReview(assessment="Controllo simulato.", verdict="supported", support_ids=support_ids, issues=[])
    with patch("grounding.review_grounding", return_value=review):
        answer, indices = verified_answer("A quale piano?", passage, [passage], generate)

    assert answer.status == "missing_information"
    assert "piano 5" not in answer.answer
    assert indices == []
    assert generate.call_count == 1


def test_sentence_ids_identify_content_without_counting_source_headers():
    groups, locations = number_sentences([
        "Fonte: Edificio A\nContenuto: È al piano terra. È chiuso nei festivi.",
        "Fonte: Edificio B\nContenuto: Si accede dall'ingresso laterale.",
    ])

    assert groups[0]["frasi"] == {
        1: "È al piano terra.", 2: "È chiuso nei festivi."
    }
    assert locations == {1: 0, 2: 0, 3: 1}


def test_does_not_pass_an_unfounded_objection_as_a_revision_instruction():
    issue = GroundingIssue(
        kind="contradiction",
        detail="Al piano 5.",
        sentence_ids=[1],
    )

    assert revision_notes([issue], "Al piano terra.", {1: 0}) == ""


def test_times_must_appear_in_the_numbered_evidence_or_the_question():
    passages = ["Il banco A è aperto dalle 8:00.", "Il banco B apre alle 15:00."]
    wrong = GroundedAnswer(status="answered", answer="Alle 15:00.")
    corrected = GroundedAnswer(status="answered", answer="Alle 08:00.")
    generate = Mock(side_effect=[wrong, corrected])
    review = GroundingReview(
        assessment="Controllo simulato.", verdict="supported", support_ids=[1], issues=[]
    )
    with patch("grounding.review_grounding", return_value=review):
        result, indices = verified_answer("Quando apre il banco A?", "\n".join(passages), passages, generate)
    assert (result, indices) == (corrected, [0])
    assert generate.call_count == 2


def test_scoped_review_keeps_generation_context_and_original_source_indices():
    passages = ["Il banco A è aperto il lunedì.", "Il banco B apre il martedì."]
    context = "\n\n".join(passages)
    draft = GroundedAnswer(status="answered", answer="Il banco B apre il martedì.")
    generate = Mock(return_value=draft)
    review = GroundingReview(
        assessment="La bozza è supportata.", verdict="supported", support_ids=[1], issues=[]
    )
    with patch("grounding.review_grounding", return_value=review) as check:
        result, indices = verified_answer(
            "Quando apre il banco B?", context, passages, generate, review_indices=[1]
        )

    generate.assert_called_once_with("Quando apre il banco B?", context)
    check.assert_called_once_with("Quando apre il banco B?", [passages[1]], draft)
    assert (result, indices) == (draft, [1])
