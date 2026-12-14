"""Valutazione manuale della generazione sul corpus ospedaliero reale."""

from pydantic import ValidationError

from rag_pipeline import (
    build_context,
    generate_structured_answer,
    retrieve_hybrid_chunks,
)
from tests.evaluate_retrieval import test_cases


def main():
    valid_responses = 0
    invalid_responses = 0
    correct_statuses = 0

    for case in test_cases:
        question = case["question"]
        documents, metadatas, _ = retrieve_hybrid_chunks(question)
        context = build_context(documents, metadatas)

        print(f"\nDomanda: {question}", flush=True)
        print(f"Contesto:\n{context}", flush=True)
        try:
            result = generate_structured_answer(question, context)
        except ValidationError as error:
            invalid_responses += 1
            print("Esito: RISPOSTA NON VALIDA", flush=True)
            print(str(error), flush=True)
            continue

        valid_responses += 1
        expected_status = case["expected_status"]
        status_matches = result.status == expected_status
        correct_statuses += int(status_matches)

        print(f"Stato: {result.status}", flush=True)
        print(f"Risposta: {result.answer}", flush=True)
        print(f"Stato atteso: {expected_status}", flush=True)
        print(
            f"Classificazione: {'CORRETTA' if status_matches else 'ERRATA'}",
            flush=True,
        )

        unsupported_phrases = case.get("unsupported_phrases", [])
        normalized_answer = " ".join(result.answer.casefold().split())
        found_phrases = [
            phrase
            for phrase in unsupported_phrases
            if " ".join(phrase.casefold().split()) in normalized_answer
        ]
        if found_phrases:
            print(
                "Contenuto: aggiunte non supportate rilevate: "
                + ", ".join(found_phrases),
                flush=True,
            )

    print("\n--- Riepilogo della validazione ---")
    print(
        f"Risposte valide secondo lo schema: "
        f"{valid_responses}/{len(test_cases)}"
    )
    print(f"Risposte non valide: {invalid_responses}/{len(test_cases)}")
    print(
        f"Risposte valide con stato corretto: "
        f"{correct_statuses}/{len(test_cases)}"
    )
    print(f"Risposte valide con stato errato: {valid_responses - correct_statuses}")


if __name__ == "__main__":
    main()
