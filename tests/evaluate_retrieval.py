"""Valutazione manuale del retrieval sul corpus ospedaliero reale."""

import chromadb
from ollama import embed

from rag_pipeline import retrieve_hybrid_chunks
from settings import CHROMA_COLLECTION, CHROMA_DIRECTORY, EMBEDDING_MODEL


# Alias mantenuti per rendere riutilizzabile il dataset da evaluate_generation.
COLLECTION_NAME = CHROMA_COLLECTION
DATABASE_DIRECTORY = CHROMA_DIRECTORY
MAX_RELEVANCE_DISTANCE = 1.1

test_cases = [
    {
        "question": "Qual è l'indirizzo del Presidio CTO?",
        "expected_title": "Presidio CTO - orientamento e servizi verificati",
        "expected_status": "answered",
    },
    {
        "question": "Dove si trova il Presidio Vincenzo Cervello?",
        "expected_title": (
            "Presidio Vincenzo Cervello - orientamento e servizi verificati"
        ),
        "expected_status": "answered",
    },
    {
        "question": "Quali sono gli orari di visita in Oncologia al Giglio?",
        "expected_title": (
            "Ospedale Giglio di Cefalù - orari di visita ai degenti"
        ),
        "expected_status": "answered",
    },
    {
        "question": "Qual è il numero del CUP telefonico del Giglio?",
        "expected_title": (
            "Ospedale Giglio di Cefalù - prenotazioni CUP, accettazione e ticket"
        ),
        "expected_status": "answered",
    },
    {
        "question": "Quanti posti auto ha il parcheggio del Giglio?",
        "expected_title": "Ospedale Giglio di Cefalù - parcheggi",
        "expected_status": "answered",
        "unsupported_phrases": ["parcheggio custodito", "videosorveglianza"],
    },
    {
        "question": "Come si raggiunge il Giglio in auto da Palermo?",
        "expected_title": "Ospedale Giglio di Cefalù - come arrivare",
        "expected_status": "answered",
    },
    {
        "question": "Come posso richiedere la cartella clinica al Giglio?",
        "expected_title": (
            "Ospedale Giglio di Cefalù - cartelle cliniche, referti e URP"
        ),
        "expected_status": "answered",
    },
    {
        "question": "In quale stanza si trova il CUP del Giglio?",
        "expected_title": (
            "Ospedale Giglio di Cefalù - prenotazioni CUP, accettazione e ticket"
        ),
        "expected_status": "missing_information",
    },
    {
        "question": "A quale piano si trova Cardiologia al Giglio?",
        "expected_title": (
            "Ospedale Giglio di Cefalù - reparti, servizi e ambulatori"
        ),
        "expected_titles": {
            "Ospedale Giglio di Cefalù - reparti, servizi e ambulatori",
            "giglio_guida_rapida",
        },
        "expected_status": "missing_information",
    },
    {
        "question": "Quali sono gli orari di visita del CTO?",
        "expected_title": "Presidio CTO - orientamento e servizi verificati",
        "expected_status": "missing_information",
    },
    {
        "question": "Qual è la capitale della Francia?",
        "expected_title": None,
        "expected_status": "not_relevant",
    },
    {
        "question": "Come posso cambiare uno pneumatico?",
        "expected_title": None,
        "expected_status": "not_relevant",
    },
    {
        "question": "Quale terapia devo seguire per il mal di testa?",
        "expected_title": None,
        "expected_status": "not_relevant",
    },
]


def main():
    client = chromadb.PersistentClient(path=str(DATABASE_DIRECTORY))
    collection = client.get_collection(name=COLLECTION_NAME)
    candidate_count = collection.count()
    if candidate_count == 0:
        raise RuntimeError("La raccolta è vuota. Esegui prima indexing.py.")

    questions = [case["question"] for case in test_cases]
    embedding_response = embed(model=EMBEDDING_MODEL, input=questions)
    results = collection.query(
        query_embeddings=embedding_response.embeddings,
        n_results=candidate_count,
        include=["metadatas", "distances"],
    )

    threshold_correct = 0
    vector_correct = 0
    hybrid_correct = 0
    positive_cases = 0

    for index, case in enumerate(test_cases):
        question = case["question"]
        expected_title = case["expected_title"]
        expected_titles = case.get("expected_titles", {expected_title})
        vector_ids = results["ids"][index]
        metadatas = results["metadatas"][index]
        best_distance = results["distances"][index][0]
        titles_by_id = dict(
            zip(vector_ids, [metadata["title"] for metadata in metadatas])
        )
        vector_title = titles_by_id[vector_ids[0]]
        filtered_title = (
            vector_title if best_distance <= MAX_RELEVANCE_DISTANCE else None
        )
        threshold_ok = filtered_title in expected_titles
        threshold_correct += int(threshold_ok)

        _, hybrid_metadatas, _ = retrieve_hybrid_chunks(question)
        hybrid_title = hybrid_metadatas[0]["title"]

        print(f"\nDomanda: {question}")
        print(f"Atteso: {expected_title or 'Nessun risultato'}")
        print(f"Vettoriale con soglia: {filtered_title or 'Nessun risultato'}")
        print(f"Distanza migliore: {best_distance:.4f}")
        print(f"Esito con soglia: {'OK' if threshold_ok else 'ERRORE'}")
        print(
            "Primo candidato senza soglia — "
            f"vettoriale: {vector_title} | ibrido: {hybrid_title}"
        )

        if expected_title is not None:
            positive_cases += 1
            vector_correct += int(vector_title in expected_titles)
            hybrid_correct += int(hybrid_title in expected_titles)
        else:
            print("Il rifiuto viene valutato nella fase di generazione.")

    print("\n--- Riepilogo ---")
    print(
        f"Vettoriale con soglia {MAX_RELEVANCE_DISTANCE}: "
        f"{threshold_correct}/{len(test_cases)}"
    )
    print(
        "Fonte corretta al primo posto — "
        f"vettoriale: {vector_correct}/{positive_cases}"
    )
    print(
        "Fonte corretta al primo posto — "
        f"ibrido: {hybrid_correct}/{positive_cases}"
    )


if __name__ == "__main__":
    main()
