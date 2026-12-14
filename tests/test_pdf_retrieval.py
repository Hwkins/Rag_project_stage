import chromadb
import pytest
from ollama import embed

from settings import CHROMA_COLLECTION, CHROMA_DIRECTORY, EMBEDDING_MODEL


@pytest.mark.integration
def test_pdf_retrieval_with_ollama():
    """Verifica end-to-end il recupero del PDF ospedaliero indicizzato."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIRECTORY))
    collection = client.get_collection(CHROMA_COLLECTION)
    question = "Qual è il numero del centralino dell'Ospedale Giglio di Cefalù?"

    embedding_response = embed(
        model=EMBEDDING_MODEL,
        input=question,
    )
    results = collection.query(
        query_embeddings=embedding_response.embeddings,
        n_results=1,
        where={"type": "pdf"},
        include=["documents", "metadatas", "distances"],
    )

    assert results["ids"][0], "Nessun chunk PDF trovato."

    document = results["documents"][0][0]
    metadata = results["metadatas"][0][0]

    assert metadata["source"] == "giglio_guida_rapida.pdf"
    assert metadata["page"] == 1
    assert "0921 920111" in document
