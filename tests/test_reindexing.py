from types import SimpleNamespace

import chromadb
import pytest

from indexing import index_local_documents
from settings import CHROMA_COLLECTION


def fake_embed(*, model, input):
    return SimpleNamespace(embeddings=[[1.0, 0.0] for _ in input])


def seed_collection(client):
    collection = client.get_or_create_collection(CHROMA_COLLECTION)
    collection.upsert(
        ids=[
            "prova_chunk_1",
            "prova_chunk_2",
            "prova_chunk_3",
            "altro_chunk_1",
        ],
        documents=[
            "Vecchia sezione uno.",
            "Vecchia sezione due.",
            "Sezione eliminata dal documento.",
            "Contenuto di un file rimosso.",
        ],
        metadatas=[
            {"source": "prova.txt", "type": "txt"},
            {"source": "prova.txt", "type": "txt"},
            {"source": "prova.txt", "type": "txt"},
            {"source": "altro.txt", "type": "txt"},
        ],
        embeddings=[[1.0, 0.0]] * 4,
    )
    return collection


def write_document(path, *sections):
    body = "\n\n".join(sections)
    path.write_text(
        "Titolo: Documento di prova\nCategoria: test\n\n" + body + "\n",
        encoding="utf-8",
    )


def records_by_id(records):
    return {
        record_id: (document, metadata)
        for record_id, document, metadata in zip(
            records["ids"],
            records["documents"],
            records["metadatas"],
        )
    }


def test_reindexing_updates_current_chunks_and_removes_obsolete_ones(tmp_path):
    documents_directory = tmp_path / "documents"
    documents_directory.mkdir()
    write_document(
        documents_directory / "prova.txt",
        "Nuova sezione uno.",
        "Nuova sezione due.",
    )
    client = chromadb.EphemeralClient()
    collection = seed_collection(client)

    statistics = index_local_documents(
        documents_directory,
        tmp_path / "chroma_db",
        embed_function=fake_embed,
        client=client,
    )

    stored = collection.get(include=["documents"])
    documents_by_id = dict(zip(stored["ids"], stored["documents"]))
    assert set(stored["ids"]) == {"prova_chunk_1", "prova_chunk_2"}
    assert "Nuova sezione uno." in documents_by_id["prova_chunk_1"]
    assert "Nuova sezione due." in documents_by_id["prova_chunk_2"]
    assert statistics["removed_chunks"] == 2


def test_embedding_failure_preserves_existing_collection(tmp_path):
    documents_directory = tmp_path / "documents"
    documents_directory.mkdir()
    write_document(
        documents_directory / "prova.txt",
        "Contenuto che non deve essere salvato.",
    )
    client = chromadb.EphemeralClient()
    collection = seed_collection(client)
    before = collection.get(include=["documents", "metadatas"])

    def failing_embed(**_kwargs):
        raise ConnectionError("Ollama non disponibile")

    with pytest.raises(ConnectionError, match="Ollama non disponibile"):
        index_local_documents(
            documents_directory,
            tmp_path / "chroma_db",
            embed_function=failing_embed,
            client=client,
        )

    after = collection.get(include=["documents", "metadatas"])
    assert records_by_id(after) == records_by_id(before)
