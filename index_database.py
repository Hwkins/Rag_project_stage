import chromadb
from ollama import embed

from database import load_documents
from settings import CHROMA_COLLECTION, CHROMA_DIRECTORY, EMBEDDING_MODEL


def build_document_chunks(document, chunk_size=180, overlap=30):
    """Divide il contenuto di un record in un chunk con ID e metadati."""

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError(
            "chunk_size deve essere positivo e overlap compreso "
            "tra 0 e chunk_size escluso."
        )

    words = document["content"].split()

    if not words:
        raise ValueError(
            f"Il documento {document['id']} non contiene testo utilizzabile."
        )

    chunks = []
    start = 0
    chunk_number = 1

    while start < len(words):
        end = min(start + chunk_size, len(words))
        text = " ".join(words[start:end])

        chunks.append({
            "id": f"postgresql::documents::{document['id']}::chunk::{chunk_number}",
            "text": text,
            "metadata": {
                "document_id": document["id"],
                "title": document["title"],
                "source": f"postgresql:documents:{document['id']}",
                "type": "postgresql",
                "chunk": chunk_number,
                "updated_at": document["updated_at"].isoformat(),
            },
        })

        if end == len(words):
            break

        start = end - overlap
        chunk_number += 1

    return chunks


def main():
    documents = load_documents()
    all_chunks = []

    for document in documents:
        all_chunks.extend(
            build_document_chunks(document)
        )
    if not all_chunks:
        print("Nessun documento da indicizzare.")
        return

    print(f"Documenti letti: {len(documents)}")
    print(f"Chunk preparati: {len(all_chunks)}")

    texts = [chunk["text"] for chunk in all_chunks]

    embedding_response = embed(
        model=EMBEDDING_MODEL,
        input=texts,
    )  

    client = chromadb.PersistentClient(path=str(CHROMA_DIRECTORY))

    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION
    )

    collection.upsert(
        ids=[chunk["id"] for chunk in all_chunks],
        documents=texts,
        metadatas=[chunk["metadata"] for chunk in all_chunks],
        embeddings=embedding_response.embeddings,
    ) 

    current_ids = {chunk["id"] for chunk in all_chunks}
    stored = collection.get(
        where={"type": "postgresql"},
        include=[],
    )
    obsolete_ids = sorted(set(stored["ids"]) - current_ids)

    if obsolete_ids:
        collection.delete(ids=obsolete_ids)

    print("Indicizzazione da PostgreSQL completata.")
    print(f"Raccolta: {CHROMA_COLLECTION}")
    print(f"Chunk presenti nella raccolta: {collection.count()}")
    print(f"Documenti letti da PostgreSQL: {len(documents)}")

    print(f"Chunk PostgreSQL superati eliminati: {len(obsolete_ids)}")


if __name__ == "__main__":
    main()
