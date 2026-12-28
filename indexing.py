"""Indicizzazione idempotente dei documenti TXT e PDF locali."""

from pathlib import Path

import chromadb
from ollama import embed

from pdf_loader import chunk_pdf_pages, load_pdf_pages
from settings import (
    CHROMA_COLLECTION,
    CHROMA_DIRECTORY,
    DOCUMENTS_DIRECTORY,
    EMBEDDING_MODEL,
)

CHUNK_FIELDS = {"Servizio": "service", "Canale": "channel"}


def parse_section(section):
    """Separa i campi editoriali iniziali dal testo da indicizzare."""
    lines = section.splitlines(keepends=True)
    metadata = {}
    for index, line in enumerate(lines):
        label, separator, value = line.partition(":")
        if not separator or label not in CHUNK_FIELDS:
            return "".join(lines[index:]), metadata
        if not value.strip():
            raise ValueError(f"Metadato di sezione vuoto: {label}.")
        metadata[CHUNK_FIELDS[label]] = value.strip()
    raise ValueError("Il blocco contiene metadati ma nessun testo.")


def parse_text_document(file_path):
    """Converte un documento TXT nel formato del progetto in chunk indicizzabili."""
    content = file_path.read_text(encoding="utf-8").strip()
    paragraphs = [
        paragraph.strip()
        for paragraph in content.split("\n\n")
        if paragraph.strip()
    ]
    if len(paragraphs) < 2:
        raise ValueError(
            f"Il file {file_path.name} non contiene sezioni sufficienti."
        )

    header_lines = paragraphs[0].splitlines()
    if len(header_lines) < 2:
        raise ValueError(
            f"Il file {file_path.name} non contiene titolo e categoria."
        )
    if not header_lines[0].startswith("Titolo:"):
        raise ValueError(f"Nel file {file_path.name} manca il titolo.")
    if not header_lines[1].startswith("Categoria:"):
        raise ValueError(f"Nel file {file_path.name} manca la categoria.")

    title = header_lines[0].partition(":")[2].strip()
    category = header_lines[1].partition(":")[2].strip().lower()
    if not title or not category:
        raise ValueError(
            f"Titolo e categoria di {file_path.name} non possono essere vuoti."
        )

    facility = next(
        (line.removeprefix("Presidio:").strip()
         for line in header_lines[2:] if line.startswith("Presidio:")),
        "",
    )
    chunks = []
    for chunk_number, section in enumerate(paragraphs[1:], start=1):
        body, section_metadata = parse_section(section)
        metadata = {
            "title": title,
            "category": category,
            "source": file_path.name,
            "type": "txt",
            "chunk": chunk_number,
            **section_metadata,
        }
        if facility:
            metadata["facility_id"] = facility
        chunks.append({
            "id": f"{file_path.stem}_chunk_{chunk_number}",
            "text": f"Titolo: {title}\nCategoria: {category}\n\n{body}",
            "metadata": metadata,
        })
    return chunks


def parse_pdf_document(file_path):
    """Converte un PDF in chunk che conservano file e pagina di provenienza."""
    chunks = []
    for pdf_chunk in chunk_pdf_pages(load_pdf_pages(file_path)):
        chunks.append(
            {
                "id": (
                    f"pdf::{file_path.name}::page::{pdf_chunk['page']}::"
                    f"chunk::{pdf_chunk['chunk']}"
                ),
                "text": pdf_chunk["text"],
                "metadata": {
                    "title": file_path.stem,
                    "source": pdf_chunk["source"],
                    "page": pdf_chunk["page"],
                    "chunk": pdf_chunk["chunk"],
                    "type": "pdf",
                },
            }
        )
    return chunks


def collect_local_chunks(documents_directory):
    """Legge in ordine stabile tutti i documenti locali supportati."""
    documents_directory = Path(documents_directory)
    text_files = sorted(documents_directory.glob("*.txt"))
    pdf_files = sorted(documents_directory.glob("*.pdf"))
    if not text_files and not pdf_files:
        raise RuntimeError(
            "Nessun file .txt o .pdf trovato nella cartella documents."
        )

    chunks = []
    for file_path in text_files:
        chunks.extend(parse_text_document(file_path))
    for file_path in pdf_files:
        chunks.extend(parse_pdf_document(file_path))

    return chunks, len(text_files), len(pdf_files)


def index_local_documents(
    documents_directory=DOCUMENTS_DIRECTORY,
    database_directory=CHROMA_DIRECTORY,
    *,
    embed_function=embed,
    client=None,
):
    """Sincronizza i documenti locali con Chroma e restituisce le statistiche."""
    chunks, text_file_count, pdf_file_count = collect_local_chunks(
        documents_directory
    )

    # Gli embedding vengono calcolati prima di modificare Chroma: se Ollama
    # fallisce, la raccolta precedente rimane intatta.
    embedding_response = embed_function(
        model=EMBEDDING_MODEL,
        input=[chunk["text"] for chunk in chunks],
    )
    chroma_client = client or chromadb.PersistentClient(
        path=str(database_directory)
    )
    collection = chroma_client.get_or_create_collection(
        name=CHROMA_COLLECTION
    )
    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[chunk["metadata"] for chunk in chunks],
        embeddings=embedding_response.embeddings,
    )

    current_ids = {chunk["id"] for chunk in chunks}
    stored = collection.get(include=["metadatas"])
    obsolete_ids = [
        stored_id
        for stored_id, metadata in zip(stored["ids"], stored["metadatas"])
        if metadata.get("type") in {"txt", "pdf"}
        and stored_id not in current_ids
    ]
    if obsolete_ids:
        collection.delete(ids=sorted(obsolete_ids))

    return {
        "text_files": text_file_count,
        "pdf_files": pdf_file_count,
        "created_chunks": len(chunks),
        "collection_chunks": collection.count(),
        "removed_chunks": len(obsolete_ids),
    }


def main():
    statistics = index_local_documents()
    print("Indicizzazione completata.")
    print(f"File TXT elaborati: {statistics['text_files']}")
    print(f"File PDF elaborati: {statistics['pdf_files']}")
    print(f"Chunk creati: {statistics['created_chunks']}")
    print(f"Chunk nella raccolta: {statistics['collection_chunks']}")
    print(f"Chunk superati eliminati: {statistics['removed_chunks']}")


if __name__ == "__main__":
    main()
