from pathlib import Path
from pypdf import PdfReader


def load_pdf_pages(file_path):
    """Estrae il testo del PDF mantenendo il numero di ogni pagina."""
    file_path = Path(file_path)
    reader = PdfReader(file_path)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            print(
                f"Attenzione: {file_path.name}, pagina {page_number}: "
                "nessun testo estraibile."
            )
            continue

        pages.append(
            {
                "text": text,
                "source": file_path.name,
                "page": page_number,
            }
        )

    if not pages:
        raise ValueError(
            f"Nessun testo estraibile da {file_path.name}. "
            "Il PDF potrebbe richiedere OCR."
        )

    return pages


def chunk_pdf_pages(pages, chunk_size=180, overlap=30):
    """Divide ogni pagina in blocchi, conservando fonte e pagina."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError(
            "chunk_size deve essere positivo e overlap compreso tra 0 e chunk_size escluso."
        )

    chunks = []

    for page in pages:
        words = page["text"].split()
        start = 0
        chunk_number = 1

        while start < len(words):
            end = min(start + chunk_size, len(words))
            text = " ".join(words[start:end])

            chunks.append(
                {
                    "text": text,
                    "source": page["source"],
                    "page": page["page"],
                    "chunk": chunk_number,
                }
            )

            if end == len(words):
                break

            start = end - overlap
            chunk_number += 1

    return chunks

def main():
    documents_directory = Path(__file__).resolve().parent / "documents"
    pdf_files = sorted(documents_directory.glob("*.pdf"))

    if not pdf_files:
        print("Inserisci un file PDF nella cartella documents.")
        return

    for file_path in pdf_files:
        print(f"\n--- {file_path.name} ---")

        pages = load_pdf_pages(file_path)
        chunks = chunk_pdf_pages(pages)

        print(f"Pagine con testo: {len(pages)}")
        print(f"Chunk creati: {len(chunks)}")

        for chunk in chunks:
            print(
                f"\nFonte: {chunk['source']} | "
                f"Pagina: {chunk['page']} | "
                f"Chunk: {chunk['chunk']}"
            )
            print(chunk["text"])


if __name__ == "__main__":
    main()
