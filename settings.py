"""Configurazione condivisa dell'applicazione.

Le costanti tecniche vivono in un solo modulo per evitare che indicizzazione,
retrieval e test usino accidentalmente modelli o raccolte differenti.
"""

from os import getenv
from pathlib import Path


PROJECT_DIRECTORY = Path(__file__).resolve().parent
DOCUMENTS_DIRECTORY = PROJECT_DIRECTORY / "documents"
CHROMA_DIRECTORY = PROJECT_DIRECTORY / "chroma_db"
MOCK_CORPUS = getenv("RAG_CORPUS") == "mock"
MOCK_ANSWER_PREFIX = "[mock] Dati dimostrativi, non operativi."

if MOCK_CORPUS:
    DOCUMENTS_DIRECTORY = DOCUMENTS_DIRECTORY / "demo"
    CHROMA_DIRECTORY = CHROMA_DIRECTORY / "mock"

CHROMA_COLLECTION = "presidi_sanitari_chunks"
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
GENERATION_MODEL = "qwen3:4b-instruct"

RETRIEVAL_RESULT_LIMIT = 2
QUESTION_MIN_LENGTH = 3
QUESTION_MAX_LENGTH = 500
