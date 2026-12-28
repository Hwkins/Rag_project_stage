from pathlib import Path

import pytest

from indexing import parse_text_document
from mock_service_scope import load_catalog, mock_review_indices


def metadata(source, chunk):
    return {"source": source, "chunk": chunk}


@pytest.mark.parametrize(("question", "passages", "expected"), [
    (
        "Dove chiedo il rimborso del ticket?",
        [metadata("mock_aurora_ticket.txt", 1), metadata("mock_aurora_ticket.txt", 6)],
        [1],
    ),
    (
        "Posso pagare in contanti al totem?",
        [metadata("mock_aurora_ticket.txt", 2), metadata("mock_aurora_ticket.txt", 1)],
        [0],
    ),
    (
        "È aperto il CUP mercoledì?",
        [metadata("mock_aurora_cup.txt", 1), metadata("mock_aurora_amministrazione.txt", 1)],
        [0],
    ),
    (
        "Quali orari hanno CUP e URP?",
        [metadata("mock_aurora_cup.txt", 1), metadata("mock_aurora_amministrazione.txt", 1)],
        [0, 1],
    ),
    (
        "Quali orari hanno CUP e URP?",
        [metadata("mock_aurora_cup.txt", 1), metadata("mock_aurora_ticket.txt", 1)],
        None,
    ),
    (
        "Dove chiedo il rimborso?",
        [metadata("mock_aurora_ticket.txt", 6), metadata("sconosciuto.txt", 1)],
        None,
    ),
    (
        "Quanto costa il parcheggio?",
        [metadata("mock_aurora_cup.txt", 1), metadata("mock_aurora_ticket.txt", 1)],
        None,
    ),
])
def test_mock_review_scope(question, passages, expected):
    assert mock_review_indices(question, passages) == expected


def test_catalog_covers_each_mock_chunk():
    demo = Path(__file__).resolve().parents[1] / "documents" / "demo"
    catalog = load_catalog()
    files = {path.name: path for path in demo.glob("*.txt")}
    assert files.keys() == catalog["documents"].keys()
    for name, tags in catalog["documents"].items():
        assert len(tags) == len(parse_text_document(files[name]))
        assert all(services and set(services) <= catalog["aliases"].keys() for services in tags)
