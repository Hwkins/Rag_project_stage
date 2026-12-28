from grounding import verified_answer
from rag_pipeline import (
    NoChunksFoundError,
    document_passages,
    generate_structured_answer,
    get_unique_source_titles,
    retrieve_hybrid_chunks,
)
from settings import MOCK_CORPUS
from web_search import build_web_context, search_web


def answer_web_question(question, retrieval_query=None, include_documents=False):
    """Genera una risposta usando il web e, opzionalmente, i documenti locali."""
    query = retrieval_query or question
    web_results = search_web(query)
    documents = []
    metadatas = []
    distances = []

    # La modalità ibrida web non deve mescolare le fonti pubbliche con il mock.
    if include_documents and not MOCK_CORPUS:
        try:
            documents, metadatas, distances = retrieve_hybrid_chunks(query)
        except NoChunksFoundError:
            pass
    passages = document_passages(documents, metadatas)
    passages.extend(build_web_context([item]) for item in web_results)
    result, cited_indices = verified_answer(
        question,
        "\n\n".join(passages),
        passages,
        generate_structured_answer,
    )
    is_relevant = result.status != "not_relevant"
    sources = []

    if is_relevant:
        sources.extend(
            {
                "label": label,
                "url": None,
                "type": "document",
            }
            for label in get_unique_source_titles(
                [metadatas[index] for index in cited_indices if index < len(documents)]
            )
        )
        sources.extend(
            web_results[index - len(documents)].as_source()
            for index in cited_indices
            if index >= len(documents)
        )

    return {
        "status": result.status,
        "is_relevant": is_relevant,
        "answer": result.answer,
        "documents": documents,
        "metadatas": metadatas,
        "distances": distances,
        "sources": sources,
    }
