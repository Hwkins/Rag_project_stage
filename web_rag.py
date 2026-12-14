from rag_pipeline import (
    NoChunksFoundError,
    build_context,
    generate_structured_answer,
    get_unique_source_titles,
    retrieve_hybrid_chunks,
)
from web_search import build_web_context, search_web


def answer_web_question(question, retrieval_query=None, include_documents=False):
    """Genera una risposta usando il web e, opzionalmente, i documenti locali."""
    query = retrieval_query or question
    web_results = search_web(query)
    context_parts = []
    documents = []
    metadatas = []
    distances = []

    if include_documents:
        try:
            documents, metadatas, distances = retrieve_hybrid_chunks(query)
        except NoChunksFoundError:
            pass
        else:
            context_parts.append(build_context(documents, metadatas))

    context_parts.append(build_web_context(web_results))
    result = generate_structured_answer(
        question,
        "\n\n".join(part for part in context_parts if part),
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
            for label in get_unique_source_titles(metadatas)
        )
        sources.extend(web_result.as_source() for web_result in web_results)

    return {
        "status": result.status,
        "is_relevant": is_relevant,
        "answer": result.answer,
        "documents": documents,
        "metadatas": metadatas,
        "distances": distances,
        "sources": sources,
    }
