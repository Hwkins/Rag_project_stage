from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ollama import ResponseError
from psycopg import Error as PsycopgError
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from database import (
    DatabaseConfigurationError,
    create_conversation,
    get_conversation,
    get_conversation_messages,
    initialize_chat_schema,
    list_conversations,
    archive_conversation,
    save_chat_exchange,
)
from rag_pipeline import (
    NoChunksFoundError,
    answer_question,
    retrieve_chunks,
)
from web_rag import answer_web_question
from web_search import WebSearchConfigurationError, WebSearchError
from settings import QUESTION_MAX_LENGTH, QUESTION_MIN_LENGTH


app = FastAPI(
    title="Progetto_rag_tirocinio API",
    description=(
        "Ricerca documentale e risposte ancorate alle fonti sui presidi sanitari."
    ),
    version="0.1.0",
)

PROJECT_DIRECTORY = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=PROJECT_DIRECTORY / "static"), name="static")


@app.exception_handler(ConnectionError)
async def handle_connection_error(_request: Request, _error: ConnectionError):
    return JSONResponse(
        status_code=503,
        content={"detail": "Ollama non è raggiungibile. Verificare che il servizio sia attivo."},
    )


@app.exception_handler(ResponseError)
async def handle_ollama_error(_request: Request, error: ResponseError):
    return JSONResponse(
        status_code=502,
        content={"detail": f"Ollama ha restituito un errore: {error.error}"},
    )


@app.exception_handler(NoChunksFoundError)
async def handle_no_chunks_error(_request: Request, _error: NoChunksFoundError):
    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                "Nessun contenuto disponibile per la ricerca. "
                "Verificare l'indicizzazione."
            )
        },
    )


@app.exception_handler(ValidationError)
async def handle_generation_validation_error(
    _request: Request, _error: ValidationError
):
    return JSONResponse(
        status_code=502,
        content={"detail": "Il modello ha prodotto una risposta non valida. Riprova."},
    )


@app.exception_handler(PsycopgError)
async def handle_database_error(_request: Request, _error: PsycopgError):
    return JSONResponse(
        status_code=503,
        content={
            "detail": "PostgreSQL non è raggiungibile. Verificare che il container sia attivo."
        },
    )


@app.exception_handler(DatabaseConfigurationError)
async def handle_database_configuration_error(
    _request: Request, error: DatabaseConfigurationError
):
    return JSONResponse(status_code=503, content={"detail": str(error)})


@app.exception_handler(WebSearchConfigurationError)
async def handle_web_configuration_error(
    _request: Request, error: WebSearchConfigurationError
):
    return JSONResponse(status_code=503, content={"detail": str(error)})


@app.exception_handler(WebSearchError)
async def handle_web_search_error(_request: Request, error: WebSearchError):
    return JSONResponse(status_code=502, content={"detail": str(error)})


class QuestionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        min_length=QUESTION_MIN_LENGTH,
        max_length=QUESTION_MAX_LENGTH,
        description="Domanda sui presidi sanitari e sui servizi documentati.",
    )


class ChatMessageRequest(QuestionRequest):
    mode: Literal["documents", "web", "hybrid"] = "documents"


class RagResponse(BaseModel):
    status: Literal["answered", "missing_information", "not_relevant"]
    answer: str
    is_relevant: bool
    sources: list[str]
    best_distance: float


class SearchResult(BaseModel):
    title: str
    chunk_number: int
    content: str
    distance: float


class SearchResponse(BaseModel):
    question: str
    results: list[SearchResult]


class ConversationSummary(BaseModel):
    id: int
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ChatSource(BaseModel):
    label: str
    url: str | None = None
    type: Literal["document", "web"]


class ChatMessage(BaseModel):
    id: int
    conversation_id: int
    role: Literal["user", "assistant"]
    content: str
    status: Literal["answered", "missing_information", "not_relevant"] | None
    is_relevant: bool | None
    best_distance: float | None
    created_at: datetime
    sources: list[ChatSource]


class ConversationDetail(BaseModel):
    conversation: ConversationSummary
    messages: list[ChatMessage]


class ChatExchange(BaseModel):
    conversation: ConversationSummary
    user_message: ChatMessage
    assistant_message: ChatMessage


def conversation_with_count(conversation, message_count=0):
    """Aggiunge il conteggio senza modificare il record restituito dal database."""
    return {**conversation, "message_count": message_count}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/ask", response_model=RagResponse)
def ask_question(request: QuestionRequest):
    result = answer_question(request.question)

    return {
        "status": result["status"],
        "answer": result["answer"],
        "is_relevant": result["is_relevant"],
        "sources": result["sources"],
        "best_distance": round(min(result["distances"]), 4),
    }


@app.post("/search", response_model=SearchResponse)
def search_documents(request: QuestionRequest):
    documents, metadatas, distances = retrieve_chunks(request.question)
    search_results = []

    for document, metadata, distance in zip(documents, metadatas, distances):
        search_results.append(
            {
                "title": metadata["title"],
                "chunk_number": metadata["chunk"],
                "content": document,
                "distance": round(distance, 4),
            }
        )
    return {"question": request.question, "results": search_results}


@app.post(
    "/conversations",
    response_model=ConversationSummary,
    status_code=status.HTTP_201_CREATED,
)
def start_conversation():
    initialize_chat_schema()
    return conversation_with_count(create_conversation())


@app.get("/conversations", response_model=list[ConversationSummary])
def read_conversations():
    initialize_chat_schema()
    return list_conversations()


@app.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetail,
)
def read_conversation(conversation_id: int):
    initialize_chat_schema()
    conversation = get_conversation(conversation_id)

    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversazione non trovata.")

    messages = get_conversation_messages(conversation_id)
    return {
        "conversation": conversation_with_count(conversation, len(messages)),
        "messages": messages,
    }

@app.post(
    "/conversations/{conversation_id}/archive",
    status_code=status.HTTP_204_NO_CONTENT,
)
def archive_chat_conversation(conversation_id: int):
    initialize_chat_schema()

    if not archive_conversation(conversation_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversazione non trovata.",
        )

    return Response(status_code=status.HTTP_204_NO_CONTENT)

@app.post(
    "/conversations/{conversation_id}/messages",
    response_model=ChatExchange,
)
def send_chat_message(conversation_id: int, request: ChatMessageRequest):
    initialize_chat_schema()
    conversation = get_conversation(conversation_id)

    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversazione non trovata.")

    previous_messages = get_conversation_messages(conversation_id)
    previous_questions = [
        message["content"]
        for message in previous_messages
        if message["role"] == "user"
    ][-3:]
    retrieval_query = "\n".join([*previous_questions, request.question])

    if request.mode == "documents":
        result = answer_question(
            request.question,
            retrieval_query=retrieval_query,
        )
    else:
        result = answer_web_question(
            request.question,
            retrieval_query=retrieval_query,
            include_documents=request.mode == "hybrid",
        )
    user_message, assistant_message = save_chat_exchange(
        conversation_id,
        request.question,
        result,
    )
    updated_conversation = get_conversation(conversation_id)

    return {
        "conversation": conversation_with_count(
            updated_conversation,
            len(previous_messages) + 2,
        ),
        "user_message": user_message,
        "assistant_message": assistant_message,
    }


@app.get("/", response_class=FileResponse, include_in_schema=False)
def home():
    return FileResponse(PROJECT_DIRECTORY / "index.html")
