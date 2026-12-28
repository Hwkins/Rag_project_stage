from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ollama import ResponseError
from psycopg import Error as PsycopgError
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)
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
from facility_registry import (
    find_facility_in_text,
    get_facility_by_id,
    has_documented_general_directions,
    resolve_facility,
)
from rag_pipeline import (
    NoChunksFoundError,
    answer_question,
    retrieve_chunks,
)
from route_intent import (
    ConversationWorkflowState,
    RouteWorkflowState,
    analyze_message,
    build_route_clarification_result,
    build_smalltalk_result,
)
from web_rag import answer_web_question
from web_search import WebSearchConfigurationError, WebSearchError
from settings import QUESTION_MAX_LENGTH, QUESTION_MIN_LENGTH
from route_service import (
    DirectionsError,
    GeocodingError,
    RouteConfigurationError,
)
from route_workflow import (
    AmbiguousLocationError,
    build_route_ambiguity_result,
    build_route_chat_result,
    plan_route,
)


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

@app.exception_handler(RouteConfigurationError)
async def handle_route_configuration_error(
    _request: Request,
    error: RouteConfigurationError,
):
    return JSONResponse(
        status_code=503,
        content={"detail": str(error)},
    )


@app.exception_handler(GeocodingError)
async def handle_geocoding_error(
    _request: Request,
    error: GeocodingError,
):
    return JSONResponse(
        status_code=502,
        content={"detail": str(error)},
    )


@app.exception_handler(DirectionsError)
async def handle_directions_error(
    _request: Request,
    error: DirectionsError,
):
    return JSONResponse(
        status_code=502,
        content={"detail": str(error)},
    )

@app.exception_handler(AmbiguousLocationError)
async def handle_ambiguous_location_error(
    _request: Request,
    error: AmbiguousLocationError,
):
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={"detail": str(error)},
    )

class QuestionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        min_length=QUESTION_MIN_LENGTH,
        max_length=QUESTION_MAX_LENGTH,
        description="Domanda sui presidi sanitari e sui servizi documentati.",
    )



class ChatMessageRequest(QuestionRequest):
    mode: Literal["documents", "web", "hybrid", "route"] = "documents"
    origin: str | None = Field(
        default=None,
        min_length=3,
        max_length=200,
    )
    destination: str | None = Field(
        default=None,
        min_length=3,
        max_length=200,
    )

    @model_validator(mode="after")
    def validate_route_fields(self):
        if self.mode == "route" and (
            self.origin is None
            or self.destination is None
        ):
            raise ValueError(
                "Origine e destinazione sono obbligatorie "
                "nella modalità percorso."
            )

        return self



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

class RouteRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    origin: str = Field(
        min_length=3,
        max_length=200,
        description="Indirizzo completo di partenza.",
    )
    destination: str = Field(
        min_length=3,
        max_length=200,
        description="Indirizzo completo di destinazione.",
    )


class GeocodedLocationResponse(BaseModel):
    label: str
    longitude: float
    latitude: float


class RouteStepResponse(BaseModel):
    instruction: str
    distance_meters: float


class RouteResponse(BaseModel):
    origin: GeocodedLocationResponse
    destination: GeocodedLocationResponse
    distance_km: float
    duration_minutes: float
    steps: list[RouteStepResponse]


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


def answer_route_chat_question(
    question: str,
    origin: str,
    destination: str,
    prefer_destination_locality: bool = False,
) -> dict[str, object]:
    """Calcola un percorso o formula una richiesta di chiarimento salvabile."""

    try:
        route_plan = plan_route(
            origin,
            destination,
            prefer_destination_locality=prefer_destination_locality,
        )
    except AmbiguousLocationError as error:
        return build_route_ambiguity_result(error)

    return build_route_chat_result(route_plan, question)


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

@app.post("/routes", response_model=RouteResponse)
def calculate_route(request: RouteRequest):
    plan = plan_route(
        request.origin,
        request.destination,
    )

    return {
        "origin": {
            "label": plan.origin.label,
            "longitude": plan.origin.coordinates.longitude,
            "latitude": plan.origin.coordinates.latitude,
        },
        "destination": {
            "label": plan.destination.label,
            "longitude": plan.destination.coordinates.longitude,
            "latitude": plan.destination.coordinates.latitude,
        },
        "distance_km": round(
            plan.directions.distance_meters / 1000,
            2,
        ),
        "duration_minutes": round(
            plan.directions.duration_seconds / 60,
            1,
        ),
        "steps": [
            {
                "instruction": step.instruction,
                "distance_meters": step.distance_meters,
            }
            for step in plan.directions.steps
        ],
    }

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
    retrieval_query = request.question

    workflow_state = ConversationWorkflowState.model_validate(
        conversation.get("workflow_state") or {}
    )
    analysis = None
    if request.mode != "route":
        analysis = analyze_message(
            request.question,
            route_state=workflow_state.route,
            information_context=workflow_state.last_information_query,
        )

    next_state = workflow_state.model_copy(deep=True)
    if request.mode == "route":
        next_state.last_information_query = None
        result = answer_route_chat_question(
            request.question,
            request.origin,
            request.destination,
        )
        destination_facility = resolve_facility(request.destination)
        next_state.active_facility_id = (
            destination_facility.facility_id
            if destination_facility is not None
            else None
        )
        next_state.route = (
            RouteWorkflowState(
                origin=request.origin,
                destination=request.destination,
            )
            if result["status"] == "missing_information"
            else None
        )
    elif analysis is not None and analysis.intent == "smalltalk":
        result = build_smalltalk_result(analysis)
    elif analysis is not None and analysis.is_route:
        next_state.last_information_query = None
        destination_facility = resolve_facility(
            analysis.destination or ""
        )
        if destination_facility is not None:
            next_state.active_facility_id = (
                destination_facility.facility_id
            )

        if (
            analysis.origin is None
            or analysis.destination is None
        ):
            result = build_route_clarification_result(analysis)
            next_state.route = RouteWorkflowState(
                origin=analysis.origin,
                destination=analysis.destination,
            )
        elif has_documented_general_directions(
            analysis.origin,
            analysis.destination,
        ):
            documented_question = (
                f"Dove si trova {analysis.destination} e come si "
                f"raggiunge in auto da {analysis.origin}?"
            )
            result = answer_question(
                documented_question,
                retrieval_query=(
                    f"{retrieval_query}\n{documented_question}"
                ),
            )
            next_state.route = None
        else:
            result = answer_route_chat_question(
                request.question,
                analysis.origin,
                analysis.destination,
                prefer_destination_locality=True,
            )
            next_state.route = (
                RouteWorkflowState(
                    origin=analysis.origin,
                    destination=analysis.destination,
                )
                if result["status"] == "missing_information"
                else None
            )
    else:
        mentioned_facility = find_facility_in_text(request.question)
        if mentioned_facility is not None:
            if (
                next_state.active_facility_id
                != mentioned_facility.facility_id
            ):
                next_state.last_information_query = None
            next_state.active_facility_id = mentioned_facility.facility_id
        active_facility = mentioned_facility or get_facility_by_id(
            next_state.active_facility_id
        )
        next_state.route = None

        scoped_question = request.question
        scoped_retrieval_query = scoped_question
        if active_facility is not None and mentioned_facility is None:
            scope = active_facility.canonical_name
            scoped_question = f"{request.question} (riferito a {scope})"
            scoped_retrieval_query = scoped_question

        if (
            analysis is not None
            and analysis.is_follow_up
            and next_state.last_information_query
        ):
            scoped_retrieval_query = (
                f"{next_state.last_information_query}\n"
                f"{scoped_retrieval_query}"
            )

        next_state.last_information_query = scoped_retrieval_query

        if request.mode == "documents":
            result = answer_question(
                scoped_question,
                retrieval_query=scoped_retrieval_query,
            )
        else:
            result = answer_web_question(
                scoped_question,
                retrieval_query=scoped_retrieval_query,
                include_documents=request.mode == "hybrid",
            )

    user_message, assistant_message = save_chat_exchange(
        conversation_id,
        request.question,
        result,
        workflow_state=next_state.as_storage(),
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
