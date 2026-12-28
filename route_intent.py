"""Analisi e stato persistente del workflow conversazionale."""

import re
from typing import Literal

from ollama import chat
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationInfo,
    field_validator,
    model_validator,
)

from facility_registry import find_facility_in_text, normalize_location_name
from settings import GENERATION_MODEL


GENERIC_ORIGIN_REFERENCES = {
    "mia posizione",
    "la mia posizione",
    "posizione attuale",
    "qui",
    "dove mi trovo",
}

ORIGIN_PREFIX_PATTERN = re.compile(
    r"^(?:(?:(?:a\s+partire|partendo)\s+da|"
    r"mi\s+trovo\s+(?:in|a)|"
    r"(?:sono|parto)\s+(?:in|da|a)|"
    r"da(?:lla|llo|lle|gli|l|i)?|in)\s+|dall')",
    re.IGNORECASE,
)

DESTINATION_PREFIX_PATTERN = re.compile(
    r"^(?:(?:in\s+direzione\s+di|verso|"
    r"alla|allo|alle|agli|al|ai|a)\s+|all')",
    re.IGNORECASE,
)


class RouteWorkflowState(BaseModel):
    """Campi di un percorso ancora incompleto."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    origin: str | None = None
    destination: str | None = None

    @property
    def is_active(self) -> bool:
        return self.origin is not None or self.destination is not None


class ConversationWorkflowState(BaseModel):
    """Contesto di dominio persistito per una conversazione."""

    model_config = ConfigDict(extra="ignore")

    active_facility_id: str | None = None
    route: RouteWorkflowState | None = None
    last_information_query: str | None = None

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_route_state(cls, value):
        if not isinstance(value, dict) or "route" in value:
            return value
        if "origin" in value or "destination" in value:
            return {
                "route": {
                    "origin": value.get("origin"),
                    "destination": value.get("destination"),
                }
            }
        return value

    def as_storage(self) -> dict[str, object]:
        return self.model_dump(mode="json", exclude_none=True)


class MessageAnalysis(BaseModel):
    """Intento e campi estratti dal nuovo messaggio."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    intent: Literal["route", "information", "smalltalk"]
    origin: str | None = None
    destination: str | None = None
    smalltalk_kind: Literal["thanks", "greeting", "other"] | None = None
    is_follow_up: bool = False

    @field_validator("origin", "destination")
    @classmethod
    def clean_location(
        cls,
        value: str | None,
        info: ValidationInfo,
    ) -> str | None:
        if value is None:
            return None

        cleaned = value.replace("�", "").strip(" \t\r\n.,;:?!'\"")
        prefix_pattern = (
            ORIGIN_PREFIX_PATTERN
            if info.field_name == "origin"
            else DESTINATION_PREFIX_PATTERN
        )
        cleaned = prefix_pattern.sub("", cleaned, count=1).strip()
        if not cleaned:
            return None

        if (
            info.field_name == "origin"
            and normalize_location_name(cleaned)
            in GENERIC_ORIGIN_REFERENCES
        ):
            return None
        return cleaned

    @property
    def is_route(self) -> bool:
        return self.intent == "route"


def analyze_message(
    question: str,
    route_state: RouteWorkflowState | None = None,
    information_context: str | None = None,
) -> MessageAnalysis:
    """Classifica il messaggio e aggiorna gli slot del percorso in sospeso."""

    active_route = (
        route_state
        if route_state is not None and route_state.is_active
        else None
    )
    state_payload = (
        active_route.model_dump_json()
        if active_route is not None
        else "Nessun percorso in sospeso."
    )

    response = chat(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Classifica il nuovo messaggio di una chat sui presidi "
                    "sanitari come route, information oppure smalltalk. Route "
                    "comprende richieste stradali e risposte che completano un "
                    "percorso in sospeso. Information comprende orari, reparti, "
                    "contatti, prenotazioni e servizi. Smalltalk comprende saluti, "
                    "ringraziamenti e convenevoli che non richiedono fonti. "
                    "Per smalltalk classifica il convenevole nel campo "
                    "smalltalk_kind: thanks, greeting oppure other. Se completi "
                    "un percorso, mantieni i campi "
                    "dello stato e aggiorna solo quelli forniti. Non inventare "
                    "luoghi. Ometti preposizioni come da, verso, al e alla dai "
                    "valori estratti. Imposta is_follow_up a true soltanto se il "
                    "messaggio informativo dipende dal contesto informativo "
                    "precedente; una domanda completa è sempre false. "
                    "Restituisci soltanto il JSON richiesto."
                ),
            },
            {
                "role": "user",
                "content": (
                    "STATO:\nNessun percorso in sospeso.\n\n"
                    "MESSAGGIO:\nCome posso raggiungere Villa Sofia?"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    '{"intent":"route","origin":null,'
                    '"destination":"Villa Sofia","smalltalk_kind":null,'
                    '"is_follow_up":false}'
                ),
            },
            {
                "role": "user",
                "content": (
                    "STATO:\nNessun percorso in sospeso.\n\n"
                    "MESSAGGIO:\nGrazie mille"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    '{"intent":"smalltalk","origin":null,'
                    '"destination":null,"smalltalk_kind":"thanks",'
                    '"is_follow_up":false}'
                ),
            },
            {
                "role": "user",
                "content": (
                    "STATO:\nNessun percorso in sospeso.\n\n"
                    "MESSAGGIO:\nQuali sono gli orari del CUP?"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    '{"intent":"information","origin":null,'
                    '"destination":null,"smalltalk_kind":null,'
                    '"is_follow_up":false}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"STATO:\n{state_payload}\n\n"
                    "CONTESTO INFORMATIVO PRECEDENTE:\n"
                    f"{information_context or 'Nessuno.'}\n\n"
                    f"MESSAGGIO:\n{question}"
                ),
            },
        ],
        format=MessageAnalysis.model_json_schema(),
        options={"temperature": 0},
    )

    analysis = MessageAnalysis.model_validate_json(
        response.message.content or ""
    )
    if analysis.intent != "route":
        return analysis.model_copy(
            update={"origin": None, "destination": None}
        )

    origin = analysis.origin
    destination = analysis.destination
    if active_route is not None:
        origin = origin or active_route.origin
        destination = destination or active_route.destination

    mentioned_facility = find_facility_in_text(question)
    if mentioned_facility is not None:
        destination = mentioned_facility.canonical_name

    return analysis.model_copy(
        update={
            "origin": origin,
            "destination": destination,
            "smalltalk_kind": None,
        }
    )


def build_route_clarification_result(
    analysis: MessageAnalysis,
) -> dict[str, object]:
    """Crea una risposta quando mancano dati del percorso."""

    if analysis.origin is None and analysis.destination is None:
        answer = "Indicami sia il punto di partenza sia la destinazione."
    elif analysis.origin is None:
        answer = "Da dove vuoi partire? Indicami via, numero civico e città."
    else:
        answer = "Quale destinazione vuoi raggiungere?"

    return {
        "answer": answer,
        "status": "missing_information",
        "is_relevant": True,
        "distances": [],
        "sources": [],
    }


def build_smalltalk_result(analysis: MessageAnalysis) -> dict[str, object]:
    """Restituisce una risposta sociale senza retrieval né badge di verifica."""

    replies = {
        "thanks": "Prego! Sono qui se hai bisogno.",
        "greeting": "Ciao! Come posso aiutarti?",
        "other": "Come posso aiutarti?",
    }

    return {
        "answer": replies.get(analysis.smalltalk_kind, replies["other"]),
        "status": None,
        "is_relevant": True,
        "distances": [],
        "sources": [],
    }
