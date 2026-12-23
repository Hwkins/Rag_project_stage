"""Orchestrazione del workflow per il calcolo di un percorso."""

from dataclasses import dataclass

from ollama import chat
from pydantic import BaseModel, ConfigDict, Field

from facility_registry import (
    normalize_location_name,
    resolve_facility,
    resolve_facility_geocoding_query,
)
from route_service import (
    Coordinates,
    GeocodingError,
    GeocodingResult,
    HeiGITRouteService,
    RouteResult,
    RouteServiceError,
)
from settings import GENERATION_MODEL


class AmbiguousLocationError(RouteServiceError):
    """La geocodifica ha restituito più località possibili."""

    def __init__(
        self,
        location_role: str,
        candidates: list[GeocodingResult],
    ):
        self.location_role = location_role
        self.candidates = tuple(candidates)

        super().__init__(
            f"L'indirizzo di {location_role} è ambiguo. "
            "Specificare città e numero civico."
        )


@dataclass(frozen=True)
class RoutePlan:
    """Risultato completo del workflow di pianificazione."""

    origin: GeocodingResult
    destination: GeocodingResult
    directions: RouteResult


class RouteSummary(BaseModel):
    """Sintesi naturale del percorso, separata dai dati tecnici."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    summary: str = Field(min_length=1, max_length=600)


def select_unique_location(
    candidates: list[GeocodingResult],
    location_role: str,
    query: str | None = None,
    preferred_locality: str | None = None,
) -> GeocodingResult:
    """Richiede che la geocodifica identifichi una sola località."""

    if not candidates:
        raise GeocodingError(
            f"Nessuna località valida trovata per {location_role}."
        )

    if len(candidates) > 1 and query:
        normalized_query = normalize_location_name(query)
        explicit_matches = []

        for candidate in candidates:
            if not candidate.locality:
                continue

            primary_label = candidate.label.split(",", 1)[0]
            normalized_primary = normalize_location_name(primary_label)
            normalized_locality = normalize_location_name(
                candidate.locality
            )

            if not normalized_query.startswith(normalized_primary):
                continue

            remainder = normalized_query[len(normalized_primary):].strip()
            if remainder == normalized_locality:
                explicit_matches.append(candidate)

        if len(explicit_matches) == 1:
            return explicit_matches[0]

    if len(candidates) > 1 and preferred_locality:
        normalized_query = normalize_location_name(query or "")
        street_prefixes = (
            "contrada ",
            "corso ",
            "largo ",
            "piazza ",
            "piazzetta ",
            "via ",
            "viale ",
        )
        expects_street = normalized_query.startswith(street_prefixes)
        locality_matches = [
            candidate
            for candidate in candidates
            if candidate.locality
            and candidate.locality.casefold()
            == preferred_locality.casefold()
            and (
                not expects_street
                or normalize_location_name(
                    candidate.label.split(",", 1)[0]
                ).startswith(street_prefixes)
            )
        ]
        if len(locality_matches) == 1:
            return locality_matches[0]

    if len(candidates) > 1:
        raise AmbiguousLocationError(
            location_role,
            candidates,
        )

    return candidates[0]


def plan_route(
    origin_query: str,
    destination_query: str,
    service: HeiGITRouteService | None = None,
    prefer_destination_locality: bool = False,
) -> RoutePlan:
    """Geocodifica due indirizzi e calcola il percorso tra essi."""

    route_service = service or HeiGITRouteService()
    resolved_origin = resolve_facility_geocoding_query(origin_query)
    resolved_destination = resolve_facility_geocoding_query(
        destination_query
    )

    origin_candidates = route_service.geocode(
        resolved_origin,
        max_results=3,
    )
    destination_facility = resolve_facility(destination_query)
    if (
        destination_facility is not None
        and destination_facility.coordinates is not None
    ):
        longitude, latitude = destination_facility.coordinates
        destination = GeocodingResult(
            label=(
                f"{destination_facility.canonical_name}, "
                f"{destination_facility.address}"
            ),
            coordinates=Coordinates(longitude, latitude),
            confidence=1.0,
            locality=destination_facility.locality,
        )
    else:
        destination = select_unique_location(
            route_service.geocode(
                resolved_destination,
                max_results=3,
            ),
            "destinazione",
            query=resolved_destination,
        )

    origin_selection_query = resolved_origin
    if prefer_destination_locality and destination.locality:
        has_preferred_locality = any(
            candidate.locality
            and candidate.locality.casefold()
            == destination.locality.casefold()
            for candidate in origin_candidates
        )
        locality_is_explicit = (
            normalize_location_name(destination.locality)
            in normalize_location_name(resolved_origin).split()
        )
        if not has_preferred_locality and not locality_is_explicit:
            origin_selection_query = (
                f"{resolved_origin}, {destination.locality}"
            )
            origin_candidates = route_service.geocode(
                origin_selection_query,
                max_results=3,
            )

    origin = select_unique_location(
        origin_candidates,
        "partenza",
        query=origin_selection_query,
        preferred_locality=(
            destination.locality
            if prefer_destination_locality
            else None
        ),
    )

    directions = route_service.get_directions(
        origin.coordinates,
        destination.coordinates,
    )

    return RoutePlan(
        origin=origin,
        destination=destination,
        directions=directions,
    )


def generate_route_summary(question: str, plan: RoutePlan) -> str:
    """Formula una breve sintesi usando soltanto i dati di HeiGIT."""

    distance_km = plan.directions.distance_meters / 1000
    duration_minutes = plan.directions.duration_seconds / 60
    response = chat(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Sei un assistente per l'orientamento verso strutture "
                    "sanitarie. Formula una sola frase descrittiva usando "
                    "esclusivamente partenza, destinazione, distanza e durata "
                    "fornite. Non usare valutazioni o aggettivi sul percorso "
                    "come facile, diretto, breve, comodo o sicuro. "
                    "Usa esclusivamente i dati forniti: "
                    "non modificare indirizzi, distanza o durata e non aggiungere "
                    "indicazioni stradali non presenti. Le istruzioni dettagliate "
                    "saranno mostrate separatamente. Non fornire consigli clinici. "
                    "Restituisci soltanto il JSON conforme allo schema."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"DOMANDA:\n{question}\n\n"
                    "DATI VERIFICATI DEL PERCORSO:\n"
                    f"Partenza: {plan.origin.label}\n"
                    f"Destinazione: {plan.destination.label}\n"
                    f"Distanza_km: {distance_km:.2f}\n"
                    f"Durata_minuti: {duration_minutes:.1f}"
                ),
            },
        ],
        format=RouteSummary.model_json_schema(),
        options={"temperature": 0},
    )
    return RouteSummary.model_validate_json(
        response.message.content or ""
    ).summary


def build_route_chat_result(
    plan: RoutePlan,
    question: str,
) -> dict[str, object]:
    """Unisce la sintesi del modello ai dati originali del percorso."""

    distance_km = (
        f"{plan.directions.distance_meters / 1000:.2f}"
        .replace(".", ",")
    )
    duration_minutes = round(
        plan.directions.duration_seconds / 60
    )

    step_lines = []

    for position, step in enumerate(
        plan.directions.steps,
        start=1,
    ):
        distance_suffix = ""

        if step.distance_meters > 0:
            distance_suffix = (
                f" ({round(step.distance_meters)} m)"
            )

        step_lines.append(
            f"{position}. {step.instruction}{distance_suffix}"
        )

    if step_lines:
        instructions = "\n".join(step_lines)
    else:
        instructions = (
            "Le indicazioni dettagliate non sono disponibili."
        )

    summary = generate_route_summary(question, plan)
    answer = (
        f"{summary}\n\n"
        f"Percorso da {plan.origin.label} a {plan.destination.label}.\n"
        f"Distanza: {distance_km} km.\n"
        f"Durata stimata: {duration_minutes} minuti.\n\n"
        f"Indicazioni:\n{instructions}"
    )

    return {
        "answer": answer,
        "status": "answered",
        "is_relevant": True,
        "distances": [],
        "sources": [
            {
                "label": (
                    "Percorso calcolato con openrouteservice "
                    "e dati OpenStreetMap"
                ),
                "url": "https://openrouteservice.org/",
                "type": "web",
            }
        ],
    }


def build_route_ambiguity_result(
    error: AmbiguousLocationError,
) -> dict[str, object]:
    """Trasforma un'ambiguità geografica in una richiesta conversazionale."""

    return {
        "answer": (
            f"Ho trovato più indirizzi compatibili per il punto di "
            f"{error.location_role}. Indica città e numero civico."
        ),
        "status": "missing_information",
        "is_relevant": True,
        "distances": [],
        "sources": [],
    }
