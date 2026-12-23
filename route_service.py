"""Geocodifica degli indirizzi e calcolo dei percorsi tramite HeiGIT."""
import os
import httpx
from dataclasses import dataclass
from dotenv import load_dotenv
from settings import PROJECT_DIRECTORY

HEIGIT_GEOCODING_URL = "https://api.heigit.org/pelias/v1/search"
HEIGIT_DIRECTIONS_URL = (
    "https://api.heigit.org/openrouteservice/v2/directions"
)

load_dotenv(PROJECT_DIRECTORY / ".env")

class RouteServiceError(Exception):
    """Errore previsto durante la geocodifica o il calcolo di un percorso."""


class RouteConfigurationError(RouteServiceError):
    """La configurazione del servizio di routing non è completa."""


class GeocodingError(RouteServiceError):
    """Un indirizzo non può essere convertito in coordinate affidabili."""


class DirectionsError(RouteServiceError):
    """Non è possibile calcolare il percorso richiesto."""


@dataclass(frozen=True)
class Coordinates:
    """Coordinate geografiche nell'ordine richiesto da HeiGIT."""

    longitude: float
    latitude: float

    def as_pair(self) -> list[float]:
        return [self.longitude, self.latitude]


@dataclass(frozen=True)
class GeocodingResult:
    """Località normalizzata restituita dal servizio di geocodifica."""

    label: str
    coordinates: Coordinates
    confidence: float | None = None
    locality: str | None = None


@dataclass(frozen=True)
class RouteStep:
    """Singola istruzione del percorso."""

    instruction: str
    distance_meters: float


@dataclass(frozen=True)
class RouteResult:
    """Percorso normalizzato, indipendente dal formato restituito da HeiGIT."""

    distance_meters: float
    duration_seconds: float
    steps: tuple[RouteStep, ...]

class HeiGITRouteService:
    """Client backend per i servizi geografici HeiGIT."""

    def __init__(self, api_key: str | None = None, timeout: float = 20.0,):
        configured_key = (
            os.getenv("HEIGIT_API_KEY")
            if api_key is None
            else api_key
        )

        if not configured_key or not configured_key.strip():
            raise RouteConfigurationError(
                "HEIGIT_API_KEY non è configurata nel file .env."
            )

        self.api_key = configured_key.strip()
        self.timeout = timeout

    def geocode(
        self,
        query: str,
        max_results: int = 3,
    ) -> list[GeocodingResult]:
        """Converte un indirizzo in possibili coordinate geografiche."""

        try:
            response = httpx.get(
                HEIGIT_GEOCODING_URL,
                headers={"Authorization": self.api_key},
                params={
                    "text": query,
                    "size": max_results,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise GeocodingError(
                "Il servizio di geocodifica non è disponibile."
            ) from error

        results = []

        for feature in response.json().get("features", []):
            properties = feature.get("properties") or {}
            geometry = feature.get("geometry") or {}
            coordinate_values = geometry.get("coordinates") or []
            label = str(properties.get("label") or "").strip()
            locality = str(
                properties.get("locality")
                or properties.get("localadmin")
                or ""
            ).strip() or None

            if not label or len(coordinate_values) < 2:
                continue

            try:
                longitude = float(coordinate_values[0])
                latitude = float(coordinate_values[1])
                confidence_value = properties.get("confidence")
                confidence = (
                    float(confidence_value)
                    if confidence_value is not None
                    else None
                )
            except (TypeError, ValueError):
                continue

            results.append(
                GeocodingResult(
                    label=label,
                    coordinates=Coordinates(
                        longitude=longitude,
                        latitude=latitude,
                    ),
                    confidence=confidence,
                    locality=locality,
                )
            )

        if not results:
            raise GeocodingError(
                "Nessuna località valida trovata per l'indirizzo indicato."
            )

        return results

    def get_directions(
        self,
        origin: Coordinates,
        destination: Coordinates,
        profile: str = "driving-car",
    ) -> RouteResult:
        """Calcola un percorso tra due coordinate."""

        try:
            response = httpx.post(
                f"{HEIGIT_DIRECTIONS_URL}/{profile}",
                headers={"Authorization": self.api_key},
                json={
                    "coordinates": [
                        origin.as_pair(),
                        destination.as_pair(),
                    ],
                    "instructions": True,
                    "language": "it",
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise DirectionsError(
                "Il servizio di calcolo del percorso non è disponibile."
            ) from error

        try:
            route = response.json()["routes"][0]
            summary = route["summary"]
            distance = float(summary["distance"])
            duration = float(summary["duration"])
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise DirectionsError(
                "Il servizio ha restituito un percorso non valido."
            ) from error

        steps = []

        for segment in route.get("segments", []):
            for item in segment.get("steps", []):
                instruction = str(
                    item.get("instruction") or ""
                ).strip()

                if not instruction:
                    continue

                try:
                    step_distance = float(item.get("distance", 0.0))
                except (TypeError, ValueError):
                    continue

                steps.append(
                    RouteStep(
                        instruction=instruction,
                        distance_meters=step_distance,
                    )
                )

        return RouteResult(
            distance_meters=distance,
            duration_seconds=duration,
            steps=tuple(steps),
        )
