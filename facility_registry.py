"""Risoluzione dei nomi dei presidi nei rispettivi indirizzi verificati."""

from dataclasses import dataclass
import re
import unicodedata


def normalize_location_name(value: str) -> str:
    """Uniforma un nome senza alterare l'indirizzo restituito all'utente."""

    decomposed = unicodedata.normalize("NFKD", value)
    without_accents = "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )
    alphanumeric = re.sub(r"[^a-z0-9]+", " ", without_accents.casefold())
    return " ".join(alphanumeric.split())


@dataclass(frozen=True)
class FacilityLocation:
    """Dati verificati e query geografica stabile di un presidio."""

    facility_id: str
    canonical_name: str
    address: str
    geocoding_query: str
    aliases: frozenset[str]
    coordinates: tuple[float, float] | None = None
    locality: str | None = None
    documented_origins: frozenset[str] = frozenset()


_FACILITIES = (
    FacilityLocation(
        facility_id="villa_sofia_palermo",
        canonical_name="Presidio Ospedaliero Villa Sofia",
        address="Presidio Ospedaliero Villa Sofia, Piazza Salerno 1, Palermo",
        geocoding_query="Piazza Salerno 1, Palermo",
        aliases=frozenset({
            "Villa Sofia",
            "Villa Sofia Palermo",
            "Presidio Villa Sofia",
            "Presidio Villa Sofia Palermo",
            "Ospedale Villa Sofia",
            "Ospedale Villa Sofia Palermo",
        }),
    ),
    FacilityLocation(
        facility_id="cervello_palermo",
        canonical_name="Presidio Ospedaliero Vincenzo Cervello",
        address="Via Trabucco 180, Palermo",
        geocoding_query="Via Trabucco 180, Palermo",
        aliases=frozenset({
            "Cervello",
            "Cervello Palermo",
            "Presidio Cervello",
            "Presidio Vincenzo Cervello",
            "Ospedale Cervello",
        }),
    ),
    FacilityLocation(
        facility_id="cto_palermo",
        canonical_name="Presidio Ospedaliero CTO",
        address="Via Antonio Cassarà 2, Palermo",
        geocoding_query="Centro Traumatologico Ortopedico Palermo",
        aliases=frozenset({
            "CTO",
            "CTO Palermo",
            "Presidio CTO",
            "Ospedale CTO",
        }),
    ),
    FacilityLocation(
        facility_id="giglio_cefalu",
        canonical_name="Fondazione Istituto G. Giglio di Cefalù",
        address="Contrada Pietrapollastra-Pisciotto, 90015 Cefalù",
        geocoding_query=(
            "Contrada Pietrapollastra-Pisciotto, 90015 Cefalù"
        ),
        aliases=frozenset({
            "Giglio",
            "Giglio Cefalù",
            "Ospedale Giglio",
            "Ospedale Giglio di Cefalù",
            "Fondazione Giglio",
            "Fondazione Istituto G. Giglio",
        }),
        # Coordinate pubblicate dalla Fondazione nella pagina istituzionale.
        coordinates=(14.0125278, 38.02875),
        locality="Cefalù",
        documented_origins=frozenset({"Palermo", "Messina"}),
    ),
)

_ALIAS_NOISE_WORDS = {
    "a",
    "al",
    "alla",
    "del",
    "dell",
    "della",
    "di",
    "il",
    "l",
    "la",
    "lo",
    "ospedale",
    "ospedaliero",
    "presidio",
    "struttura",
}


def _semantic_alias_key(value: str) -> str:
    """Ignora articoli e qualificatori comuni nei nomi dei presidi."""

    return " ".join(
        token
        for token in normalize_location_name(value).split()
        if token not in _ALIAS_NOISE_WORDS
    )


def _facility_names(facility: FacilityLocation) -> frozenset[str]:
    """Include sempre il nome canonico tra i nomi risolvibili."""

    return facility.aliases | {facility.canonical_name}


_EXACT_ALIAS_LOOKUP = {
    normalize_location_name(alias): facility
    for facility in _FACILITIES
    for alias in _facility_names(facility)
}

_SEMANTIC_ALIAS_LOOKUP = {
    _semantic_alias_key(alias): facility
    for facility in _FACILITIES
    for alias in _facility_names(facility)
}


def _resolve_facility(query: str) -> FacilityLocation | None:
    normalized_query = normalize_location_name(query)
    return _EXACT_ALIAS_LOOKUP.get(
        normalized_query
    ) or _SEMANTIC_ALIAS_LOOKUP.get(
        _semantic_alias_key(query)
    )


def find_facility_in_text(text: str) -> FacilityLocation | None:
    """Trova un unico presidio noto citato all'interno di una frase."""

    semantic_text = _semantic_alias_key(text)
    padded_text = f" {semantic_text} "
    matches = {
        facility
        for facility in _FACILITIES
        if any(
            f" {_semantic_alias_key(alias)} " in padded_text
            for alias in _facility_names(facility)
        )
    }
    return next(iter(matches)) if len(matches) == 1 else None


def resolve_facility(query: str) -> FacilityLocation | None:
    """Restituisce il presidio associato a un nome o alias completo."""

    return _resolve_facility(query.strip())


def get_facility_by_id(facility_id: str | None) -> FacilityLocation | None:
    """Restituisce un presidio tramite il suo identificativo stabile."""

    if facility_id is None:
        return None
    return next(
        (
            facility
            for facility in _FACILITIES
            if facility.facility_id == facility_id
        ),
        None,
    )


def resolve_facility_address(query: str) -> str:
    """Restituisce l'indirizzo canonico di un presidio noto, se presente."""

    cleaned_query = query.strip()
    facility = _resolve_facility(cleaned_query)
    return facility.address if facility else cleaned_query


def resolve_facility_geocoding_query(query: str) -> str:
    """Restituisce la query più affidabile per localizzare un presidio noto."""

    cleaned_query = query.strip()
    facility = _resolve_facility(cleaned_query)
    return facility.geocoding_query if facility else cleaned_query


def has_documented_general_directions(
    origin: str,
    destination: str,
) -> bool:
    """Indica se il corpus contiene un tragitto generale dalla città."""

    facility = _resolve_facility(destination)
    if facility is None:
        return False

    normalized_origin = normalize_location_name(origin)
    return any(
        normalized_origin == normalize_location_name(city)
        for city in facility.documented_origins
    )
