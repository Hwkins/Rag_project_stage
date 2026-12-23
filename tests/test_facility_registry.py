import pytest

from facility_registry import (
    find_facility_in_text,
    has_documented_general_directions,
    resolve_facility,
    resolve_facility_address,
    resolve_facility_geocoding_query,
)


@pytest.mark.parametrize(
    ("query", "expected_address"),
    [
        (
            "Villa Sofia Palermo",
            "Presidio Ospedaliero Villa Sofia, Piazza Salerno 1, Palermo",
        ),
        ("Presidio Cervello", "Via Trabucco 180, Palermo"),
        ("CTO Palermo", "Via Antonio Cassarà 2, Palermo"),
        (
            "Ospedale Giglio di Cefalù",
            "Contrada Pietrapollastra-Pisciotto, 90015 Cefalù",
        ),
    ],
)
def test_known_facilities_resolve_to_verified_addresses(
    query,
    expected_address,
):
    assert resolve_facility_address(query) == expected_address


def test_unknown_location_is_preserved():
    query = "Via Principe di Palagonia, Palermo"

    assert resolve_facility_address(query) == query


@pytest.mark.parametrize(
    ("query", "expected_address"),
    [
        ("l'ospedale Cervello", "Via Trabucco 180, Palermo"),
        ("alla struttura Villa Sofia", (
            "Presidio Ospedaliero Villa Sofia, Piazza Salerno 1, Palermo"
        )),
        ("il CTO di Palermo", "Via Antonio Cassarà 2, Palermo"),
        (
            "Villa Sofia a Palermo",
            "Presidio Ospedaliero Villa Sofia, Piazza Salerno 1, Palermo",
        ),
    ],
)
def test_natural_facility_names_ignore_articles_and_prepositions(
    query,
    expected_address,
):
    assert resolve_facility_address(query) == expected_address


def test_cto_uses_the_geocodable_official_poi_name():
    assert resolve_facility_geocoding_query("il CTO di Palermo") == (
        "Centro Traumatologico Ortopedico Palermo"
    )


def test_giglio_is_found_inside_a_complete_question():
    facility = find_facility_in_text(
        "Dove si trova il presidio ospedaliero il Giglio e come lo "
        "raggiungo da Palermo?"
    )

    assert facility is not None
    assert facility.canonical_name == (
        "Fondazione Istituto G. Giglio di Cefalù"
    )


def test_giglio_has_verified_coordinates_and_directions_from_palermo():
    facility = resolve_facility("Il Giglio di Cefalù")

    assert facility is not None
    assert facility.coordinates == (14.0125278, 38.02875)
    assert has_documented_general_directions(
        "Palermo",
        "Il Giglio di Cefalù",
    ) is True
    assert resolve_facility(facility.canonical_name) == facility
    assert has_documented_general_directions(
        "Palermo",
        facility.canonical_name,
    ) is True
