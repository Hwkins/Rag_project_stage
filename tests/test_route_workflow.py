from unittest.mock import Mock, call, patch

from route_service import (
    Coordinates,
    GeocodingResult,
    RouteResult,
    RouteStep,
)
from route_workflow import (
    AmbiguousLocationError,
    RoutePlan,
    build_route_ambiguity_result,
    build_route_chat_result,
    plan_route,
)


def test_plan_route_coordinates_geocoding_and_directions():
    service = Mock()

    origin = GeocodingResult(
        label="Via Principe di Palagonia, Palermo",
        coordinates=Coordinates(13.335503, 38.136149),
        confidence=0.8,
    )
    destination = GeocodingResult(
        label="Piazza Salerno 1, Palermo",
        coordinates=Coordinates(13.338636, 38.154775),
        confidence=0.8,
    )
    directions = RouteResult(
        distance_meters=3050.0,
        duration_seconds=420.0,
        steps=(
            RouteStep(
                instruction="Arrivo a Via Villa Sofia",
                distance_meters=0.0,
            ),
        ),
    )

    service.geocode.side_effect = [
        [origin],
        [destination],
    ]
    service.get_directions.return_value = directions

    plan = plan_route(
        "Via Principe di Palagonia, Palermo",
        "Piazza Salerno 1, Palermo",
        service=service,
    )

    assert plan.origin == origin
    assert plan.destination == destination
    assert plan.directions == directions

    assert service.geocode.call_args_list == [
        call(
            "Via Principe di Palagonia, Palermo",
            max_results=3,
        ),
        call(
            "Piazza Salerno 1, Palermo",
            max_results=3,
        ),
    ]
    service.get_directions.assert_called_once_with(
        origin.coordinates,
        destination.coordinates,
    )


def test_plan_route_resolves_known_facility_before_geocoding():
    service = Mock()
    origin = GeocodingResult(
        label="Via Principe di Palagonia, Palermo",
        coordinates=Coordinates(13.335503, 38.136149),
        confidence=0.8,
    )
    destination = GeocodingResult(
        label="Piazza Salerno 1, Palermo",
        coordinates=Coordinates(13.338636, 38.154775),
        confidence=0.8,
        locality="Palermo",
    )
    nearby_destination = GeocodingResult(
        label="Piazza Salerno 1a, Palermo",
        coordinates=Coordinates(13.338700, 38.154800),
        confidence=0.8,
        locality="Palermo",
    )
    service.geocode.side_effect = [
        [origin],
        [destination, nearby_destination],
    ]
    service.get_directions.return_value = RouteResult(
        distance_meters=3050.0,
        duration_seconds=420.0,
        steps=(),
    )

    plan_route(
        "Via Principe di Palagonia, Palermo",
        "Villa Sofia Palermo",
        service=service,
    )

    assert service.geocode.call_args_list == [
        call(
            "Via Principe di Palagonia, Palermo",
            max_results=3,
        ),
        call(
            "Piazza Salerno 1, Palermo",
            max_results=3,
        ),
    ]


def test_plan_route_prefers_origin_in_destination_locality():
    service = Mock()
    palermo_origin = GeocodingResult(
        label="Via Principe di Palagonia, Palermo",
        coordinates=Coordinates(13.335503, 38.136149),
        confidence=1.0,
        locality="Palermo",
    )
    palagonia_origin = GeocodingResult(
        label="Via Principe di Palagonia, Palagonia",
        coordinates=Coordinates(14.742537, 37.326465),
        confidence=1.0,
        locality="Palagonia",
    )
    destination = GeocodingResult(
        label="Piazza Salerno 1, Palermo",
        coordinates=Coordinates(13.338636, 38.154775),
        confidence=0.8,
        locality="Palermo",
    )
    service.geocode.side_effect = [
        [palermo_origin, palagonia_origin],
        [destination],
    ]
    service.get_directions.return_value = RouteResult(
        distance_meters=3050.0,
        duration_seconds=420.0,
        steps=(),
    )

    plan = plan_route(
        "via Principe di Palagonia",
        "Villa Sofia",
        service=service,
        prefer_destination_locality=True,
    )

    assert plan.origin == palermo_origin
    service.get_directions.assert_called_once_with(
        palermo_origin.coordinates,
        destination.coordinates,
    )


def test_plan_route_retries_origin_with_destination_locality():
    service = Mock()
    unrelated_origin = GeocodingResult(
        label="Via della Libertà, Paternò, CT, Italy",
        coordinates=Coordinates(14.907853, 37.569524),
        confidence=1.0,
        locality="Paternò",
    )
    destination = GeocodingResult(
        label="Centro Traumatologico Ortopedico, Palermo, PA, Italy",
        coordinates=Coordinates(13.340572, 38.151407),
        confidence=1.0,
        locality="Palermo",
    )
    palermo_origin = GeocodingResult(
        label="Via della Libertà, Palermo, PA, Italy",
        coordinates=Coordinates(13.353982, 38.127575),
        confidence=1.0,
        locality="Palermo",
    )
    service.geocode.side_effect = [
        [unrelated_origin],
        [destination],
        [palermo_origin],
    ]
    service.get_directions.return_value = RouteResult(
        distance_meters=3000.0,
        duration_seconds=420.0,
        steps=(),
    )

    plan = plan_route(
        "Via della Libertà",
        "il CTO di Palermo",
        service=service,
        prefer_destination_locality=True,
    )

    assert plan.origin == palermo_origin
    assert plan.destination == destination
    assert service.geocode.call_args_list == [
        call("Via della Libertà", max_results=3),
        call(
            "Centro Traumatologico Ortopedico Palermo",
            max_results=3,
        ),
        call("Via della Libertà, Palermo", max_results=3),
    ]


def test_plan_route_uses_verified_giglio_coordinates():
    service = Mock()
    origin = GeocodingResult(
        label="Via Roma 1, Palermo, PA, Italy",
        coordinates=Coordinates(13.36, 38.12),
        confidence=1.0,
        locality="Palermo",
    )
    service.geocode.return_value = [origin]
    service.get_directions.return_value = RouteResult(
        distance_meters=70000.0,
        duration_seconds=3600.0,
        steps=(),
    )

    plan = plan_route(
        "Via Roma 1, Palermo",
        "Il Giglio di Cefalù",
        service=service,
    )

    assert plan.destination.label.startswith(
        "Fondazione Istituto G. Giglio di Cefalù"
    )
    assert plan.destination.coordinates == Coordinates(
        14.0125278,
        38.02875,
    )
    service.geocode.assert_called_once_with(
        "Via Roma 1, Palermo",
        max_results=3,
    )


def test_plan_route_prefers_city_explicitly_written_after_street():
    service = Mock()
    palermo_origin = GeocodingResult(
        label="Via Simone Cuccia, Palermo, PA, Italy",
        coordinates=Coordinates(13.343865, 38.14009),
        confidence=1.0,
        locality="Palermo",
    )
    mezzojuso_origin = GeocodingResult(
        label="Via Simone Cuccia, Mezzojuso, PA, Italy",
        coordinates=Coordinates(13.464588, 37.865503),
        confidence=1.0,
        locality="Mezzojuso",
    )
    destination = GeocodingResult(
        label="Piazza Salerno 1, Palermo",
        coordinates=Coordinates(13.338636, 38.154775),
        confidence=0.8,
        locality="Palermo",
    )
    service.geocode.side_effect = [
        [palermo_origin, mezzojuso_origin],
        [destination],
    ]
    service.get_directions.return_value = RouteResult(
        distance_meters=2500.0,
        duration_seconds=360.0,
        steps=(),
    )

    plan = plan_route(
        "Via Simone Cuccia Palermo",
        "Villa Sofia",
        service=service,
    )

    assert plan.origin == palermo_origin


def test_build_route_chat_result_formats_summary_and_steps():
    plan = RoutePlan(
        origin=GeocodingResult(
            label="Via Principe di Palagonia, Palermo",
            coordinates=Coordinates(13.335503, 38.136149),
            confidence=0.8,
        ),
        destination=GeocodingResult(
            label="Piazza Salerno 1, Palermo",
            coordinates=Coordinates(13.338636, 38.154775),
            confidence=0.8,
        ),
        directions=RouteResult(
            distance_meters=3050.0,
            duration_seconds=420.0,
            steps=(
                RouteStep(
                    instruction="Prosegui su Via Principe di Palagonia",
                    distance_meters=81.0,
                ),
                RouteStep(
                    instruction="Arrivo a Via Villa Sofia",
                    distance_meters=0.0,
                ),
            ),
        ),
    )

    with patch(
        "route_workflow.generate_route_summary",
        return_value="Ho calcolato il percorso richiesto.",
    ) as generate_summary:
        result = build_route_chat_result(
            plan,
            "Come raggiungo Villa Sofia?",
        )

    assert result["status"] == "answered"
    assert result["is_relevant"] is True
    assert result["distances"] == []
    assert result["answer"].startswith(
        "Ho calcolato il percorso richiesto."
    )
    assert "3,05 km" in result["answer"]
    assert "7 minuti" in result["answer"]
    assert "1. Prosegui su Via Principe di Palagonia" in result["answer"]
    assert "2. Arrivo a Via Villa Sofia" in result["answer"]
    assert result["sources"] == [
        {
            "label": (
                "Percorso calcolato con openrouteservice "
                "e dati OpenStreetMap"
            ),
            "url": "https://openrouteservice.org/",
            "type": "web",
        }
    ]
    generate_summary.assert_called_once_with(
        "Come raggiungo Villa Sofia?",
        plan,
    )


def test_route_ambiguity_becomes_a_clarification():
    candidates = [
        GeocodingResult(
            label="Via Roma, Palermo",
            coordinates=Coordinates(13.3, 38.1),
            confidence=1.0,
            locality="Palermo",
        ),
        GeocodingResult(
            label="Via Roma, Monreale",
            coordinates=Coordinates(13.2, 38.0),
            confidence=1.0,
            locality="Monreale",
        ),
    ]

    result = build_route_ambiguity_result(
        AmbiguousLocationError("partenza", candidates)
    )

    assert result["status"] == "missing_information"
    assert result["is_relevant"] is True
    assert "punto di partenza" in result["answer"]
    assert "città e numero civico" in result["answer"]
