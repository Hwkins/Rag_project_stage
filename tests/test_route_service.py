from unittest.mock import Mock, patch

import pytest

from route_service import (
    Coordinates,
    GeocodingResult,
    HeiGITRouteService,
    RouteConfigurationError,
    RouteResult,
    RouteStep,
)


def test_coordinates_use_longitude_latitude_order():
    coordinates = Coordinates(
        longitude=13.335503,
        latitude=38.136149,
    )

    assert coordinates.as_pair() == [13.335503, 38.136149]

def test_route_service_requires_api_key():
    with pytest.raises(
        RouteConfigurationError,
        match="HEIGIT_API_KEY",
    ):
        HeiGITRouteService(api_key="")

def test_geocode_normalizes_heigit_response():
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "features": [
            {
                "properties": {
                    "label": "Piazza Salerno 1, Palermo, PA, Italy",
                    "confidence": 0.8,
                    "locality": "Palermo",
                },
                "geometry": {
                    "coordinates": [13.338636, 38.154775],
                },
            }
        ]
    }

    with patch(
        "route_service.httpx.get",
        return_value=response,
    ) as get:
        results = HeiGITRouteService(
            api_key="test-key",
        ).geocode(
            "Presidio Ospedaliero Villa Sofia, Palermo",
            max_results=3,
        )

    assert results == [
        GeocodingResult(
            label="Piazza Salerno 1, Palermo, PA, Italy",
            coordinates=Coordinates(
                longitude=13.338636,
                latitude=38.154775,
            ),
            confidence=0.8,
            locality="Palermo",
        )
    ]

    assert get.call_args.kwargs["params"] == {
        "text": "Presidio Ospedaliero Villa Sofia, Palermo",
        "size": 3,
    }

def test_get_directions_normalizes_heigit_response():
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "routes": [
            {
                "summary": {
                    "distance": 3050.0,
                    "duration": 420.0,
                },
                "segments": [
                    {
                        "steps": [
                            {
                                "instruction": (
                                    "Avanti su Via Principe di Palagonia"
                                ),
                                "distance": 81.0,
                            },
                            {
                                "instruction": "Arrivo a Via Villa Sofia",
                                "distance": 0.0,
                            },
                        ]
                    }
                ],
            }
        ]
    }

    origin = Coordinates(
        longitude=13.335503,
        latitude=38.136149,
    )
    destination = Coordinates(
        longitude=13.338636,
        latitude=38.154775,
    )

    with patch(
        "route_service.httpx.post",
        return_value=response,
    ) as post:
        result = HeiGITRouteService(
            api_key="test-key",
        ).get_directions(
            origin,
            destination,
        )

    assert result == RouteResult(
        distance_meters=3050.0,
        duration_seconds=420.0,
        steps=(
            RouteStep(
                instruction="Avanti su Via Principe di Palagonia",
                distance_meters=81.0,
            ),
            RouteStep(
                instruction="Arrivo a Via Villa Sofia",
                distance_meters=0.0,
            ),
        ),
    )

    assert post.call_args.kwargs["json"] == {
        "coordinates": [
            [13.335503, 38.136149],
            [13.338636, 38.154775],
        ],
        "instructions": True,
        "language": "it",
    }
