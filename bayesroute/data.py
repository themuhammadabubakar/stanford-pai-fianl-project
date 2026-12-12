# Load the synthetic BayesRoute data and build feature vectors.

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "app"

FEATURE_NAMES = [
    "bias",
    "rushHour",
    "rain",
    "marketDay",
    "weekend",
    "marketRoad",
    "secondaryRoad",
    "arterialRoad",
    "hourSin",
    "hourCos",
    "roadSusceptibility",
    "ancientCity",
    "kekeCluster",
    "harmattanHaze",
    "gullyWashout",
    "heavyTruck",
    "checkpoint",
    "roadsideTrading",
    "contraflow",
    "speedBumps",
    "eventClosure",
    "unlitApproach",
    "fuelQueue",
    "fridayPrayer",
    "mixedMode",
    "junctionComplexity",
    "roadwork",
    "lightingDeficit",
    "night",
    "schoolRun",
    "businessWave",
    "marketDayXMarketRoad",
    "rainXGully",
    "rainXSusceptibility",
    "harmattanXExposure",
    "nightXUnlit",
    "eventXCentral",
    "fuelQueueXArterial",
    "checkpointXRush",
    "kekeXMixedMode",
    "truckXWet",
    "tradingXMarket",
]


@dataclass(frozen=True)
class Context:
    """The observable conditions for one trip."""

    hour: int
    day_of_week: int = 2
    weekend: bool = False
    rain: bool = False
    market_day: bool = False
    rush_hour: bool = False
    month: int = 6
    harmattan: bool = False
    sallah: bool = False
    friday_prayer: bool = False
    roadwork: bool = False
    fuel_queue: bool = False
    checkpoint_active: bool = False


@dataclass(frozen=True)
class Evidence:
    """Reports that can update the congestion probability."""

    heavy_rain: bool = False
    market_report: bool = False
    rider_report: bool = False
    obstruction: bool = False


def _read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_network(path: str | Path | None = None) -> dict[str, Any]:
    """Load the synthetic road network."""

    return _read_json(path or APP_DIR / "bayesroute-network.json")


def load_observations(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the simulated road traversals."""

    payload = _read_json(path or APP_DIR / "bayesroute-observations.json")
    return payload["rows"]


def load_js_models(path: str | Path | None = None) -> dict[str, Any]:
    """Load the models trained by the Node generator.

    The Streamlit dashboard uses these for fast start-up. The ``models`` module
    can also train the same kind of models from scratch in Python.
    """

    return _read_json(path or APP_DIR / "bayesroute-models.json")


def edge_by_id(network: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {edge["id"]: edge for edge in network["edges"]}


def node_by_id(network: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {node["id"]: node for node in network["nodes"]}


def _trait(edge: dict[str, Any], name: str) -> float:
    traits = edge.get("traits", {})
    return float(traits.get(name, 0.0))


def raw_features(edge: dict[str, Any], context: Context) -> list[float]:
    """Return the same 42 features used by the React app and the generator."""

    market_road = 1.0 if edge["category"] == "market" else 0.0
    secondary_road = 1.0 if edge["category"] == "secondary" else 0.0
    arterial_road = 1.0 if edge["category"] == "arterial" else 0.0
    angle = 2.0 * 3.141592653589793 * (context.hour - 6) / 24.0
    night = 1.0 if context.hour < 6 or context.hour >= 19 else 0.0
    school_run = 1.0 if context.hour in (7, 8, 15, 16) else 0.0
    business_wave = 1.0 if context.hour in (8, 9, 10, 16, 17, 18) else 0.0
    friday_prayer = (
        _trait(edge, "eventSensitivity") if context.friday_prayer else 0.0
    )
    harmattan_haze = (
        _trait(edge, "harmattanExposure") if context.harmattan else 0.0
    )
    gully_washout = (
        _trait(edge, "gullyRisk") if context.rain else 0.1 * _trait(edge, "gullyRisk")
    )
    event_closure = (
        _trait(edge, "eventSensitivity") if context.sallah else 0.0
    )
    fuel_queue = (
        _trait(edge, "fuelQueue") if context.fuel_queue else 0.05 * _trait(edge, "fuelQueue")
    )
    roadwork = (
        _trait(edge, "roadworkRisk")
        if context.roadwork
        else 0.05 * _trait(edge, "roadworkRisk")
    )
    checkpoint = (
        _trait(edge, "checkpoint")
        if context.checkpoint_active
        else 0.1 * _trait(edge, "checkpoint")
    )
    unlit_approach = (
        _trait(edge, "unlitApproach") if night else 0.1 * _trait(edge, "unlitApproach")
    )
    return [
        1.0,
        1.0 if context.rush_hour else 0.0,
        1.0 if context.rain else 0.0,
        1.0 if context.market_day else 0.0,
        1.0 if context.weekend else 0.0,
        market_road,
        secondary_road,
        arterial_road,
        math.sin(angle),
        math.cos(angle),
        float(edge["susceptibility"]),
        _trait(edge, "ancientCity"),
        _trait(edge, "kekeCluster"),
        harmattan_haze,
        gully_washout,
        _trait(edge, "heavyTruck"),
        checkpoint,
        _trait(edge, "roadsideTrading"),
        _trait(edge, "contraflow"),
        _trait(edge, "speedBumps"),
        event_closure,
        unlit_approach,
        fuel_queue,
        friday_prayer,
        _trait(edge, "mixedMode"),
        _trait(edge, "junctionComplexity"),
        roadwork,
        1.0 - _trait(edge, "lightingQuality"),
        night,
        school_run,
        business_wave,
        1.0 if context.market_day and market_road else 0.0,
        _trait(edge, "gullyRisk") if context.rain else 0.0,
        float(edge["susceptibility"]) if context.rain else 0.0,
        _trait(edge, "harmattanExposure") if context.harmattan else 0.0,
        _trait(edge, "unlitApproach") if night else 0.0,
        _trait(edge, "eventSensitivity") if context.sallah else 0.0,
        1.0 if context.fuel_queue and edge["category"] == "arterial" else 0.0,
        _trait(edge, "checkpoint")
        if context.checkpoint_active and context.rush_hour
        else 0.0,
        _trait(edge, "kekeCluster") * _trait(edge, "mixedMode"),
        _trait(edge, "heavyTruck") if context.rain else 0.0,
        _trait(edge, "roadsideTrading") if context.market_day else 0.0,
    ]


def observation_context(row: dict[str, Any]) -> Context:
    return Context(
        hour=int(row["hour"]),
        day_of_week=int(row["dayOfWeek"]),
        weekend=bool(row["weekend"]),
        rain=bool(row["rain"]),
        market_day=bool(row["marketDay"]),
        rush_hour=bool(row["rushHour"]),
        month=int(row.get("month", 6)),
        harmattan=bool(row.get("harmattan", False)),
        sallah=bool(row.get("sallah", False)),
        friday_prayer=bool(row.get("fridayPrayer", False)),
        roadwork=bool(row.get("roadwork", False)),
        fuel_queue=bool(row.get("fuelQueue", False)),
        checkpoint_active=bool(row.get("checkpointActive", False)),
    )
