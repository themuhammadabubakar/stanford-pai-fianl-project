"""Graph search, Monte Carlo routing and repeated simulated experiments."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Iterable

from .data import (
    Context,
    Evidence,
    edge_by_id,
    node_by_id,
    raw_features,
)
from .models import mixture_params_for, predict_logistic
from .stats import (
    DistributionParams,
    bayes_update,
    clamp,
    expected_loss,
    mean,
    quantile,
    sigmoid,
    standard_deviation,
)


@dataclass(frozen=True)
class CandidatePath:
    key: str
    node_ids: list[int]
    edge_ids: list[str]
    baseline_min: float
    distance_km: float
    label: str


@dataclass(frozen=True)
class EdgeModel:
    p: float
    normal: DistributionParams
    congested: DistributionParams


def path_key(edge_ids: Iterable[str]) -> str:
    return "|".join(edge_ids)


def build_adjacency(network: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    adjacency: dict[int, list[dict[str, Any]]] = {
        node["id"]: [] for node in network["nodes"]
    }
    for edge in network["edges"]:
        adjacency[edge["from"]].append(edge)
    return adjacency


def shortest_baseline(network: dict[str, Any], origin: int, destination: int) -> float:
    adjacency = build_adjacency(network)
    distance = {node["id"]: math.inf for node in network["nodes"]}
    distance[origin] = 0.0
    visited: set[int] = set()

    while len(visited) < len(network["nodes"]):
        current = -1
        best = math.inf
        for node in network["nodes"]:
            if node["id"] not in visited and distance[node["id"]] < best:
                current = node["id"]
                best = distance[node["id"]]
        if current == -1 or current == destination:
            break
        visited.add(current)
        for edge in adjacency[current]:
            candidate = best + edge["baselineMin"]
            if candidate < distance[edge["to"]]:
                distance[edge["to"]] = candidate
    return distance[destination]


def candidate_paths(
    network: dict[str, Any],
    origin: int,
    destination: int,
    max_paths: int = 6,
    max_depth: int = 9,
) -> list[CandidatePath]:
    if origin == destination:
        return []
    adjacency = build_adjacency(network)
    nodes = node_by_id(network)
    best = shortest_baseline(network, origin, destination)
    if not math.isfinite(best):
        return []
    cap = best * 2.6 + 12.0
    found: list[CandidatePath] = []
    seen: set[str] = set()

    def visit(
        current: int,
        visited: set[int],
        node_ids: list[int],
        edge_ids: list[str],
        cost: float,
        distance_km: float,
    ) -> None:
        if len(found) >= 4000:
            return
        if current == destination:
            key = path_key(edge_ids)
            if key not in seen:
                seen.add(key)
                found.append(
                    CandidatePath(
                        key=key,
                        node_ids=list(node_ids),
                        edge_ids=list(edge_ids),
                        baseline_min=cost,
                        distance_km=distance_km,
                        label=" -> ".join(nodes[node_id]["name"] for node_id in node_ids),
                    )
                )
            return
        if len(edge_ids) >= max_depth:
            return
        for edge in adjacency[current]:
            if edge["to"] in visited:
                continue
            next_cost = cost + edge["baselineMin"]
            if next_cost > cap:
                continue
            visited.add(edge["to"])
            node_ids.append(edge["to"])
            edge_ids.append(edge["id"])
            visit(
                edge["to"],
                visited,
                node_ids,
                edge_ids,
                next_cost,
                distance_km + edge["distanceKm"],
            )
            edge_ids.pop()
            node_ids.pop()
            visited.remove(edge["to"])

    visit(origin, {origin}, [origin], [], 0.0, 0.0)
    return sorted(found, key=lambda path: path.baseline_min)[:max_paths]


def model_edge_models(
    network: dict[str, Any],
    bundle: dict[str, Any],
    context: Context,
    evidence: Evidence,
) -> dict[str, EdgeModel]:
    result: dict[str, EdgeModel] = {}
    for edge in network["edges"]:
        prior = predict_logistic(edge, context, bundle)
        posterior, _ = bayes_update(prior, evidence)
        params = mixture_params_for(edge, bundle)
        result[edge["id"]] = EdgeModel(
            p=posterior,
            normal=params.normal,
            congested=params.congested,
        )
    return result


def truth_edge_models(
    network: dict[str, Any],
    context: Context,
    incident_edges: set[str],
) -> dict[str, EdgeModel]:
    weights = network["meta"]["trueWeights"]
    result: dict[str, EdgeModel] = {}
    for edge in network["edges"]:
        base = sigmoid(
            sum(
                weight * value
                for weight, value in zip(weights, raw_features(edge, context))
            )
        )
        p = clamp(base + 0.35, 0.02, 0.98) if edge["id"] in incident_edges else base
        truth = edge["truth"]
        result[edge["id"]] = EdgeModel(
            p=p,
            normal=DistributionParams(
                mu=truth["normalMu"], sigma=truth["normalSigma"], n=0
            ),
            congested=DistributionParams(
                mu=truth["congestedMu"], sigma=truth["congestedSigma"], n=0
            ),
        )
    return result


def simulate_samples(
    paths: list[CandidatePath],
    edge_models: dict[str, EdgeModel],
    simulations: int,
    seed: int,
) -> dict[str, list[float]]:
    rng = random.Random(seed)
    all_edge_ids = {edge_id for path in paths for edge_id in path.edge_ids}
    uniforms: dict[str, list[float]] = {}
    normals: dict[str, list[float]] = {}
    for edge_id in all_edge_ids:
        uniforms[edge_id] = [rng.random() for _ in range(simulations)]
        normals[edge_id] = [rng.gauss(0.0, 1.0) for _ in range(simulations)]

    samples: dict[str, list[float]] = {}
    for path in paths:
        times: list[float] = []
        for index in range(simulations):
            total = 0.0
            for edge_id in path.edge_ids:
                model = edge_models[edge_id]
                regime = uniforms[edge_id][index] < model.p
                params = model.congested if regime else model.normal
                total += math.exp(params.mu + params.sigma * normals[edge_id][index])
            times.append(total)
        samples[path.key] = times
    return samples


def stats_from_samples(
    samples: list[float],
    deadline: float,
    cost_per_min: float,
    late_penalty_per_min: float,
) -> dict[str, float]:
    m = mean(samples)
    on_time = sum(1 for value in samples if value <= deadline) / max(1, len(samples))
    expected_lateness = mean(max(0.0, value - deadline) for value in samples)
    loss = mean(
        expected_loss(value, deadline, cost_per_min, late_penalty_per_min)
        for value in samples
    )
    return {
        "mean": m,
        "median": quantile(samples, 0.5),
        "standard_deviation": standard_deviation(samples),
        "p75": quantile(samples, 0.75),
        "p90": quantile(samples, 0.9),
        "p95": quantile(samples, 0.95),
        "on_time": on_time,
        "expected_lateness": expected_lateness,
        "expected_loss": loss,
    }


def simulate_routes(
    network: dict[str, Any],
    paths: list[CandidatePath],
    bundle: dict[str, Any],
    context: Context,
    evidence: Evidence,
    deadline: float,
    cost_per_min: float,
    late_penalty_per_min: float,
    simulations: int = 2000,
    seed: int = 424242,
) -> dict[str, Any]:
    edge_models = model_edge_models(network, bundle, context, evidence)
    samples_by_path = simulate_samples(paths, edge_models, simulations, seed)
    routes: list[dict[str, Any]] = []
    for path in paths:
        samples = samples_by_path[path.key]
        stats = stats_from_samples(
            samples, deadline, cost_per_min, late_penalty_per_min
        )
        routes.append(
            {
                "key": path.key,
                "label": path.label,
                "node_ids": path.node_ids,
                "edge_ids": path.edge_ids,
                "baseline_min": path.baseline_min,
                "distance_km": path.distance_km,
                **stats,
                "samples": samples,
            }
        )

    fastest_key = ""
    risk_key = ""
    on_time_key = ""
    fastest = math.inf
    risk = math.inf
    best_on_time = -1.0
    best_on_time_loss = math.inf
    for route in routes:
        if route["mean"] < fastest:
            fastest = route["mean"]
            fastest_key = route["key"]
        if route["expected_loss"] < risk:
            risk = route["expected_loss"]
            risk_key = route["key"]
        if route["on_time"] > best_on_time or (
            route["on_time"] == best_on_time
            and route["expected_loss"] < best_on_time_loss
        ):
            best_on_time = route["on_time"]
            best_on_time_loss = route["expected_loss"]
            on_time_key = route["key"]

    edge_probabilities = {}
    for edge in network["edges"]:
        prior = predict_logistic(edge, context, bundle)
        posterior, _ = bayes_update(prior, evidence)
        edge_probabilities[edge["id"]] = {
            "prior": prior,
            "posterior": posterior,
        }

    return {
        "routes": routes,
        "fastest_key": fastest_key,
        "risk_key": risk_key,
        "on_time_key": on_time_key,
        "edge_probabilities": edge_probabilities,
        "context": context,
        "evidence": evidence,
        "deadline": deadline,
        "simulations": simulations,
    }


def sensitivity_by_deadline(
    network: dict[str, Any],
    bundle: dict[str, Any],
    origin: int,
    destination: int,
    deadlines: list[float],
    context: Context,
    evidence: Evidence,
    cost_per_min: float,
    late_penalty_per_min: float,
    simulations: int = 700,
) -> list[dict[str, Any]]:
    paths = candidate_paths(network, origin, destination)
    rows = []
    for index, deadline in enumerate(deadlines):
        result = simulate_routes(
            network,
            paths,
            bundle,
            context,
            evidence,
            deadline,
            cost_per_min,
            late_penalty_per_min,
            simulations,
            9000 + index * 37,
        )
        risk_route = next(
            route for route in result["routes"] if route["key"] == result["risk_key"]
        )
        fast_route = next(
            route for route in result["routes"] if route["key"] == result["fastest_key"]
        )
        diff = risk_route["expected_loss"] - fast_route["expected_loss"]
        rows.append(
            {
                "deadline": deadline,
                "risk_loss": risk_route["expected_loss"],
                "fastest_loss": fast_route["expected_loss"],
                "risk_on_time": risk_route["on_time"],
                "fastest_on_time": fast_route["on_time"],
                "risk_label": risk_route["label"],
                "fastest_label": fast_route["label"],
                "winner": (
                    "Tie"
                    if abs(diff) < 0.005
                    else "Risk-aware"
                    if diff < 0
                    else "Fastest average"
                ),
            }
        )
    return rows


SCENARIOS = [
    {
        "id": "normal",
        "label": "Normal traffic",
        "description": "Midday, dry, no market activity and no special event.",
        "context": Context(hour=12, day_of_week=2),
        "evidence": Evidence(),
        "incident_count": 0,
    },
    {
        "id": "rush",
        "label": "Rush hour",
        "description": "Evening peak on a weekday.",
        "context": Context(hour=17, day_of_week=2, rush_hour=True),
        "evidence": Evidence(),
        "incident_count": 0,
    },
    {
        "id": "rain",
        "label": "Heavy rain",
        "description": "Wet roads with a heavy-rain report.",
        "context": Context(hour=12, day_of_week=2, rain=True, month=8),
        "evidence": Evidence(heavy_rain=True),
        "incident_count": 0,
    },
    {
        "id": "market",
        "label": "Market day",
        "description": "Market-day traffic with a congestion report.",
        "context": Context(hour=12, day_of_week=2, market_day=True),
        "evidence": Evidence(market_report=True),
        "incident_count": 0,
    },
    {
        "id": "harmattan",
        "label": "Harmattan haze",
        "description": "Dry-season dust cuts visibility on open corridors.",
        "context": Context(hour=10, day_of_week=2, month=12, harmattan=True),
        "evidence": Evidence(rider_report=True),
        "incident_count": 0,
    },
    {
        "id": "sallah",
        "label": "Sallah / Durbar",
        "description": "Event closures and crowd diversions around the palace.",
        "context": Context(
            hour=10,
            day_of_week=2,
            market_day=True,
            sallah=True,
            friday_prayer=True,
        ),
        "evidence": Evidence(market_report=True, rider_report=True),
        "incident_count": 0,
    },
    {
        "id": "night",
        "label": "Night + Harmattan",
        "description": "Low visibility, unlit approaches and heavy trucks after dusk.",
        "context": Context(hour=21, day_of_week=2, month=1, harmattan=True),
        "evidence": Evidence(rider_report=True),
        "incident_count": 0,
    },
    {
        "id": "fuelqueue",
        "label": "Fuel queue spillover",
        "description": "Queues outside filling stations block an arterial lane.",
        "context": Context(
            hour=8,
            day_of_week=2,
            rush_hour=True,
            fuel_queue=True,
            checkpoint_active=True,
        ),
        "evidence": Evidence(rider_report=True, obstruction=True),
        "incident_count": 1,
    },
    {
        "id": "roadworks",
        "label": "Roadworks",
        "description": "A construction zone pinches a multi-lane road into single file.",
        "context": Context(hour=14, day_of_week=2, roadwork=True),
        "evidence": Evidence(obstruction=True),
        "incident_count": 1,
    },
    {
        "id": "severe",
        "label": "Severe congestion",
        "description": "Rush hour, rain, market day, Harmattan and one incident.",
        "context": Context(
            hour=17,
            day_of_week=2,
            rain=True,
            market_day=True,
            rush_hour=True,
            harmattan=True,
            month=11,
            roadwork=True,
            fuel_queue=True,
            checkpoint_active=True,
        ),
        "evidence": Evidence(
            heavy_rain=True,
            market_report=True,
            rider_report=True,
            obstruction=True,
        ),
        "incident_count": 1,
    },
    {
        "id": "incidents",
        "label": "Multiple incidents",
        "description": "Two obstruction reports and a rider report.",
        "context": Context(hour=12, day_of_week=2, checkpoint_active=True),
        "evidence": Evidence(rider_report=True, obstruction=True),
        "incident_count": 2,
    },
]


def _choose_incident_edges(
    rng: random.Random, paths: list[CandidatePath], count: int
) -> set[str]:
    all_edges = sorted({edge_id for path in paths for edge_id in path.edge_ids})
    if count <= 0 or not all_edges:
        return set()
    return set(rng.sample(all_edges, min(count, len(all_edges))))


def _interval(values: list[float]) -> tuple[float, float, float]:
    m = mean(values)
    half = 1.96 * standard_deviation(values) / math.sqrt(max(1, len(values)))
    return m, m - half, m + half


def run_experiments(
    network: dict[str, Any],
    bundle: dict[str, Any],
    origin: int,
    destination: int,
    deadline: float,
    cost_per_min: float,
    late_penalty_per_min: float,
    trials: int = 20,
    simulations: int = 500,
) -> list[dict[str, Any]]:
    paths = candidate_paths(network, origin, destination)
    results = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        values = {
            "fastest": {"on_time": [], "lateness": [], "loss": [], "times": [], "labels": []},
            "risk": {"on_time": [], "lateness": [], "loss": [], "times": [], "labels": []},
            "on_time": {"on_time": [], "lateness": [], "loss": [], "times": [], "labels": []},
        }
        for trial in range(trials):
            incident_rng = random.Random(70000 + scenario_index * 1000 + trial)
            incidents = _choose_incident_edges(
                incident_rng, paths, scenario["incident_count"]
            )
            model_result = simulate_routes(
                network,
                paths,
                bundle,
                scenario["context"],
                scenario["evidence"],
                deadline,
                cost_per_min,
                late_penalty_per_min,
                simulations,
                100000 + scenario_index * 1000 + trial * 17,
            )
            chosen = {
                "fastest": next(
                    route
                    for route in model_result["routes"]
                    if route["key"] == model_result["fastest_key"]
                ),
                "risk": next(
                    route
                    for route in model_result["routes"]
                    if route["key"] == model_result["risk_key"]
                ),
                "on_time": next(
                    route
                    for route in model_result["routes"]
                    if route["key"] == model_result["on_time_key"]
                ),
            }
            unique = {route["key"]: route for route in chosen.values()}
            actual_paths = [
                CandidatePath(
                    key=route["key"],
                    node_ids=route["node_ids"],
                    edge_ids=route["edge_ids"],
                    baseline_min=route["baseline_min"],
                    distance_km=route["distance_km"],
                    label=route["label"],
                )
                for route in unique.values()
            ]
            actual_samples = simulate_samples(
                actual_paths,
                truth_edge_models(network, scenario["context"], incidents),
                simulations,
                200000 + scenario_index * 1000 + trial * 31,
            )
            for strategy, route in chosen.items():
                samples = actual_samples[route["key"]]
                stats = stats_from_samples(
                    samples, deadline, cost_per_min, late_penalty_per_min
                )
                values[strategy]["on_time"].append(stats["on_time"])
                values[strategy]["lateness"].append(stats["expected_lateness"])
                values[strategy]["loss"].append(stats["expected_loss"])
                values[strategy]["times"].extend(samples)
                values[strategy]["labels"].append(route["label"])

        labels = [
            "Fastest average",
            "Lowest expected loss",
            "Highest on-time probability",
        ]
        strategies = []
        for index, strategy in enumerate(("fastest", "risk", "on_time")):
            on_time_mean, on_time_low, on_time_high = _interval(
                values[strategy]["on_time"]
            )
            loss_mean, loss_low, loss_high = _interval(values[strategy]["loss"])
            strategies.append(
                {
                    "strategy": strategy,
                    "label": labels[index],
                    "mean_on_time": on_time_mean,
                    "on_time_low": on_time_low,
                    "on_time_high": on_time_high,
                    "mean_lateness": mean(values[strategy]["lateness"]),
                    "mean_loss": loss_mean,
                    "loss_low": loss_low,
                    "loss_high": loss_high,
                    "p90": quantile(values[strategy]["times"], 0.9),
                    "route_label": values[strategy]["labels"][-1]
                    if values[strategy]["labels"]
                    else "",
                }
            )
        results.append(
            {
                "scenario_id": scenario["id"],
                "scenario_label": scenario["label"],
                "description": scenario["description"],
                "trials": trials,
                "strategies": strategies,
            }
        )
    return results
