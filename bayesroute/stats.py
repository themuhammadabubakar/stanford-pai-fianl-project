"""Probability, mixture and Bayesian-update helpers.

Only the Python standard library is used. The formulas match the TypeScript
implementation in ``app/bayesroute-core.ts``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .data import Evidence


@dataclass(frozen=True)
class DistributionParams:
    mu: float
    sigma: float
    n: int = 0


@dataclass(frozen=True)
class MixtureParams:
    normal: DistributionParams
    congested: DistributionParams
    p: float


EVIDENCE_ITEMS = [
    {
        "key": "heavy_rain",
        "label": "Heavy rain report",
        "p_given_congested": 0.8,
        "p_given_normal": 0.2,
    },
    {
        "key": "market_report",
        "label": "Market congestion report",
        "p_given_congested": 0.75,
        "p_given_normal": 0.25,
    },
    {
        "key": "rider_report",
        "label": "Rider reports traffic",
        "p_given_congested": 0.7,
        "p_given_normal": 0.3,
    },
    {
        "key": "obstruction",
        "label": "Road obstruction report",
        "p_given_congested": 0.85,
        "p_given_normal": 0.15,
    },
]


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / max(1, len(values))


def standard_deviation(values: Iterable[float]) -> float:
    values = list(values)
    m = mean(values)
    return math.sqrt(mean((value - m) ** 2 for value in values))


def quantile(values: Iterable[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = clamp(q, 0.0, 1.0) * (len(ordered) - 1)
    lo = int(math.floor(position))
    hi = int(math.ceil(position))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def lognormal_pdf(x: float, mu: float, sigma: float) -> float:
    if x <= 0 or sigma <= 0:
        return 0.0
    z = (math.log(x) - mu) / sigma
    return (1.0 / (x * sigma * math.sqrt(2.0 * math.pi))) * math.exp(-0.5 * z * z)


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def mixture_pdf(x: float, params: MixtureParams) -> float:
    return (
        (1.0 - params.p) * lognormal_pdf(x, params.normal.mu, params.normal.sigma)
        + params.p * lognormal_pdf(x, params.congested.mu, params.congested.sigma)
    )


def mixture_cdf(x: float, params: MixtureParams) -> float:
    if x <= 0:
        return 0.0
    normal_part = normal_cdf((math.log(x) - params.normal.mu) / params.normal.sigma)
    congested_part = normal_cdf(
        (math.log(x) - params.congested.mu) / params.congested.sigma
    )
    return (1.0 - params.p) * normal_part + params.p * congested_part


def mixture_quantile(q: float, params: MixtureParams) -> float:
    normal_mean = math.exp(params.normal.mu + params.normal.sigma**2 / 2.0)
    congested_mean = math.exp(params.congested.mu + params.congested.sigma**2 / 2.0)
    hi = max(60.0, 4.0 * ((1.0 - params.p) * normal_mean + params.p * congested_mean))
    lo = 0.0
    for _ in range(70):
        mid = (lo + hi) / 2.0
        if mixture_cdf(mid, params) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def mixture_stats(params: MixtureParams) -> dict[str, float]:
    mean_normal = math.exp(params.normal.mu + params.normal.sigma**2 / 2.0)
    mean_congested = math.exp(params.congested.mu + params.congested.sigma**2 / 2.0)
    second_normal = math.exp(2.0 * params.normal.mu + 2.0 * params.normal.sigma**2)
    second_congested = math.exp(
        2.0 * params.congested.mu + 2.0 * params.congested.sigma**2
    )
    m = (1.0 - params.p) * mean_normal + params.p * mean_congested
    second = (1.0 - params.p) * second_normal + params.p * second_congested
    return {
        "mean": m,
        "standard_deviation": math.sqrt(max(0.0, second - m * m)),
        "median": mixture_quantile(0.5, params),
        "p75": mixture_quantile(0.75, params),
        "p90": mixture_quantile(0.9, params),
        "p95": mixture_quantile(0.95, params),
    }


def fit_lognormal(values: Iterable[float]) -> DistributionParams:
    """Maximum likelihood fit for a log-normal distribution."""

    logs = [math.log(value) for value in values if value > 0]
    if not logs:
        return DistributionParams(mu=0.0, sigma=0.1, n=0)
    mu = mean(logs)
    sigma = max(0.02, standard_deviation(logs))
    return DistributionParams(mu=mu, sigma=sigma, n=len(logs))


def mixture_log_likelihood(values: Iterable[float], params: MixtureParams) -> float:
    return sum(math.log(mixture_pdf(value, params) + 1e-12) for value in values)


def bayes_update(prior: float, evidence: Evidence) -> tuple[float, list[dict[str, float | str]]]:
    """Update P(congested) one report at a time.

    The reports are treated as conditionally independent. This is a documented
    modelling assumption, not a claim about real report sources.
    """

    current = clamp(prior, 0.001, 0.999)
    steps: list[dict[str, float | str]] = []
    for item in EVIDENCE_ITEMS:
        if not getattr(evidence, item["key"]):
            continue
        p_c = item["p_given_congested"]
        p_n = item["p_given_normal"]
        marginal = p_c * current + p_n * (1.0 - current)
        posterior = (p_c * current) / marginal
        steps.append(
            {
                "label": item["label"],
                "prior": current,
                "p_given_congested": p_c,
                "p_given_normal": p_n,
                "marginal": marginal,
                "posterior": posterior,
            }
        )
        current = posterior
    return current, steps


def expected_loss(
    travel_min: float,
    deadline_min: float,
    cost_per_min: float,
    late_penalty_per_min: float,
) -> float:
    return cost_per_min * travel_min + late_penalty_per_min * max(
        0.0, travel_min - deadline_min
    )
