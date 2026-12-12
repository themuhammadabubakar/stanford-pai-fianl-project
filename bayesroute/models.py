"""Logistic regression, a small neural network, MLE and evaluation.

I used only the Python standard library so the tests
and demo run without NumPy, SciPy, pandas or scikit-learn. The submitted React
site contains the same ideas in TypeScript.
"""

from __future__ import annotations

import math
import random
from typing import Any, Iterable

from .data import (
    FEATURE_NAMES,
    Context,
    edge_by_id,
    observation_context,
    raw_features,
)
from .stats import (
    DistributionParams,
    MixtureParams,
    mean,
    sigmoid,
    standard_deviation,
)


def standardise(
    x: list[float], feature_mean: list[float], feature_std: list[float]
) -> list[float]:
    return [
        (value - feature_mean[index]) / feature_std[index]
        for index, value in enumerate(x)
    ]


def predict_logistic(edge: dict[str, Any], context: Context, bundle: dict[str, Any]) -> float:
    x = standardise(
        raw_features(edge, context), bundle["feature_mean"], bundle["feature_std"]
    )
    z = sum(weight * value for weight, value in zip(bundle["logistic"]["weights"], x))
    return sigmoid(z)


def predict_mlp(edge: dict[str, Any], context: Context, bundle: dict[str, Any]) -> float:
    x = standardise(
        raw_features(edge, context), bundle["feature_mean"], bundle["feature_std"]
    )
    hidden = [
        math.tanh(sum(weight * value for weight, value in zip(row, x)) + bias)
        for row, bias in zip(bundle["mlp"]["w1"], bundle["mlp"]["b1"])
    ]
    return sigmoid(
        sum(weight * value for weight, value in zip(bundle["mlp"]["w2"], hidden))
        + bundle["mlp"]["b2"]
    )


def mixture_params_for(edge: dict[str, Any], bundle: dict[str, Any]) -> MixtureParams:
    fitted = bundle["mle_by_road"].get(edge["id"])
    if fitted is None:
        fitted = bundle["fallback"][edge["category"]]
    return MixtureParams(
        normal=fitted["normal"],
        congested=fitted["congested"],
        p=float(fitted["p"]),
    )


def _feature_matrix(
    rows: Iterable[dict[str, Any]], network: dict[str, Any]
) -> list[list[float]]:
    edges = edge_by_id(network)
    return [
        raw_features(edges[row["roadId"]], observation_context(row))
        for row in rows
    ]


def split_by_road(
    network: dict[str, Any], rows: list[dict[str, Any]], every: int = 5
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    test_ids = [
        edge["id"] for index, edge in enumerate(network["edges"]) if index % every == every - 1
    ]
    test_set = set(test_ids)
    train_rows = [row for row in rows if row["roadId"] not in test_set]
    test_rows = [row for row in rows if row["roadId"] in test_set]
    return train_rows, test_rows, test_ids


def train_logistic(
    raw_x: list[list[float]],
    y: list[int],
    epochs: int = 400,
    learning_rate: float = 0.6,
    l2: float = 0.01,
) -> dict[str, Any]:
    feature_mean = [0.0] + [
        mean([x[j] for x in raw_x]) for j in range(1, len(FEATURE_NAMES))
    ]
    feature_std = [1.0] + [
        max(1e-9, standard_deviation([x[j] for x in raw_x]))
        for j in range(1, len(FEATURE_NAMES))
    ]
    x_rows = [standardise(x, feature_mean, feature_std) for x in raw_x]
    weights = [0.0 for _ in FEATURE_NAMES]
    loss_curve: list[dict[str, float]] = []

    for epoch in range(epochs):
        grad = [0.0 for _ in FEATURE_NAMES]
        loss = 0.0
        for x, target in zip(x_rows, y):
            p = sigmoid(sum(weight * value for weight, value in zip(weights, x)))
            error = p - target
            for j in range(len(weights)):
                grad[j] += error * x[j]
            loss -= target * math.log(p + 1e-12) + (1 - target) * math.log(
                1 - p + 1e-12
            )
        for j in range(len(weights)):
            grad[j] = grad[j] / len(x_rows) + l2 * weights[j]
            weights[j] -= learning_rate * grad[j]
        if epoch % 10 == 0:
            loss_curve.append({"epoch": epoch, "loss": loss / len(x_rows)})

    return {
        "weights": weights,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "loss_curve": loss_curve,
    }


def train_mlp(
    raw_x: list[list[float]],
    y: list[int],
    hidden: int = 8,
    epochs: int = 100,
    learning_rate: float = 0.15,
    l2: float = 0.0005,
    seed: int = 20261203,
) -> dict[str, Any]:
    rng = random.Random(seed ^ 0x5F356495)
    feature_mean = [0.0] + [
        mean([x[j] for x in raw_x]) for j in range(1, len(FEATURE_NAMES))
    ]
    feature_std = [1.0] + [
        max(1e-9, standard_deviation([x[j] for x in raw_x]))
        for j in range(1, len(FEATURE_NAMES))
    ]
    x_rows = [standardise(x, feature_mean, feature_std) for x in raw_x]

    w1 = [
        [rng.gauss(0.0, math.sqrt(1.0 / len(FEATURE_NAMES))) for _ in FEATURE_NAMES]
        for _ in range(hidden)
    ]
    b1 = [0.0 for _ in range(hidden)]
    w2 = [rng.gauss(0.0, math.sqrt(1.0 / hidden)) for _ in range(hidden)]
    b2 = 0.0
    loss_curve: list[dict[str, float]] = []

    for epoch in range(epochs):
        gw1 = [[0.0 for _ in FEATURE_NAMES] for _ in range(hidden)]
        gb1 = [0.0 for _ in range(hidden)]
        gw2 = [0.0 for _ in range(hidden)]
        gb2 = 0.0
        loss = 0.0

        for x, target in zip(x_rows, y):
            h = [
                math.tanh(sum(weight * value for weight, value in zip(w1[j], x)) + b1[j])
                for j in range(hidden)
            ]
            p = sigmoid(sum(weight * value for weight, value in zip(w2, h)) + b2)
            dz = p - target
            loss -= target * math.log(p + 1e-12) + (1 - target) * math.log(
                1 - p + 1e-12
            )
            for j in range(hidden):
                gw2[j] += dz * h[j]
                dh = dz * w2[j] * (1.0 - h[j] * h[j])
                gb1[j] += dh
                for i in range(len(FEATURE_NAMES)):
                    gw1[j][i] += dh * x[i]
            gb2 += dz

        for j in range(hidden):
            gw2[j] = gw2[j] / len(x_rows) + l2 * w2[j]
            w2[j] -= learning_rate * gw2[j]
            gb1[j] /= len(x_rows)
            b1[j] -= learning_rate * gb1[j]
            for i in range(len(FEATURE_NAMES)):
                gw1[j][i] = gw1[j][i] / len(x_rows) + l2 * w1[j][i]
                w1[j][i] -= learning_rate * gw1[j][i]
        gb2 /= len(x_rows)
        b2 -= learning_rate * gb2
        if epoch % 10 == 0:
            loss_curve.append({"epoch": epoch, "loss": loss / len(x_rows)})

    return {
        "w1": w1,
        "b1": b1,
        "w2": w2,
        "b2": b2,
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "loss_curve": loss_curve,
    }


def _predict_matrix(
    raw_x: list[list[float]], model: dict[str, Any], kind: str
) -> list[float]:
    x_rows = [standardise(x, model["feature_mean"], model["feature_std"]) for x in raw_x]
    if kind == "logistic":
        weights = model["weights"]
        return [sigmoid(sum(weight * value for weight, value in zip(weights, x))) for x in x_rows]
    predictions = []
    for x in x_rows:
        hidden = [
            math.tanh(sum(weight * value for weight, value in zip(row, x)) + bias)
            for row, bias in zip(model["w1"], model["b1"])
        ]
        predictions.append(
            sigmoid(
                sum(weight * value for weight, value in zip(model["w2"], hidden))
                + model["b2"]
            )
        )
    return predictions


def calibration_bins(
    y: list[int], p: list[float], bins: int = 10
) -> list[dict[str, Any]]:
    result = []
    for index in range(bins):
        lo = index / bins
        hi = (index + 1) / bins
        count = 0
        sum_predicted = 0.0
        sum_observed = 0.0
        for target, probability in zip(y, p):
            bucket = min(bins - 1, int(probability * bins))
            if bucket == index:
                count += 1
                sum_predicted += probability
                sum_observed += target
        result.append(
            {
                "lo": lo,
                "hi": hi,
                "count": count,
                "predicted": sum_predicted / count if count else (lo + hi) / 2.0,
                "observed": sum_observed / count if count else None,
            }
        )
    return result


def roc_curve(y: list[int], p: list[float]) -> list[dict[str, float]]:
    ordered = sorted(zip(p, y), key=lambda item: item[0], reverse=True)
    positives = sum(y)
    negatives = len(y) - positives
    points = [{"fpr": 0.0, "tpr": 0.0}]
    tp = 0
    fp = 0
    for _, target in ordered:
        if target == 1:
            tp += 1
        else:
            fp += 1
        points.append(
            {
                "fpr": fp / max(1, negatives),
                "tpr": tp / max(1, positives),
            }
        )
    return points


def auc_from_roc(points: list[dict[str, float]]) -> float:
    auc = 0.0
    for previous, current in zip(points, points[1:]):
        auc += (current["fpr"] - previous["fpr"]) * (
            previous["tpr"] + current["tpr"]
        ) / 2.0
    return auc


def evaluate(y: list[int], p: list[float]) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    brier = 0.0
    log_loss = 0.0
    for target, probability in zip(y, p):
        prediction = 1 if probability >= 0.5 else 0
        if prediction == 1 and target == 1:
            tp += 1
        elif prediction == 1 and target == 0:
            fp += 1
        elif prediction == 0 and target == 0:
            tn += 1
        else:
            fn += 1
        brier += (probability - target) ** 2
        log_loss -= target * math.log(probability + 1e-12) + (1 - target) * math.log(
            1 - probability + 1e-12
        )
    n = len(y)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    roc = roc_curve(y, p)
    bins = calibration_bins(y, p)
    average_gap = sum(
        (bucket["count"] / n) * abs((bucket["observed"] or 0.0) - bucket["predicted"])
        for bucket in bins
    )
    return {
        "n": n,
        "positives": sum(y),
        "accuracy": (tp + tn) / n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": brier / n,
        "log_loss": log_loss / n,
        "auc": auc_from_roc(roc),
        "average_gap": average_gap,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "roc": roc,
        "calibration": bins,
    }


def fit_mle_by_road(
    network: dict[str, Any], rows: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    fallback: dict[str, dict[str, Any]] = {}
    for category in ("arterial", "secondary", "market"):
        category_rows = [row for row in rows if row["category"] == category]
        normal_values = [row["actualMin"] for row in category_rows if row["severe"] == 0]
        congested_values = [row["actualMin"] for row in category_rows if row["severe"] == 1]
        fallback[category] = {
            "normal": _fit_lognormal(normal_values),
            "congested": _fit_lognormal(congested_values),
            "p": len(congested_values) / max(1, len(category_rows)),
        }

    mle_by_road: dict[str, dict[str, Any]] = {}
    for edge in network["edges"]:
        edge_rows = [row for row in rows if row["roadId"] == edge["id"]]
        normal_values = [row["actualMin"] for row in edge_rows if row["severe"] == 0]
        congested_values = [row["actualMin"] for row in edge_rows if row["severe"] == 1]
        normal = (
            _fit_lognormal(normal_values)
            if len(normal_values) >= 10
            else fallback[edge["category"]]["normal"]
        )
        congested = (
            _fit_lognormal(congested_values)
            if len(congested_values) >= 10
            else fallback[edge["category"]]["congested"]
        )
        mle_by_road[edge["id"]] = {
            "normal": normal,
            "congested": congested,
            "p": len(congested_values) / max(1, len(edge_rows)),
            "n": len(edge_rows),
            "used_fallback": len(normal_values) < 10 or len(congested_values) < 10,
        }
    return mle_by_road, fallback


def _fit_lognormal(values: list[float]) -> DistributionParams:
    logs = [math.log(value) for value in values if value > 0]
    if not logs:
        return DistributionParams(mu=0.0, sigma=0.1, n=0)
    return DistributionParams(
        mu=mean(logs), sigma=max(0.02, standard_deviation(logs)), n=len(logs)
    )


def train_all(
    network: dict[str, Any],
    rows: list[dict[str, Any]],
    mlp_epochs: int = 100,
) -> dict[str, Any]:
    """Train both classifiers and fit the per-road mixtures."""

    train_rows, test_rows, test_road_ids = split_by_road(network, rows)
    raw_train = _feature_matrix(train_rows, network)
    y_train = [int(row["severe"]) for row in train_rows]
    logistic = train_logistic(raw_train, y_train)
    mlp = train_mlp(raw_train, y_train, epochs=mlp_epochs)

    raw_test = _feature_matrix(test_rows, network)
    y_test = [int(row["severe"]) for row in test_rows]
    logistic_pred = _predict_matrix(raw_test, logistic, "logistic")
    mlp_pred = _predict_matrix(raw_test, mlp, "mlp")
    mle_by_road, fallback = fit_mle_by_road(network, rows)

    return {
        "features": FEATURE_NAMES,
        "feature_mean": logistic["feature_mean"],
        "feature_std": logistic["feature_std"],
        "logistic": {
            "weights": logistic["weights"],
            "loss_curve": logistic["loss_curve"],
            "metrics": evaluate(y_test, logistic_pred),
        },
        "mlp": {
            "w1": mlp["w1"],
            "b1": mlp["b1"],
            "w2": mlp["w2"],
            "b2": mlp["b2"],
            "loss_curve": mlp["loss_curve"],
            "metrics": evaluate(y_test, mlp_pred),
        },
        "mle_by_road": mle_by_road,
        "fallback": fallback,
        "dataset": {
            "seed": 20261203,
            "rows": len(rows),
            "roads": len(network["edges"]),
            "nodes": len(network["nodes"]),
            "observations_per_road": len(rows) // max(1, len(network["edges"])),
            "severe_rate": sum(int(row["severe"]) for row in rows) / len(rows),
            "congestion_rate": sum(int(row["congestion"]) for row in rows) / len(rows),
            "harmattan_rate": sum(int(row.get("harmattan", 0)) for row in rows)
            / len(rows),
            "event_rate": sum(int(row.get("sallah", 0)) for row in rows) / len(rows),
            "roadwork_rate": sum(int(row.get("roadwork", 0)) for row in rows)
            / len(rows),
            "fuel_queue_rate": sum(int(row.get("fuelQueue", 0)) for row in rows)
            / len(rows),
            "train_rows": len(train_rows),
            "test_rows": len(test_rows),
            "test_road_ids": test_road_ids,
            "split": "grouped by road: every fifth road is held out",
        },
    }


def bundle_from_js_models(js_models: dict[str, Any]) -> dict[str, Any]:
    """Convert the Node-trained JSON into the reference's internal shape."""

    def convert_mle(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "normal": DistributionParams(**item["normal"]),
            "congested": DistributionParams(**item["congested"]),
            "p": float(item["p"]),
            "n": int(item.get("n", 0)),
            "used_fallback": bool(item.get("usedFallback", False)),
        }

    mle_by_road = {
        edge_id: convert_mle(item) for edge_id, item in js_models["mleByRoad"].items()
    }
    fallback = {
        category: {
            "normal": DistributionParams(**item["normal"]),
            "congested": DistributionParams(**item["congested"]),
            "p": float(item["p"]),
        }
        for category, item in js_models["fallback"].items()
    }
    def convert_metrics(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "n": item["n"],
            "positives": item["positives"],
            "accuracy": item["accuracy"],
            "precision": item["precision"],
            "recall": item["recall"],
            "f1": item["f1"],
            "brier": item["brier"],
            "log_loss": item.get("logLoss", item.get("log_loss", 0.0)),
            "auc": item["auc"],
            "average_gap": item.get("averageGap", item.get("average_gap", 0.0)),
            "confusion": item["confusion"],
            "roc": item["roc"],
            "calibration": item["calibration"],
        }

    js_dataset = js_models["dataset"]
    dataset = {
        "seed": js_dataset["seed"],
        "rows": js_dataset["rows"],
        "roads": js_dataset["roads"],
        "nodes": js_dataset["nodes"],
        "observations_per_road": js_dataset.get(
            "observationsPerRoad", js_dataset["rows"] // max(1, js_dataset["roads"])
        ),
        "severe_rate": js_dataset["severeRate"],
        "congestion_rate": js_dataset.get("congestionRate", 0.0),
        "harmattan_rate": js_dataset.get("harmattanRate", 0.0),
        "event_rate": js_dataset.get("eventRate", 0.0),
        "roadwork_rate": js_dataset.get("roadworkRate", 0.0),
        "fuel_queue_rate": js_dataset.get("fuelQueueRate", 0.0),
        "train_rows": js_dataset["trainRows"],
        "test_rows": js_dataset["testRows"],
        "test_road_ids": js_dataset["testRoadIds"],
        "split": js_dataset["split"],
    }
    return {
        "features": js_models["features"],
        "feature_mean": js_models["featureMean"],
        "feature_std": js_models["featureStd"],
        "logistic": {
            "weights": js_models["logistic"]["weights"],
            "loss_curve": js_models["logistic"].get("lossCurve", []),
            "metrics": convert_metrics(js_models["logistic"]["metrics"]),
        },
        "mlp": {
            "w1": js_models["mlp"]["w1"],
            "b1": js_models["mlp"]["b1"],
            "w2": js_models["mlp"]["w2"],
            "b2": js_models["mlp"]["b2"],
            "loss_curve": js_models["mlp"].get("lossCurve", []),
            "metrics": convert_metrics(js_models["mlp"]["metrics"]),
        },
        "mle_by_road": mle_by_road,
        "fallback": fallback,
        "dataset": dataset,
    }
