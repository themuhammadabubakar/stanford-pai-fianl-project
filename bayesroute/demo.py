"""
Run from the ``python/`` directory:

    python -m bayesroute.demo
    python -m bayesroute.demo --train
"""

from __future__ import annotations

import argparse

from .data import Context, Evidence, load_js_models, load_network, load_observations
from .models import bundle_from_js_models, train_all
from .routing import (
    candidate_paths,
    run_experiments,
    sensitivity_by_deadline,
    simulate_routes,
)


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="BayesRoute Python")
    parser.add_argument(
        "--train",
        action="store_true",
        help="train the logistic regression and small MLP in Python instead of loading the trained JSON",
    )
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--simulations", type=int, default=400)
    args = parser.parse_args()

    network = load_network()
    rows = load_observations()
    if args.train:
        print("Training Python models from scratch...")
        bundle = train_all(network, rows, mlp_epochs=60)
    else:
        bundle = bundle_from_js_models(load_js_models())

    dataset = bundle["dataset"]
    print("\nBayesRoute Python")
    print(f"  synthetic nodes: {dataset['nodes']}")
    print(f"  directed roads: {dataset['roads']}")
    print(f"  observations: {dataset['rows']:,}")
    print(f"  severe congestion rate: {_percent(dataset['severe_rate'])}")

    logistic = bundle["logistic"]["metrics"]
    mlp = bundle["mlp"]["metrics"]
    print("\nClassifier comparison (held-out roads)")
    print(
        f"  logistic: AUC {logistic['auc']:.4f}, Brier {logistic['brier']:.4f}, "
        f"average gap {logistic['average_gap']:.4f}"
    )
    print(
        f"  MLP:      AUC {mlp['auc']:.4f}, Brier {mlp['brier']:.4f}, "
        f"average gap {mlp['average_gap']:.4f}"
    )

    context = Context(
        hour=17,
        day_of_week=2,
        weekend=False,
        rain=False,
        market_day=False,
        rush_hour=True,
    )
    paths = candidate_paths(network, 0, 19)
    print(f"\nCandidate routes from Kofar Wambai to Gyadi-Gyadi: {len(paths)}")
    for index, path in enumerate(paths):
        print(f"  {index + 1}. {path.baseline_min:.1f} min baseline: {path.label}")

    result = simulate_routes(
        network,
        paths,
        bundle,
        context,
        Evidence(),
        deadline=35.0,
        cost_per_min=1.0,
        late_penalty_per_min=12.0,
        simulations=2000,
        seed=777,
    )
    print("\nRoute comparison: deadline 35 min, lateness penalty 12/min")
    for index, route in enumerate(result["routes"]):
        marker = " <- recommended" if route["key"] == result["risk_key"] else ""
        print(
            f"  {index + 1}. mean {route['mean']:.2f}, P90 {route['p90']:.2f}, "
            f"on-time {_percent(route['on_time'])}, loss {route['expected_loss']:.2f}{marker}"
        )
    print(f"  fastest average: {result['fastest_key']}")
    print(f"  lowest expected loss: {result['risk_key']}")
    print(f"  highest on-time probability: {result['on_time_key']}")

    print("\nSensitivity to deadline")
    for row in sensitivity_by_deadline(
        network,
        bundle,
        0,
        19,
        [20, 25, 30, 35, 40, 45, 50],
        context,
        Evidence(),
        1.0,
        12.0,
        simulations=500,
    ):
        print(
            f"  deadline {row['deadline']:>2.0f}: risk loss {row['risk_loss']:.2f}, "
            f"fastest loss {row['fastest_loss']:.2f}, lower loss: {row['winner']}"
        )

    print(f"\nRepeated experiments: {args.trials} trials, {args.simulations} samples/trial")
    experiments = run_experiments(
        network,
        bundle,
        0,
        19,
        deadline=30.0,
        cost_per_min=1.0,
        late_penalty_per_min=12.0,
        trials=args.trials,
        simulations=args.simulations,
    )
    for scenario in experiments:
        fastest = next(
            item for item in scenario["strategies"] if item["strategy"] == "fastest"
        )
        risk = next(item for item in scenario["strategies"] if item["strategy"] == "risk")
        print(
            f"  {scenario['scenario_label']:<18} "
            f"on-time fastest {_percent(fastest['mean_on_time'])}, "
            f"risk {_percent(risk['mean_on_time'])}; "
            f"loss fastest {fastest['mean_loss']:.2f}, risk {risk['mean_loss']:.2f}"
        )

    risk_wins = sum(
        1
        for scenario in experiments
        if next(
            item for item in scenario["strategies"] if item["strategy"] == "risk"
        )["mean_on_time"]
        > next(
            item for item in scenario["strategies"] if item["strategy"] == "fastest"
        )["mean_on_time"]
    )
    print(
        f"\nRisk-aware routing had the higher mean on-time probability in "
        f"{risk_wins} of {len(experiments)} scenarios."
    )
    print(
        "This is a simulation study. It is not evidence about real Kano traffic "
        "or a real delivery company."
    )


if __name__ == "__main__":
    main()
