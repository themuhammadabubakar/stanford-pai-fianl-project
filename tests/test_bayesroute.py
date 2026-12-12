"""Standard-library tests for the BayesRoute Python."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bayesroute.data import (  # noqa: E402
    Context,
    Evidence,
    edge_by_id,
    load_js_models,
    load_network,
    load_observations,
    raw_features,
)
from bayesroute.models import (  # noqa: E402
    bundle_from_js_models,
    calibration_bins,
    evaluate,
    train_logistic,
    train_mlp,
)
from bayesroute.routing import (  # noqa: E402
    candidate_paths,
    run_experiments,
    sensitivity_by_deadline,
    simulate_routes,
)
from bayesroute.stats import (  # noqa: E402
    DistributionParams,
    MixtureParams,
    bayes_update,
    expected_loss,
    fit_lognormal,
    mixture_cdf,
    mixture_quantile,
    mixture_stats,
    sigmoid,
)


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.network = load_network()
        cls.rows = load_observations()
        cls.bundle = bundle_from_js_models(load_js_models())

    def test_network_shape(self) -> None:
        self.assertEqual(len(self.network["nodes"]), 20)
        self.assertEqual(len(self.network["edges"]), 40)
        self.assertEqual(len(self.rows), 6000)

    def test_feature_vector_length(self) -> None:
        edge = edge_by_id(self.network)[self.network["edges"][0]["id"]]
        features = raw_features(
            edge,
            Context(
                hour=17,
                rush_hour=True,
                rain=True,
                market_day=True,
                harmattan=True,
                sallah=True,
                roadwork=True,
                fuel_queue=True,
                checkpoint_active=True,
            ),
        )
        self.assertEqual(len(features), 42)
        self.assertEqual(features[0], 1.0)

    def test_bundle_has_models(self) -> None:
        self.assertIn("logistic", self.bundle)
        self.assertIn("mlp", self.bundle)
        self.assertGreater(self.bundle["logistic"]["metrics"]["auc"], 0.5)
        self.assertGreater(self.bundle["mlp"]["metrics"]["auc"], 0.5)


class ProbabilityTests(unittest.TestCase):
    def test_lognormal_fit(self) -> None:
        mu = math.log(10.0)
        sigma = 0.25
        z_values = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0] * 20
        values = [math.exp(mu + sigma * z) for z in z_values]
        fitted = fit_lognormal(values)
        z_mean = sum(z_values) / len(z_values)
        z_std = math.sqrt(sum((z - z_mean) ** 2 for z in z_values) / len(z_values))
        self.assertAlmostEqual(fitted.mu, mu, places=5)
        self.assertAlmostEqual(fitted.sigma, sigma * z_std, places=5)

    def test_mixture_cdf_and_quantile(self) -> None:
        params = MixtureParams(
            normal=DistributionParams(mu=math.log(10.0), sigma=0.15),
            congested=DistributionParams(mu=math.log(18.0), sigma=0.3),
            p=0.3,
        )
        self.assertAlmostEqual(mixture_cdf(0.0, params), 0.0)
        self.assertLess(mixture_cdf(5.0, params), mixture_cdf(15.0, params))
        self.assertLess(mixture_cdf(15.0, params), mixture_cdf(40.0, params))
        self.assertAlmostEqual(mixture_cdf(mixture_quantile(0.5, params), params), 0.5, places=3)
        stats = mixture_stats(params)
        self.assertGreater(stats["mean"], stats["median"])
        self.assertGreater(stats["p90"], stats["p75"])

    def test_bayes_update_known_value(self) -> None:
        posterior, steps = bayes_update(0.2, Evidence(heavy_rain=True))
        self.assertAlmostEqual(posterior, 0.5, places=8)
        self.assertEqual(len(steps), 1)
        self.assertAlmostEqual(float(steps[0]["posterior"]), 0.5, places=8)

    def test_expected_loss(self) -> None:
        self.assertAlmostEqual(expected_loss(30.0, 25.0, 1.0, 4.0), 50.0)
        self.assertAlmostEqual(expected_loss(20.0, 25.0, 1.0, 4.0), 20.0)


class ModelTests(unittest.TestCase):
    def test_calibration_bins_count(self) -> None:
        y = [0, 0, 1, 1, 0, 1]
        p = [0.1, 0.2, 0.7, 0.8, 0.4, 0.6]
        bins = calibration_bins(y, p)
        self.assertEqual(sum(bucket["count"] for bucket in bins), len(y))
        metrics = evaluate(y, p)
        self.assertEqual(metrics["n"], len(y))
        self.assertGreaterEqual(metrics["auc"], 0.0)
        self.assertLessEqual(metrics["auc"], 1.0)

    def test_logistic_learns_simple_pattern(self) -> None:
        raw_x = []
        y = []
        for index in range(100):
            value = index / 100.0
            x = [1.0, value] + [0.0] * 40
            raw_x.append(x)
            y.append(1 if value > 0.5 else 0)
        model = train_logistic(raw_x, y, epochs=200, learning_rate=0.8)
        predictions = []
        for x in raw_x:
            z = sum(
                weight * ((value - mean) / std)
                for weight, value, mean, std in zip(
                    model["weights"], x, model["feature_mean"], model["feature_std"]
                )
            )
            predictions.append(1 if sigmoid(z) >= 0.5 else 0)
        accuracy = sum(1 for a, b in zip(predictions, y) if a == b) / len(y)
        self.assertGreater(accuracy, 0.9)

    def test_mlp_returns_a_model(self) -> None:
        raw_x = []
        y = []
        for index in range(40):
            value = index / 40.0
            raw_x.append([1.0, value] + [0.0] * 40)
            y.append(1 if value > 0.5 else 0)
        model = train_mlp(raw_x, y, hidden=4, epochs=10)
        self.assertEqual(len(model["w1"]), 4)
        self.assertEqual(len(model["w2"]), 4)
        self.assertGreater(len(model["loss_curve"]), 0)


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.network = load_network()
        cls.bundle = bundle_from_js_models(load_js_models())
        cls.context = Context(hour=17, rush_hour=True)
        cls.paths = candidate_paths(cls.network, 0, 19)

    def test_candidate_paths(self) -> None:
        self.assertGreaterEqual(len(self.paths), 3)
        self.assertEqual(self.paths[0].node_ids[0], 0)
        self.assertEqual(self.paths[0].node_ids[-1], 19)

    def test_simulate_routes(self) -> None:
        result = simulate_routes(
            self.network,
            self.paths,
            self.bundle,
            self.context,
            Evidence(),
            deadline=35.0,
            cost_per_min=1.0,
            late_penalty_per_min=12.0,
            simulations=300,
            seed=123,
        )
        self.assertEqual(len(result["routes"]), len(self.paths))
        self.assertTrue(result["risk_key"])
        self.assertTrue(result["fastest_key"])
        for route in result["routes"]:
            self.assertGreater(route["mean"], 0.0)
            self.assertGreaterEqual(route["on_time"], 0.0)
            self.assertLessEqual(route["on_time"], 1.0)

    def test_sensitivity_and_experiments(self) -> None:
        rows = sensitivity_by_deadline(
            self.network,
            self.bundle,
            0,
            19,
            [25.0, 35.0],
            self.context,
            Evidence(),
            1.0,
            12.0,
            simulations=120,
        )
        self.assertEqual(len(rows), 2)
        experiments = run_experiments(
            self.network,
            self.bundle,
            0,
            19,
            deadline=30.0,
            cost_per_min=1.0,
            late_penalty_per_min=12.0,
            trials=2,
            simulations=80,
        )
        self.assertEqual(len(experiments), 11)
        for scenario in experiments:
            self.assertEqual(len(scenario["strategies"]), 3)


if __name__ == "__main__":
    unittest.main()
