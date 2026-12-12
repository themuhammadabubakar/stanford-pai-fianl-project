"""Train the Python reference models and cache them as JSON.

Run from the ``python/`` directory:

    python train_models.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from bayesroute.data import load_network, load_observations
from bayesroute.models import train_all

OUTPUT = Path(__file__).resolve().parent / "bayesroute-python-models.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BayesRoute Python models")
    parser.add_argument("--mlp-epochs", type=int, default=60)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    network = load_network()
    rows = load_observations()
    print(f"Training on {len(rows):,} simulated observations...")
    bundle = train_all(network, rows, mlp_epochs=args.mlp_epochs)

    serialisable = {
        **bundle,
        "mle_by_road": {
            edge_id: {
                **item,
                "normal": asdict(item["normal"]),
                "congested": asdict(item["congested"]),
            }
            for edge_id, item in bundle["mle_by_road"].items()
        },
        "fallback": {
            category: {
                **item,
                "normal": asdict(item["normal"]),
                "congested": asdict(item["congested"]),
            }
            for category, item in bundle["fallback"].items()
        },
    }
    args.output.write_text(
        json.dumps(serialisable, indent=2) + "\n", encoding="utf-8"
    )
    logistic = bundle["logistic"]["metrics"]
    mlp = bundle["mlp"]["metrics"]
    print(f"Logistic: AUC {logistic['auc']:.4f}, Brier {logistic['brier']:.4f}")
    print(f"MLP:      AUC {mlp['auc']:.4f}, Brier {mlp['brier']:.4f}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
