# BayesRoute
Probabilistic risk-aware last-mile routing optimization in a simulated kano urban network

A delivery can follow the fastest route on average and still arrive late. The reason is the tail of the journey-time distribution: a few very bad trips can dominate the chance of missing a deadline. This project asks whether a model that treats travel time as a distribution can make a better routing decision than a model that only looks at the mean.

The setting is a schematic Kano road network. All road traits, conditions, trips and reports are simulated from a stated probabilistic story. I fit a two-regime log-normal mixture to journey times, train a logistic classifier and a small neural network, update congestion odds with Bayes' rule, and compare candidate routes by expected loss.

The main result is a decision result, not a traffic forecast. Under a 35-minute deadline and a 12-unit-per-minute lateness penalty, the route with the lowest expected loss is not always the route with the lowest average time. The report also shows where the models are miscalibrated and what the synthetic evidence cannot support.

<img width="432" height="282" alt="bayesroute" src="https://github.com/user-attachments/assets/f8b1b085-fd20-45a1-84b6-80355db98cb7" />


## Implementation
- Generates the same synthetic Kano-style road network and observations
- Trains logistic regression and a small neural network from scratch
- Performs Bayesian updates, Monte Carlo routing, and expected-loss decisions
- Runs calibration checks (ROC-AUC, Brier score, average gap)
- Includes an optional Streamlit dashboard with an interactive schematic map

All dependencies are in `requirements.txt`.

## Running the project

```powershell
# From the root '/' folder

# 1. Run unit tests (standard library only)
python -m unittest discover -s tests -v

# 2. Command-line demo (uses pre-trained parameters for speed)
python -m bayesroute.demo

# 3. Retrain models from scratch in Python
python -m bayesroute.demo --train

# 4. Train and cache Python model parameters
python train_models.py
```

Optional Streamlit dashboard (requires `streamlit`, `pandas`, `altair`):

```powershell
# Windows with uv
uv venv .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\streamlit.exe run app.py

# Or plain pip
pip install -r requirements.txt
streamlit run app.py
```

## What is in the repo

| Path | Purpose |
| --- | --- |
| `bayesroute/data.py` | Loads the network, observations and trained models; builds the 42 feature values. Can also generate the synthetic data from scratch. |
| `bayesroute/stats.py` | Log-normal and mixture distributions, Bayes' rule, expected loss. |
| `bayesroute/models.py` | Logistic regression, a small neural network, MLE, ROC/calibration metrics. |
| `bayesroute/routing.py` | Candidate paths, Monte Carlo simulation, expected-loss routing, repeated experiments. |
| `bayesroute/demo.py` | Command-line walkthrough. |
| `train_models.py` | Trains the Python models and writes `bayesroute-python-models.json`. |
| `app.py` | Optional Streamlit dashboard with an interactive Altair schematic map. |
| `tests/test_bayesroute.py` | Standard-library unit tests. |
| `requirements.txt` | Optional dashboard dependencies only. |

## The model

Each directed road has two traffic regimes:

- **ordinary**: travel time is log-normal with parameters `(mu, sigma)`
- **congested**: travel time is log-normal with larger `mu` and `sigma`

The probability of the congested regime is estimated by logistic regression from 42 inputs: 41 explicit features plus an intercept. Features include rain, rush hour, market day, road category, time of day, road susceptibility, ancient-city narrowness, keke clusters, Harmattan haze, gully risk, heavy trucks, checkpoints, roadside trading, contraflow, speed bumps, event closures, unlit approaches, fuel queues, Friday prayer, mixed-mode density, junction complexity, roadworks, lighting and several interactions. A small neural network with one hidden layer is trained on the same inputs as a comparison model.

A route's journey time is the sum of its road times. The code simulates many journeys with common random numbers, so every candidate route sees the same random draws for the same road. It then reports:

- mean and median journey time
- 75th, 90th and 95th percentiles
- on-time probability
- expected lateness
- expected loss = travel cost + lateness penalty

The recommended route is the one with the lowest expected loss. Two baselines are shown: the fastest average route and the route with the highest on-time probability.

Bayes' rule updates the congestion probability when reports arrive. The four reports and their likelihoods are explicit assumptions in `stats.py`. The reference treats them as conditionally independent, which is a modelling assumption, not a claim about real report sources.

## Data

- All nodes, roads, trips and observations are **simulated**.
- The network is a simplified Kano-style graph, not a real map.
- The generator is `tools/generate-bayesroute.mjs` (Node) and `data.py` can also generate data.
- Results are a simulation study, not evidence about real Kano traffic or a real delivery company.

Current synthetic data: 20 nodes, 40 directed roads, 6,000 road traversals. Severe-congestion share ~34.2%. On held-out roads: logistic ROC-AUC 0.7835, Brier 0.1782, avg gap 0.0205. Small neural network: ROC-AUC 0.7806, Brier 0.1794, avg gap 0.0372. Routing experiment compares 11 scenarios (Harmattan haze, Sallah/Durbar, night, fuel queues, roadworks, etc.).

## Project Preview

A detailed walkthrough for the project is available at [Stanford's PAI Website](https://pai.stanford.edu/pai1/showcase)

Checkout [My Portfolio](https://pai.stanford.edu/pai1/portfolio/JU8alGcXL6XtaZb1BcwL3daZAhz1) to see more projects
