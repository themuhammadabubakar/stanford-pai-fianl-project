from __future__ import annotations

from typing import Any

try:
    import altair as alt
    import pandas as pd
    import streamlit as st
except ImportError as exc:
    raise SystemExit(
        "The Python dashboard needs Streamlit and pandas. "
        "Install them with: pip install -r requirements.txt"
    ) from exc

from bayesroute.data import (
    Context,
    Evidence,
    edge_by_id,
    load_js_models,
    load_network,
    load_observations,
)
from bayesroute.models import bundle_from_js_models, mixture_params_for, predict_logistic
from bayesroute.routing import (
    SCENARIOS,
    candidate_paths,
    run_experiments,
    sensitivity_by_deadline,
    simulate_routes,
)
from bayesroute.stats import (
    EVIDENCE_ITEMS,
    DistributionParams,
    MixtureParams,
    bayes_update,
    mixture_cdf,
    mixture_pdf,
    mixture_stats,
)

st.set_page_config(page_title="BayesRoute", page_icon="BR", layout="wide")


@st.cache_data
def get_network() -> dict[str, Any]:
    return load_network()


@st.cache_data
def get_observations() -> list[dict[str, Any]]:
    return load_observations()


@st.cache_resource
def get_bundle() -> dict[str, Any]:
    return bundle_from_js_models(load_js_models())


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def evidence_controls(prefix: str) -> Evidence:
    values = {}
    columns = st.columns(2)
    for index, item in enumerate(EVIDENCE_ITEMS):
        with columns[index % 2]:
            values[item["key"]] = st.checkbox(item["label"], key=f"{prefix}-{item['key']}")
    return Evidence(**values)


def context_controls(prefix: str) -> Context:
    columns = st.columns(4)
    with columns[0]:
        hour = st.slider("Hour of day", 0, 23, 17, key=f"{prefix}-hour")
    with columns[1]:
        month = st.slider("Month", 1, 12, 11, key=f"{prefix}-month")
    with columns[2]:
        weekend = st.checkbox("Weekend", key=f"{prefix}-weekend")
    with columns[3]:
        rain = st.checkbox("Rain", key=f"{prefix}-rain")
    columns = st.columns(4)
    with columns[0]:
        market_day = st.checkbox("Market day", key=f"{prefix}-market")
    with columns[1]:
        harmattan = st.checkbox("Harmattan haze", key=f"{prefix}-harmattan")
    with columns[2]:
        sallah = st.checkbox("Sallah / Durbar", key=f"{prefix}-sallah")
    with columns[3]:
        friday_prayer = st.checkbox("Friday prayer", key=f"{prefix}-friday")
    columns = st.columns(3)
    with columns[0]:
        roadwork = st.checkbox("Roadworks", key=f"{prefix}-roadwork")
    with columns[1]:
        fuel_queue = st.checkbox("Fuel queue", key=f"{prefix}-fuel")
    with columns[2]:
        checkpoint_active = st.checkbox("Checkpoints active", key=f"{prefix}-checkpoint")
    rush_hour = hour in (7, 8, 9, 16, 17, 18)
    return Context(
        hour=hour,
        day_of_week=5 if weekend else 2,
        weekend=weekend,
        rain=rain,
        market_day=market_day,
        rush_hour=rush_hour,
        month=month,
        harmattan=harmattan,
        sallah=sallah,
        friday_prayer=friday_prayer,
        roadwork=roadwork,
        fuel_queue=fuel_queue,
        checkpoint_active=checkpoint_active,
    )


def route_table(result: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for index, route in enumerate(result["routes"]):
        tags = []
        if route["key"] == result["risk_key"]:
            tags.append("Recommended")
        if route["key"] == result["fastest_key"]:
            tags.append("Fastest average")
        if route["key"] == result["on_time_key"]:
            tags.append("Best on-time")
        rows.append(
            {
                "Route": f"Route {chr(65 + index)}",
                "Path": route["label"],
                "Mean (min)": round(route["mean"], 2),
                "P90 (min)": round(route["p90"], 2),
                "On time": percent(route["on_time"]),
                "Expected loss": round(route["expected_loss"], 2),
                "Strategy": ", ".join(tags),
            }
        )
    return pd.DataFrame(rows)


def network_map_chart(
    network: dict[str, Any],
    result: dict[str, Any],
    origin: int,
    destination: int,
    selected_route_key: str,
) -> alt.LayerChart:
    """Interactive schematic map with roads, places and the highlighted route."""

    nodes = {node["id"]: node for node in network["nodes"]}
    active = next(
        (route for route in result["routes"] if route["key"] == selected_route_key),
        result["routes"][0],
    )
    active_edges = set(active["edge_ids"])
    candidate_edges = {edge_id for route in result["routes"] for edge_id in route["edge_ids"]}

    edge_rows = []
    for edge in network["edges"]:
        start = nodes[edge["from"]]
        end = nodes[edge["to"]]
        probability = result["edge_probabilities"][edge["id"]]
        if edge["id"] in active_edges:
            role = "Highlighted route"
        elif edge["id"] in candidate_edges:
            role = "Candidate route"
        else:
            role = "Other road"
        edge_rows.append(
            {
                "x": start["x"],
                "y": start["y"],
                "x2": end["x"],
                "y2": end["y"],
                "road": edge["id"],
                "from": start["name"],
                "to": end["name"],
                "category": edge["category"],
                "baseline": edge["baselineMin"],
                "prior": round(probability["prior"] * 100, 1),
                "posterior": round(probability["posterior"] * 100, 1),
                "role": role,
            }
        )
    edge_frame = pd.DataFrame(edge_rows)
    node_rows = []
    for node in network["nodes"]:
        if node["id"] == origin:
            role = "Origin"
        elif node["id"] == destination:
            role = "Destination"
        else:
            role = "Place"
        node_rows.append(
            {
                "x": node["x"],
                "y": node["y"],
                "name": node["name"],
                "role": role,
            }
        )
    node_frame = pd.DataFrame(node_rows)
    node_frame["y_adj"] = node_frame["y"] - 28

    x_scale = alt.Scale(domain=[0, 1000], nice=False)
    y_scale = alt.Scale(domain=[720, 0], nice=False)

    edge_tooltip = [
        alt.Tooltip("road:N", title="Road"),
        alt.Tooltip("from:N", title="From"),
        alt.Tooltip("to:N", title="To"),
        alt.Tooltip("category:N", title="Type"),
        alt.Tooltip("baseline:Q", title="Baseline min"),
        alt.Tooltip("prior:Q", title="Prior P(congested) %"),
        alt.Tooltip("posterior:Q", title="Posterior P(congested) %"),
    ]

    def edge_layer(role: str, color: str, size: int, dash: list[int] | None = None, opacity: float = 1.0) -> alt.Chart:
        mark_options: dict[str, Any] = {"color": color, "size": size, "opacity": opacity}
        if dash:
            mark_options["strokeDash"] = dash
        layer = (
            alt.Chart(edge_frame)
            .transform_filter(alt.datum.role == role)
            .mark_rule(**mark_options)
            .encode(
                x=alt.X("x:Q", axis=None, scale=x_scale),
                y=alt.Y("y:Q", axis=None, scale=y_scale),
                x2=alt.X2("x2:Q"),
                y2=alt.Y2("y2:Q"),
                tooltip=edge_tooltip,
            )
        )
        return layer

    # More visible layers with better styling
    roads = (
        edge_layer("Other road", "#94a3b8", 1.5, opacity=0.35)
        + edge_layer("Candidate route", "#475569", 3, [7, 5], 0.8)
        + edge_layer("Highlighted route", "#ef4444", 6, opacity=1.0)
    )

    # Node markers with better visibility
    points = (
        alt.Chart(node_frame)
        .mark_circle(size=220, stroke="#1e293b", strokeWidth=2.5)
        .encode(
            x=alt.X("x:Q", axis=None, scale=x_scale),
            y=alt.Y("y:Q", axis=None, scale=y_scale),
            color=alt.Color(
                "role:N",
                scale=alt.Scale(
                    domain=["Origin", "Destination", "Place"],
                    range=["#dc2626", "#ea580c", "#ffffff"],
                ),
                legend=alt.Legend(title="Location", orient="top-left", labelFontSize=12, titleFontSize=13),
            ),
            tooltip=[alt.Tooltip("name:N", title="Location"), alt.Tooltip("role:N", title="Role")],
        )
    )

    # Add larger origin/destination markers with glow effect
    origin_dest = node_frame[node_frame["role"].isin(["Origin", "Destination"])]
    glow_points = (
        alt.Chart(origin_dest)
        .mark_circle(size=500, opacity=0.15)
        .encode(
            x=alt.X("x:Q", axis=None, scale=x_scale),
            y=alt.Y("y:Q", axis=None, scale=y_scale),
            color=alt.Color(
                "role:N",
                scale=alt.Scale(
                    domain=["Origin", "Destination"],
                    range=["#dc2626", "#ea580c"],
                ),
                legend=None,
            ),
        )
    )

    # White background rectangles for text readability - positioned at same y as text
    label_bg = (
        alt.Chart(node_frame)
        .mark_rect(opacity=1.0, fill="#ffffff", cornerRadius=3, width=68, height=20)
        .encode(
            x=alt.X("x:Q", axis=None, scale=x_scale),
            y=alt.Y("y_adj:Q", axis=None, scale=y_scale),
        )
    )

    labels = (
        alt.Chart(node_frame)
        .mark_text(fontSize=11, fontWeight=700, color="#000000")
        .encode(
            x=alt.X("x:Q", axis=None, scale=x_scale),
            y=alt.Y("y_adj:Q", axis=None, scale=y_scale),
            text="name:N",
        )
    )

    return (
        alt.layer(glow_points, roads, points, label_bg, labels)
        .resolve_scale(color="independent", size="independent")
        .properties(height=560, title=alt.TitleParams(text=f"Route: {active['label']}", fontSize=16, anchor="start"))
        .interactive()
        .configure_view(stroke=None)
        .configure_axis(grid=False, domain=False, ticks=False, labels=False, title=None)
        .configure_legend(labelFontSize=12, titleFontSize=13)
    )


def sample_chart(result: dict[str, Any]) -> pd.DataFrame:
    keys = [result["risk_key"], result["fastest_key"], result["on_time_key"]]
    selected = []
    for key in keys:
        route = next((item for item in result["routes"] if item["key"] == key), None)
        if route and all(route["key"] != item["key"] for item in selected):
            selected.append(route)
    selected = selected[:3]
    if not selected:
        return pd.DataFrame()
    values = [value for route in selected for value in route["samples"]]
    lo, hi = min(values), max(values)
    bins = 20
    width = (hi - lo) / bins or 1.0
    data: dict[str, list[float]] = {"Journey time (min)": []}
    for index, route in enumerate(selected):
        data[f"Route {chr(65 + index)}"] = []
    for bucket in range(bins):
        left = lo + bucket * width
        data["Journey time (min)"].append(round(left + width / 2, 2))
        for index, route in enumerate(selected):
            count = sum(1 for value in route["samples"] if left <= value < left + width)
            data[f"Route {chr(65 + index)}"].append(
                count / (len(route["samples"]) * width)
            )
    return pd.DataFrame(data).set_index("Journey time (min)")


def pdf_chart(params: MixtureParams) -> pd.DataFrame:
    stats = mixture_stats(params)
    max_x = max(60.0, stats["p95"] * 1.5)
    rows = []
    for index in range(120):
        x = max_x * index / 119
        rows.append(
            {
                "Travel time (min)": round(x, 2),
                "Density": mixture_pdf(x, params),
                "Cumulative probability": mixture_cdf(x, params),
            }
        )
    return pd.DataFrame(rows).set_index("Travel time (min)")


network = get_network()
rows = get_observations()
bundle = get_bundle()
edges = edge_by_id(network)
dataset = bundle["dataset"]

st.sidebar.title("BayesRoute")
st.sidebar.caption("Risk-aware probabilistic routing")
page = st.sidebar.radio(
    "Section",
    [
        "Overview",
        "Route Explorer",
        "Bayesian Lab",
        "Probability Lab",
        "Calibration",
        "Experiments",
    ],
)

if page == "Overview":
    st.title("BayesRoute")
    st.subheader("Risk-aware probabilistic last-mile delivery routing")
    st.write(
        "Every road, trip and traffic observation is **simulated**. The network is a simplified "
        "Kano-style graph, not a real map. No real traffic, GPS or delivery data is used."
    )
    columns = st.columns(4)
    columns[0].metric("Nodes", dataset["nodes"])
    columns[1].metric("Directed roads", dataset["roads"])
    columns[2].metric("Observations", f"{dataset['rows']:,}")
    columns[3].metric("Severe congestion", percent(dataset["severe_rate"]))
    columns = st.columns(2)
    logistic = bundle["logistic"]["metrics"]
    mlp = bundle["mlp"]["metrics"]
    columns[0].metric(
        "Logistic ROC-AUC",
        f"{logistic['auc']:.3f}",
        help=f"Brier {logistic['brier']:.3f}, average gap {logistic['average_gap']:.3f}",
    )
    columns[1].metric(
        "Neural net ROC-AUC",
        f"{mlp['auc']:.3f}",
        help=f"Brier {mlp['brier']:.3f}, average gap {mlp['average_gap']:.3f}",
    )
    st.markdown(
        """
### The model

Each road has two traffic regimes: ordinary and congested. Travel time in each
regime is log-normal. Logistic regression estimates the chance of congestion
from more than 40 explicit Kano-style features: ancient-city narrowness, keke
clusters, Harmattan haze, gully risk, heavy trucks, checkpoints, roadside
trading, contraflow, speed bumps, event closures, unlit approaches, fuel
queues, Friday prayer, mixed-mode density, junction complexity, roadworks,
lighting, hour, weekend, rain, market day, rush hour and road type. Bayes' rule
updates that probability when reports arrive. Monte Carlo simulation then
compares candidate routes by expected loss, with lateness penalised.

### Honest limitations

- The network and observations are synthetic, not real Kano traffic.
- The evidence likelihoods are documented assumptions.
- Multiple reports are combined with a conditional-independence assumption.
- The results are a simulation study, not a claim about a real delivery company.
"""
    )
    st.caption(
        f"Data: {dataset['rows']:,} simulated road traversals, seed {dataset['seed']}. "
        "No real traffic measurements were used."
    )

elif page == "Route Explorer":
    st.title("Route Explorer")
    node_names = [node["name"] for node in network["nodes"]]
    columns = st.columns(2)
    origin_name = columns[0].selectbox("Origin", node_names, index=0)
    destination_name = columns[1].selectbox("Destination", node_names, index=19)
    origin = next(node["id"] for node in network["nodes"] if node["name"] == origin_name)
    destination = next(
        node["id"] for node in network["nodes"] if node["name"] == destination_name
    )
    if origin == destination:
        st.warning("Choose two different places.")
        st.stop()

    columns = st.columns(4)
    deadline = columns[0].slider("Deadline (min)", 15, 70, 35)
    cost_per_min = columns[1].slider("Cost per minute", 0.5, 5.0, 1.0, 0.5)
    late_penalty = columns[2].slider("Lateness penalty per minute", 0.0, 20.0, 12.0, 1.0)
    simulations = columns[3].selectbox("Monte Carlo samples", [500, 1000, 2000, 5000], index=2)
    context = context_controls("route")
    evidence = evidence_controls("route")

    paths = candidate_paths(network, origin, destination)
    if not paths:
        st.error("No directed route was found between those places.")
        st.stop()
    result = simulate_routes(
        network,
        paths,
        bundle,
        context,
        evidence,
        deadline,
        cost_per_min,
        late_penalty,
        simulations,
        seed=424242,
    )

    st.subheader("Interactive map")
    route_labels = [
        f"Route {chr(65 + index)}: {route['label']}"
        for index, route in enumerate(result["routes"])
    ]
    selected_route_index = st.selectbox(
        "Highlight a route",
        list(range(len(route_labels))),
        format_func=lambda index: route_labels[index],
        index=0,
    )
    selected_route = result["routes"][selected_route_index]
    st.altair_chart(
        network_map_chart(
            network,
            result,
            origin,
            destination,
            selected_route["key"],
        ),
        width="stretch",
    )
    st.caption(
        "Drag to pan, scroll to zoom, and hover a road for its baseline time and "
        "congestion probabilities. This is a schematic, not a real Kano map."
    )
    map_columns = st.columns(4)
    map_columns[0].metric("Mean", f"{selected_route['mean']:.1f} min")
    map_columns[1].metric("On time", percent(selected_route["on_time"]))
    map_columns[2].metric("P90", f"{selected_route['p90']:.1f} min")
    map_columns[3].metric(
        "Expected loss", f"{selected_route['expected_loss']:.2f}"
    )

    st.subheader("Route comparison")
    st.dataframe(route_table(result), width='stretch', hide_index=True)

    chart = sample_chart(result)
    if not chart.empty:
        st.subheader("Journey-time distribution")
        st.line_chart(chart)

    st.subheader("Expected loss")
    loss_frame = pd.DataFrame(
        {
            "Route": [f"Route {chr(65 + index)}" for index in range(len(result["routes"]))],
            "Expected loss": [round(route["expected_loss"], 2) for route in result["routes"]],
        }
    )
    st.bar_chart(loss_frame, x="Route", y="Expected loss")

    risk_route = next(
        route for route in result["routes"] if route["key"] == result["risk_key"]
    )
    st.subheader("Congestion probabilities on the recommended route")
    probability_rows = []
    for edge_id in risk_route["edge_ids"]:
        probability = result["edge_probabilities"][edge_id]
        probability_rows.append(
            {
                "Road": edge_id,
                "Category": edges[edge_id]["category"],
                "Prior": percent(probability["prior"]),
                "Posterior": percent(probability["posterior"]),
            }
        )
    st.dataframe(pd.DataFrame(probability_rows), width='stretch', hide_index=True)

    st.subheader("Sensitivity to the deadline")
    sensitivity = sensitivity_by_deadline(
        network,
        bundle,
        origin,
        destination,
        [20, 25, 30, 35, 40, 45, 50],
        context,
        evidence,
        cost_per_min,
        late_penalty,
        simulations=500,
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Deadline": row["deadline"],
                    "Risk-aware loss": round(row["risk_loss"], 2),
                    "Fastest loss": round(row["fastest_loss"], 2),
                    "Lower loss": row["winner"],
                }
                for row in sensitivity
            ]
        ),
        width='stretch',
        hide_index=True,
    )
    st.caption("Data: synthetic network and seeded simulations. No real traffic data.")

elif page == "Bayesian Lab":
    st.title("Bayesian Lab")
    edge_id = st.selectbox(
        "Road segment",
        [edge["id"] for edge in network["edges"]],
        format_func=lambda item: f"{item} · {edges[item]['category']} · {edges[item]['baselineMin']} min",
    )
    context = context_controls("bayes")
    evidence = evidence_controls("bayes")
    edge = edges[edge_id]
    prior = predict_logistic(edge, context, bundle)
    posterior, steps = bayes_update(prior, evidence)
    columns = st.columns(3)
    columns[0].metric("Prior P(congested)", percent(prior))
    columns[1].metric("Posterior P(congested)", percent(posterior))
    columns[2].metric("Change", f"{(posterior - prior) * 100:+.1f} pp")
    if steps:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Evidence": step["label"],
                        "Prior": percent(float(step["prior"])),
                        "P(report | congested)": percent(
                            float(step["p_given_congested"])
                        ),
                        "P(report | normal)": percent(float(step["p_given_normal"])),
                        "Marginal": percent(float(step["marginal"])),
                        "Posterior": percent(float(step["posterior"])),
                    }
                    for step in steps
                ]
            ),
            width='stretch',
            hide_index=True,
        )
    else:
        st.info("No evidence selected, so the posterior equals the prior.")
    params = mixture_params_for(edge, bundle)
    prior_params = MixtureParams(normal=params.normal, congested=params.congested, p=prior)
    posterior_params = MixtureParams(
        normal=params.normal, congested=params.congested, p=posterior
    )
    chart = pdf_chart(posterior_params)
    chart["Prior density"] = [
        mixture_pdf(x, prior_params) for x in chart.index
    ]
    chart = chart.rename(columns={"Density": "Posterior density"})
    st.subheader("Prior and posterior travel-time distributions")
    st.line_chart(chart[["Prior density", "Posterior density"]])
    st.caption(
        "The update changes the congested-regime probability, not the "
        "regime-specific log-normal parameters."
    )

elif page == "Probability Lab":
    st.title("Probability Lab")
    edge_id = st.selectbox(
        "Load fitted parameters from",
        [edge["id"] for edge in network["edges"]],
        format_func=lambda item: f"{item} · {edges[item]['category']}",
    )
    edge = edges[edge_id]
    fitted = bundle["mle_by_road"].get(edge_id) or bundle["fallback"][edge["category"]]
    columns = st.columns(5)
    p = columns[0].slider("Congested probability p", 0.01, 0.99, float(fitted["p"]), 0.01)
    normal_mu = columns[1].slider(
        "Normal μ", -1.0, 3.0, float(fitted["normal"].mu), 0.05
    )
    normal_sigma = columns[2].slider(
        "Normal σ", 0.02, 0.8, float(fitted["normal"].sigma), 0.01
    )
    congested_mu = columns[3].slider(
        "Congested μ", -0.5, 4.0, float(fitted["congested"].mu), 0.05
    )
    congested_sigma = columns[4].slider(
        "Congested σ", 0.02, 0.8, float(fitted["congested"].sigma), 0.01
    )
    params = MixtureParams(
        normal=DistributionParams(mu=normal_mu, sigma=normal_sigma),
        congested=DistributionParams(mu=congested_mu, sigma=congested_sigma),
        p=p,
    )
    stats = mixture_stats(params)
    columns = st.columns(6)
    columns[0].metric("Mean", f"{stats['mean']:.1f} min")
    columns[1].metric("Median", f"{stats['median']:.1f} min")
    columns[2].metric("Std. dev.", f"{stats['standard_deviation']:.1f} min")
    columns[3].metric("P75", f"{stats['p75']:.1f} min")
    columns[4].metric("P90", f"{stats['p90']:.1f} min")
    columns[5].metric("P95", f"{stats['p95']:.1f} min")
    chart = pdf_chart(params)
    st.subheader("Density")
    st.line_chart(chart[["Density"]])
    st.subheader("Cumulative probability")
    st.line_chart(chart[["Cumulative probability"]])
    st.caption("For a log-normal distribution, the median is exp(μ) minutes.")

elif page == "Calibration":
    st.title("Calibration")
    choice = st.radio("Model", ["Logistic regression", "Small neural network"], horizontal=True)
    metrics = bundle["logistic"]["metrics"] if choice.startswith("Logistic") else bundle["mlp"]["metrics"]
    columns = st.columns(4)
    columns[0].metric("Brier score", f"{metrics['brier']:.4f}")
    columns[1].metric("Log loss", f"{metrics['log_loss']:.4f}")
    columns[2].metric("ROC-AUC", f"{metrics['auc']:.4f}")
    columns[3].metric("Average gap", f"{metrics['average_gap']:.4f}")
    used = [bucket for bucket in metrics["calibration"] if bucket["count"] > 0]
    total = sum(bucket["count"] for bucket in used)
    bias = sum(
        bucket["count"] / total * ((bucket["observed"] or 0.0) - bucket["predicted"])
        for bucket in used
    )
    interpretation = (
        "well calibrated"
        if abs(bias) < 0.02
        else "overconfident"
        if bias < 0
        else "underconfident"
    )
    st.write(
        f"The model is **{interpretation}** on the held-out roads. The average gap is "
        f"**{metrics['average_gap']:.4f}**."
    )
    reliability = pd.DataFrame(
        [
            {
                "Predicted": bucket["predicted"],
                "Observed": bucket["observed"],
                "Perfect": bucket["predicted"],
                "Count": bucket["count"],
            }
            for bucket in used
        ]
    ).set_index("Predicted")
    st.subheader("Reliability diagram")
    st.line_chart(reliability[["Perfect", "Observed"]])
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Predicted range": f"{bucket['lo'] * 100:.0f}% to {bucket['hi'] * 100:.0f}%",
                    "Count": bucket["count"],
                    "Mean predicted": percent(bucket["predicted"]),
                    "Observed frequency": "-"
                    if bucket["observed"] is None
                    else percent(bucket["observed"]),
                }
                for bucket in metrics["calibration"]
            ]
        ),
        width='stretch',
        hide_index=True,
    )
    st.caption(
        "Test roads: "
        + ", ".join(dataset["test_road_ids"])
        + ". These roads were not used to train the classifiers."
    )

elif page == "Experiments":
    st.title("Repeated Experiments")
    st.write(
        "The model chooses a route, then an independent simulated ground truth "
        "evaluates what happened. Eleven scenarios are compared."
    )
    node_names = [node["name"] for node in network["nodes"]]
    columns = st.columns(2)
    origin_name = columns[0].selectbox("Origin", node_names, index=0, key="exp-origin")
    destination_name = columns[1].selectbox(
        "Destination", node_names, index=19, key="exp-destination"
    )
    origin = next(node["id"] for node in network["nodes"] if node["name"] == origin_name)
    destination = next(
        node["id"] for node in network["nodes"] if node["name"] == destination_name
    )
    columns = st.columns(4)
    deadline = columns[0].slider("Deadline (min)", 15, 70, 35, key="exp-deadline")
    cost_per_min = columns[1].slider(
        "Cost per minute", 0.5, 5.0, 1.0, 0.5, key="exp-cost"
    )
    late_penalty = columns[2].slider(
        "Lateness penalty", 0.0, 20.0, 12.0, 1.0, key="exp-late"
    )
    trials = columns[3].selectbox("Trials", [10, 20, 30], index=1, key="exp-trials")
    simulations = st.selectbox(
        "Samples per trial", [300, 500, 800], index=1, key="exp-sims"
    )
    if st.button("Run experiments", type="primary"):
        if origin == destination:
            st.warning("Choose two different places.")
        else:
            with st.spinner("Running simulated trials..."):
                results = run_experiments(
                    network,
                    bundle,
                    origin,
                    destination,
                    deadline,
                    cost_per_min,
                    late_penalty,
                    trials,
                    simulations,
                )
            rows_out = []
            for scenario in results:
                for strategy in scenario["strategies"]:
                    rows_out.append(
                        {
                            "Scenario": scenario["scenario_label"],
                            "Strategy": strategy["label"],
                            "On-time": percent(strategy["mean_on_time"]),
                            "On-time 95% interval": (
                                f"{percent(max(0.0, strategy['on_time_low']))}–"
                                f"{percent(min(1.0, strategy['on_time_high']))}"
                            ),
                            "Mean lateness": f"{strategy['mean_lateness']:.1f} min",
                            "Expected loss": f"{strategy['mean_loss']:.2f}",
                            "P90 journey": f"{strategy['p90']:.1f} min",
                        }
                    )
            frame = pd.DataFrame(rows_out)
            st.dataframe(frame, width='stretch', hide_index=True)
            chart_rows = []
            for scenario in results:
                fastest = next(
                    item for item in scenario["strategies"] if item["strategy"] == "fastest"
                )
                risk = next(
                    item for item in scenario["strategies"] if item["strategy"] == "risk"
                )
                on_time = next(
                    item for item in scenario["strategies"] if item["strategy"] == "on_time"
                )
                chart_rows.append(
                    {
                        "Scenario": scenario["scenario_label"],
                        "Fastest average": fastest["mean_on_time"],
                        "Risk-aware": risk["mean_on_time"],
                        "Best on-time": on_time["mean_on_time"],
                    }
                )
            st.subheader("On-time probability")
            st.bar_chart(pd.DataFrame(chart_rows).set_index("Scenario"))
            risk_wins = sum(
                1
                for scenario in results
                if next(
                    item for item in scenario["strategies"] if item["strategy"] == "risk"
                )["mean_on_time"]
                > next(
                    item for item in scenario["strategies"] if item["strategy"] == "fastest"
                )["mean_on_time"]
            )
            st.write(
                f"Risk-aware routing had the higher mean on-time probability in "
                f"**{risk_wins} of {len(results)}** scenarios. This is one honest check, not proof."
            )
            st.download_button(
                "Download results as CSV",
                frame.to_csv(index=False).encode("utf-8"),
                file_name="bayesroute-experiments.csv",
                mime="text/csv",
            )
            st.caption(
                "Data: simulated ground truth from the seeded synthetic process. "
                "No real traffic or delivery data is used."
            )
    st.subheader("Scenario definitions")
    st.dataframe(
        pd.DataFrame(
            [
                {"Scenario": scenario["label"], "Description": scenario["description"]}
                for scenario in SCENARIOS
            ]
        ),
        width='stretch',
        hide_index=True,
    )
