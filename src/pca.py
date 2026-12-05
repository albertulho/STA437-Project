"""Airport-level feature engineering and pooled PCA for 2017 and 2022."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.model import fit_crs_route_feature_models
from src.utility import build_travel_feature_data


ROOT = Path(__file__).resolve().parent.parent
YEARS = (2017, 2022)
FEATURES = [
    "Traffic",
    "Connectivity",
    "Route_HHI",
    "Carrier_Diversity",
    "Mean_Predicted_Route_CRS",
    "Avg_ArrDelay",
    "SD_ArrDelay",
]
REQUIRED_FLIGHT_COLUMNS = {
    "Year",
    "Origin",
    "Dest",
    "CRSElapsedTime",
    "ArrDelay",
}


def _airport_codes(airports: pd.DataFrame) -> list[str]:
    """Return the 50 airport identifiers from the supplied airport table."""
    code_column = "iata_code" if "iata_code" in airports else "Airport"
    if code_column not in airports:
        raise ValueError("Airport table must contain 'iata_code' or 'Airport'.")

    airport_rows = airports
    if "is_top50_origin" in airports:
        airport_rows = airports.loc[airports["is_top50_origin"].eq(1)]
    codes = (
        airport_rows[code_column]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
        .unique()
        .tolist()
    )
    if len(codes) != 50:
        raise ValueError(f"Expected 50 unique top airports; found {len(codes)}.")
    return sorted(codes)


def build_airport_year_features(
    flights: pd.DataFrame, airports: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Aggregate flight records into one feature row per airport and year."""
    missing_columns = REQUIRED_FLIGHT_COLUMNS.difference(flights.columns)
    if missing_columns:
        raise ValueError(f"Flight data is missing columns: {sorted(missing_columns)}")

    carrier_column = next(
        (column for column in ("Carrier", "Reporting_Airline") if column in flights),
        None,
    )
    if carrier_column is None:
        raise ValueError("Flight data must contain 'Carrier' or 'Reporting_Airline'.")

    airport_list = _airport_codes(airports)
    data = flights.copy()
    data["Year"] = pd.to_numeric(data["Year"], errors="coerce")
    data = data.loc[data["Year"].isin(YEARS)].copy()
    data["Year"] = data["Year"].astype(int)
    for column in ("Origin", "Dest", carrier_column):
        data[column] = data[column].astype("string").str.strip().str.upper()
    data["CRSElapsedTime"] = pd.to_numeric(data["CRSElapsedTime"], errors="coerce")
    data["ArrDelay"] = pd.to_numeric(data["ArrDelay"], errors="coerce")
    data[["CRSElapsedTime", "ArrDelay"]] = data[
        ["CRSElapsedTime", "ArrDelay"]
    ].replace([np.inf, -np.inf], np.nan)

    if data[["Origin", "Dest", carrier_column]].isna().any().any():
        raise ValueError("Airport endpoints and carrier identifiers cannot be missing.")
    if set(data["Year"].unique()) != set(YEARS):
        raise ValueError(f"Flight data must contain both years: {YEARS}.")

    travel_with_distance, *_ = build_travel_feature_data(data, airports)
    training_data = travel_with_distance.loc[
        travel_with_distance["Year"].eq(2017)
    ]
    _, crs_models, _, _ = fit_crs_route_feature_models(training_data, airports)
    distance_model = crs_models["Haversine distance"]
    route_predictions = travel_with_distance[
        ["Origin", "Dest", "HaversineDistanceKm"]
    ].copy()
    endpoint_order = np.sort(
        route_predictions[["Origin", "Dest"]].to_numpy(dtype=str), axis=1
    )
    route_predictions["Route_A"] = endpoint_order[:, 0]
    route_predictions["Route_B"] = endpoint_order[:, 1]
    route_predictions = route_predictions.drop_duplicates(["Route_A", "Route_B"])
    route_predictions["Predicted_CRS_Time"] = distance_model.predict(route_predictions)
    if not np.isfinite(route_predictions["Predicted_CRS_Time"].to_numpy()).all():
        raise ValueError("Distance-based CRS predictions must be finite.")
    data = travel_with_distance

    # Treat a flight as one airport-involving observation, even if a self-route
    # appears in the source. Its other endpoint defines the connected airport.
    data = data.reset_index(drop=True)
    data["_flight_id"] = np.arange(len(data))
    departures = data[
        ["_flight_id", "Year", "Origin", "Dest", carrier_column]
    ].rename(
        columns={
            "Origin": "Airport",
            "Dest": "ConnectedAirport",
            carrier_column: "Carrier",
        }
    )
    arrivals = data[
        ["_flight_id", "Year", "Dest", "Origin", carrier_column]
    ].rename(
        columns={
            "Dest": "Airport",
            "Origin": "ConnectedAirport",
            carrier_column: "Carrier",
        }
    )
    involved = pd.concat([departures, arrivals], ignore_index=True)
    involved = involved.loc[involved["Airport"].isin(airport_list)]
    involved = involved.drop_duplicates(["_flight_id", "Airport"])

    unique_airport_routes = involved[
        ["Airport", "Year", "ConnectedAirport"]
    ].drop_duplicates()
    route_endpoints = np.sort(
        unique_airport_routes[["Airport", "ConnectedAirport"]].to_numpy(dtype=str),
        axis=1,
    )
    unique_airport_routes["Route_A"] = route_endpoints[:, 0]
    unique_airport_routes["Route_B"] = route_endpoints[:, 1]
    unique_airport_routes = unique_airport_routes.merge(
        route_predictions[
            ["Route_A", "Route_B", "Predicted_CRS_Time"]
        ].drop_duplicates(["Route_A", "Route_B"]),
        on=["Route_A", "Route_B"],
        how="left",
        validate="many_to_one",
    )
    if unique_airport_routes["Predicted_CRS_Time"].isna().any():
        raise ValueError("A unique airport route is missing its distance-based CRS prediction.")
    route_time_means = unique_airport_routes.groupby(
        ["Airport", "Year"], observed=True
    ).agg(Mean_Predicted_Route_CRS=("Predicted_CRS_Time", "mean"))

    base = involved.groupby(["Airport", "Year"], observed=True).agg(
        Flight_Count=("_flight_id", "size"),
    )

    connected_counts = (
        involved.groupby(["Airport", "Year", "ConnectedAirport"], observed=True)
        .size()
        .rename("Route_Flights")
    )
    route_shares = connected_counts / connected_counts.groupby(
        level=["Airport", "Year"]
    ).transform("sum")
    route_metrics = pd.concat(
        [
            connected_counts.groupby(level=["Airport", "Year"]).size().rename(
                "Connectivity"
            ),
            route_shares.pow(2)
            .groupby(level=["Airport", "Year"])
            .sum()
            .rename("Route_HHI"),
        ],
        axis=1,
    )

    carrier_counts = (
        involved.groupby(["Airport", "Year", "Carrier"], observed=True)
        .size()
        .rename("Carrier_Flights")
    )
    carrier_shares = carrier_counts / carrier_counts.groupby(
        level=["Airport", "Year"]
    ).transform("sum")
    carrier_entropy = (
        -(carrier_shares * np.log(carrier_shares))
        .groupby(level=["Airport", "Year"])
        .sum()
        .rename("Carrier_Diversity")
    )

    arrival_delays = data.loc[
        data["Dest"].isin(airport_list), ["Dest", "Year", "ArrDelay"]
    ]
    delay_metrics = arrival_delays.groupby(["Dest", "Year"], observed=True)[
        "ArrDelay"
    ].agg(Avg_ArrDelay="mean", SD_ArrDelay="std", Delay_Observations="count")
    delay_metrics.index = delay_metrics.index.set_names(["Airport", "Year"])

    all_pairs = pd.MultiIndex.from_product(
        [airport_list, YEARS], names=["Airport", "Year"]
    )
    summary = (
        base.join(route_metrics)
        .join(route_time_means)
        .join(carrier_entropy)
        .join(delay_metrics)
        .reindex(all_pairs)
        .reset_index()
    )

    if summary["Flight_Count"].isna().any():
        missing_pairs = summary.loc[
            summary["Flight_Count"].isna(), ["Airport", "Year"]
        ].to_dict("records")
        raise ValueError(f"Airports without any flights in a year: {missing_pairs}")

    insufficient = summary.loc[
        summary["Delay_Observations"].fillna(0).lt(2), ["Airport", "Year"]
    ]
    if not insufficient.empty:
        raise ValueError(
            "At least two non-missing arrival delays are required per airport-year "
            f"to calculate SD_ArrDelay: {insufficient.to_dict('records')}"
        )

    summary["Traffic"] = np.log1p(summary["Flight_Count"])
    features = summary[FEATURES].copy()
    if features.isna().any().any() or not np.isfinite(features.to_numpy()).all():
        bad = features.columns[
            features.isna().any() | ~np.isfinite(features.to_numpy()).all(axis=0)
        ].tolist()
        raise ValueError(f"Non-finite or missing feature values remain: {bad}")

    result = summary[["Airport", "Year"] + FEATURES].sort_values(
        ["Airport", "Year"]
    ).reset_index(drop=True)
    if result.duplicated(["Airport", "Year"]).any():
        raise AssertionError("Airport-year keys are not unique.")
    if len(result) != 100 or result["Airport"].nunique() != 50:
        raise AssertionError("Expected 100 rows covering exactly 50 airports.")
    if result.groupby("Airport")["Year"].nunique().ne(2).any():
        raise AssertionError("Every airport must have observations in both years.")

    diagnostics = {
        "missing_scheduled_times": int(data["CRSElapsedTime"].isna().sum()),
        "missing_arrival_delays": int(data["ArrDelay"].isna().sum()),
        "flights_included": int(len(data)),
        "distance_model_observations": int(distance_model.nobs),
        "distance_model_r2": float(distance_model.rsquared),
        "distance_model_intercept": float(distance_model.params["Intercept"]),
        "distance_model_slope": float(
            distance_model.params["HaversineDistanceKm"]
        ),
        "unique_route_pairs": int(len(route_predictions)),
    }
    return result, diagnostics


def _elbow_component(eigenvalues: np.ndarray) -> tuple[int, bool]:
    """Estimate the scree elbow as the largest distance from the endpoint chord."""
    component_axis = np.arange(1, len(eigenvalues) + 1, dtype=float)
    first = np.array([component_axis[0], eigenvalues[0]])
    last = np.array([component_axis[-1], eigenvalues[-1]])
    points = np.column_stack([component_axis, eigenvalues])
    chord = last - first
    distances = np.abs(
        chord[0] * (first[1] - points[:, 1])
        - (first[0] - points[:, 0]) * chord[1]
    ) / np.linalg.norm(chord)
    distances[[0, -1]] = 0.0
    order = np.argsort(distances)
    elbow = int(order[-1] + 1)
    ambiguous = distances[order[-1]] == 0 or (
        len(order) > 2 and distances[order[-2]] >= 0.95 * distances[order[-1]]
    )
    return elbow, bool(ambiguous)


def _extreme_labels(scores: pd.DataFrame, count: int = 2) -> set[int]:
    """Select a small set of extreme observations for readable score labels."""
    selected: set[int] = set()
    for component in ("PC1", "PC2"):
        selected.update(scores[component].nlargest(count).index)
        selected.update(scores[component].nsmallest(count).index)
    return selected


def _make_plots(
    scores: pd.DataFrame,
    loadings: pd.DataFrame,
    eigenvalues: np.ndarray,
    explained: np.ndarray,
    cumulative: np.ndarray,
    elbow: int,
    output_dir: Path,
) -> dict[str, plt.Figure]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures: dict[str, plt.Figure] = {}
    component_numbers = np.arange(1, len(eigenvalues) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(component_numbers, eigenvalues, marker="o", color="#285f8f")
    ax.axvline(elbow, color="#c44e52", linestyle="--", label=f"Estimated elbow: PC{elbow}")
    ax.set(
        title="Pooled PCA Scree Plot",
        xlabel="Principal component",
        ylabel="Eigenvalue",
        xticks=component_numbers,
    )
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    figures["scree"] = fig

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(component_numbers, explained * 100, color="#4c86a8", label="Individual")
    ax.set(
        title="Explained Variance by Principal Component",
        xlabel="Principal component",
        ylabel="Variance explained (%)",
        xticks=component_numbers,
    )
    cumulative_ax = ax.twinx()
    cumulative_ax.plot(
        component_numbers,
        cumulative * 100,
        color="#d07a35",
        marker="o",
        label="Cumulative",
    )
    cumulative_ax.set_ylabel("Cumulative variance explained (%)")
    cumulative_ax.set_ylim(0, 105)
    for count in (2, 3, 4):
        cumulative_ax.annotate(
            f"{count} PCs: {cumulative[count - 1] * 100:.1f}%",
            (count, cumulative[count - 1] * 100),
            xytext=(5, -17 if count == 3 else 7),
            textcoords="offset points",
            fontsize=8,
        )
    ax.legend(loc="upper left")
    cumulative_ax.legend(loc="center right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    figures["explained_variance"] = fig

    fig, ax = plt.subplots(figsize=(8, 7))
    loading_label_offsets = {
        "Traffic": (-8, 0),
        "Connectivity": (-8, -8),
        "Route_HHI": (-8, 5),
        "Carrier_Diversity": (-8, -8),
        "Mean_Predicted_Route_CRS": (12, 18),
        "Avg_ArrDelay": (10, -10),
        "SD_ArrDelay": (-8, 8),
    }
    for feature, row in loadings.iterrows():
        x, y = row["PC1"], row["PC2"]
        ax.annotate(
            "",
            xy=(x, y),
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": "#285f8f", "lw": 1.6},
        )
        label = feature.replace("Mean_Predicted_Route_CRS", "Mean_Predicted\nRoute_CRS")
        offset_x, offset_y = loading_label_offsets[feature]
        ax.annotate(
            label,
            (x, y),
            xytext=(offset_x, offset_y),
            textcoords="offset points",
            ha="right" if offset_x < 0 else "left",
            va="center",
            fontsize=8,
        )
    ax.axhline(0, color="grey", lw=0.7)
    ax.axvline(0, color="grey", lw=0.7)
    ax.set(
        title="Pooled PCA Loadings (PC1 and PC2)",
        xlabel=f"PC1 ({explained[0] * 100:.1f}% variance)",
        ylabel=f"PC2 ({explained[1] * 100:.1f}% variance)",
        xlim=(-1.15, 1.15),
        ylim=(-1.15, 1.15),
        aspect="equal",
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    figures["loadings"] = fig

    year_colors = {2017: "#2878b5", 2022: "#e07a2d"}
    fig, ax = plt.subplots(figsize=(10, 7))
    for year, group in scores.groupby("Year"):
        ax.scatter(
            group["PC1"],
            group["PC2"],
            label=str(year),
            color=year_colors[int(year)],
            alpha=0.78,
            s=42,
        )
    for label_number, index in enumerate(sorted(_extreme_labels(scores))):
        row = scores.loc[index]
        ax.annotate(
            f"{row['Airport']} ({int(row['Year'])})",
            (row["PC1"], row["PC2"]),
            xytext=(5, 6 if label_number % 2 == 0 else -10),
            textcoords="offset points",
            fontsize=7,
            alpha=0.85,
        )
    ax.axhline(0, color="grey", lw=0.7)
    ax.axvline(0, color="grey", lw=0.7)
    ax.set(
        title="Airport-Year Scores in Pooled PCA Coordinates",
        xlabel=f"PC1 ({explained[0] * 100:.1f}% variance)",
        ylabel=f"PC2 ({explained[1] * 100:.1f}% variance)",
    )
    ax.legend(title="Year")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    figures["scores"] = fig

    movement = scores.pivot(index="Airport", columns="Year", values=["PC1", "PC2"])
    delta_x = movement["PC1"][2022] - movement["PC1"][2017]
    delta_y = movement["PC2"][2022] - movement["PC2"][2017]
    displacement = np.hypot(delta_x, delta_y).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(11, 8))
    for airport in movement.index:
        x0, y0 = movement["PC1"].loc[airport, 2017], movement["PC2"].loc[airport, 2017]
        x1, y1 = movement["PC1"].loc[airport, 2022], movement["PC2"].loc[airport, 2022]
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "->", "color": "#777777", "alpha": 0.48, "lw": 0.9},
        )
    ax.scatter(
        movement["PC1"][2017], movement["PC2"][2017],
        color=year_colors[2017], marker="o", s=38, label="2017 start",
    )
    ax.scatter(
        movement["PC1"][2022], movement["PC2"][2022],
        color=year_colors[2022], marker="s", s=38, label="2022 end",
    )
    for label_number, airport in enumerate(displacement.head(8).index):
        x1, y1 = movement["PC1"].loc[airport, 2022], movement["PC2"].loc[airport, 2022]
        ax.annotate(
            airport,
            (x1, y1),
            xytext=(5, 7 if label_number % 2 == 0 else -11),
            textcoords="offset points",
            fontsize=8,
        )
    ax.axhline(0, color="grey", lw=0.7)
    ax.axvline(0, color="grey", lw=0.7)
    ax.set(
        title="Airport Movement from 2017 to 2022 (Pooled PCA)",
        xlabel=f"PC1 ({explained[0] * 100:.1f}% variance)",
        ylabel=f"PC2 ({explained[1] * 100:.1f}% variance)",
    )
    ax.legend(title="Position")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    figures["movement"] = fig

    for name, figure in figures.items():
        if name != "scores":
            figure.savefig(output_dir / f"pca_{name}.png", dpi=180, bbox_inches="tight")
    return figures


def _print_interpretation(
    features: pd.DataFrame,
    scores: pd.DataFrame,
    loadings: pd.DataFrame,
    explained: np.ndarray,
    cumulative: np.ndarray,
    elbow: int,
    ambiguous_elbow: bool,
) -> None:
    print("\nPooled standardization parameters:")
    print(
        features[FEATURES].agg(["mean", "std"]).T.to_string(
            float_format=lambda value: f"{value:.4f}"
        )
    )
    print("\nPCA loading matrix (feature correlations with components):")
    print(loadings.to_string(float_format=lambda value: f"{value:.3f}"))

    elbow_label = f"PC{elbow}"
    if ambiguous_elbow:
        print(
            f"\nScree selection: the endpoint-chord distance heuristic points to "
            f"{elbow_label}, but the elbow is ambiguous because neighboring "
            "candidates have very similar distances."
        )
    else:
        print(
            f"\nScree selection: retain {elbow} components (through {elbow_label}); "
            "the elbow is estimated by maximum perpendicular distance from the "
            "first-to-last eigenvalue chord."
        )
    for component_count in range(1, elbow + 1):
        print(
            f"  PC{component_count}: {explained[component_count - 1] * 100:.2f}% "
            f"individual, {cumulative[component_count - 1] * 100:.2f}% cumulative"
        )
    print(
        "Beyond the estimated elbow, the scree curve is flatter and each additional "
        "component contributes less variance; retaining more components preserves "
        "information but weakens dimensionality reduction."
    )
    for count in (2, 3, 4):
        print(f"  First {count} PCs: {cumulative[count - 1] * 100:.2f}% cumulative")

    print("\nLoading-based interpretation (signs are arbitrary):")
    for component in range(min(elbow, 4)):
        name = f"PC{component + 1}"
        ordered = loadings[name].sort_values()
        negative = ", ".join(
            f"{feature} ({value:.2f})" for feature, value in ordered.head(3).items()
        )
        positive = ", ".join(
            f"{feature} ({value:.2f})" for feature, value in ordered.tail(3).items()
        )
        print(f"  {name}: strongest negative loadings: {negative}")
        print(f"  {name}: strongest positive loadings: {positive}")

    print("\nAirport-year score extremes on the first two components:")
    for component in ("PC1", "PC2"):
        low = scores.nsmallest(5, component)[["Airport", "Year", component]]
        high = scores.nlargest(5, component)[["Airport", "Year", component]]
        print(f"  Lowest {component}:\n{low.to_string(index=False)}")
        print(f"  Highest {component}:\n{high.to_string(index=False)}")

    deltas = scores.pivot(index="Airport", columns="Year", values=["PC1", "PC2"])
    delta_x = deltas["PC1"][2022] - deltas["PC1"][2017]
    delta_y = deltas["PC2"][2022] - deltas["PC2"][2017]
    displacement = np.hypot(delta_x, delta_y)
    print("\nAirport movement summary in the shared pooled coordinate system:")
    print(
        f"  Mean PC1 change: {delta_x.mean():.3f}; "
        f"mean PC2 change: {delta_y.mean():.3f}"
    )
    direction_counts = {
        "PC1 up / PC2 up": int(((delta_x > 0) & (delta_y > 0)).sum()),
        "PC1 up / PC2 down": int(((delta_x > 0) & (delta_y < 0)).sum()),
        "PC1 down / PC2 up": int(((delta_x < 0) & (delta_y > 0)).sum()),
        "PC1 down / PC2 down": int(((delta_x < 0) & (delta_y < 0)).sum()),
    }
    print(f"  Movement directions by airport: {direction_counts}")
    print(
        "  Largest movements (Airport, PC1 change, PC2 change, Euclidean distance):"
    )
    largest = pd.DataFrame(
        {"PC1_change": delta_x, "PC2_change": delta_y, "Distance": displacement}
    ).nlargest(8, "Distance")
    print(largest.to_string(float_format=lambda value: f"{value:.3f}"))
    yearly_means = features.groupby("Year")[FEATURES].mean()
    print("\nMean airport features by year (2022 minus 2017):")
    print(
        pd.DataFrame(
            {"2017": yearly_means.loc[2017], "2022": yearly_means.loc[2022],
             "Change": yearly_means.loc[2022] - yearly_means.loc[2017]}
        ).to_string(float_format=lambda value: f"{value:.3f}")
    )
    print(
        "  A movement toward a feature's loading direction indicates a relative "
        "increase in that standardized feature (and a movement opposite it a "
        "relative decrease); interpret size, connectivity, and delay reliability "
        "jointly from the displayed loading vectors."
    )


def run_analysis(
    data_dir: Path | str | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, object]:
    """Run feature engineering, pooled PCA, plots, and interpretation."""
    source_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
    flights = pd.read_csv(source_dir / "air_travel.csv")
    airports = pd.read_csv(source_dir / "airports.csv")
    airport_year, diagnostics = build_airport_year_features(flights, airports)

    print(f"Loaded {diagnostics['flights_included']:,} flight records for 2017 and 2022.")
    print(
        "2017 distance-based CRS model training observations: "
        f"{diagnostics['distance_model_observations']:,} "
        f"(R-squared {diagnostics['distance_model_r2']:.4f})"
    )
    print(
        "Fitted CRS equation (duration in minutes, distance in km): "
        f"{diagnostics['distance_model_intercept']:.4f} + "
        f"{diagnostics['distance_model_slope']:.6f} * HaversineDistanceKm"
    )
    print(
        "Missing observed scheduled durations excluded from model training: "
        f"{diagnostics['missing_scheduled_times']:,}; feature 5 predicts CRS once "
        "per unique airport pair, then gives each connected pair equal weight."
    )
    print(
        "Unique undirected route pairs with one CRS prediction each: "
        f"{diagnostics['unique_route_pairs']:,}"
    )
    print(
        "Missing arrival delays excluded only from arrival-delay statistics: "
        f"{diagnostics['missing_arrival_delays']:,}"
    )
    feature_matrix = airport_year[FEATURES].to_numpy(dtype=float)
    pooled_mean = feature_matrix.mean(axis=0)
    pooled_std = feature_matrix.std(axis=0, ddof=1)
    if not np.isfinite(feature_matrix).all() or np.any(pooled_std == 0):
        raise ValueError("PCA input has non-finite values or a constant feature.")
    standardized = (feature_matrix - pooled_mean) / pooled_std
    if standardized.shape != (100, 7):
        raise AssertionError(f"Expected a 100 x 7 PCA matrix, got {standardized.shape}.")
    print("\nAirport-year feature matrix (100 rows x 7 numerical columns):")
    print(
        airport_year.set_index(["Airport", "Year"])[FEATURES].to_string(
            float_format=lambda value: f"{value:.3f}"
        )
    )
    print(f"\nNumerical PCA matrix shape: {standardized.shape} (100 observations x 7 features)")
    print("Pooled z-score matrix uses one mean and sample SD per feature across all rows.")

    covariance = np.cov(standardized, rowvar=False, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    explained = eigenvalues / eigenvalues.sum()
    cumulative = np.cumsum(explained)
    elbow, ambiguous_elbow = _elbow_component(eigenvalues)

    scores = pd.DataFrame(
        standardized @ eigenvectors,
        columns=[f"PC{index}" for index in range(1, len(FEATURES) + 1)],
    )
    scores.insert(0, "Year", airport_year["Year"].to_numpy())
    scores.insert(0, "Airport", airport_year["Airport"].to_numpy())
    loadings = pd.DataFrame(
        eigenvectors * np.sqrt(eigenvalues),
        index=FEATURES,
        columns=[f"PC{index}" for index in range(1, len(FEATURES) + 1)],
    )

    figures = _make_plots(
        scores,
        loadings,
        eigenvalues,
        explained,
        cumulative,
        elbow,
        Path(output_dir) if output_dir is not None else ROOT / "report" / "plots",
    )
    _print_interpretation(
        airport_year, scores, loadings, explained, cumulative, elbow, ambiguous_elbow
    )
    print(
        "\nSeparate year-specific PCAs are not comparable coordinate systems: their "
        "loading directions and score axes can differ. This single pooled PCA and "
        "the same pooled feature means and standard deviations provide one shared "
        "basis, so each 2017-to-2022 arrow directly compares airport positions."
    )
    print(
        f"\nSaved {len(figures) - 1} paper plots (score plot not exported) to: "
        f"{Path(output_dir) if output_dir else ROOT / 'report' / 'plots'}"
    )

    return {
        "airport_year": airport_year,
        "feature_matrix": feature_matrix,
        "standardized": standardized,
        "scores": scores,
        "loadings": loadings,
        "eigenvalues": eigenvalues,
        "explained_variance": explained,
        "cumulative_variance": cumulative,
        "elbow": elbow,
        "ambiguous_elbow": ambiguous_elbow,
        "diagnostics": diagnostics,
        "figures": figures,
    }


if __name__ == "__main__":
    run_analysis()
