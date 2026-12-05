import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy.contrasts import Treatment

from src.utility import calculate_airport_mds_coordinates


def _fit_route_model_formulas(
    model_data: pd.DataFrame, formulas: dict[str, str]
) -> tuple[pd.DataFrame, dict[str, object]]:
    models = {
        model_name: smf.ols(formula, data=model_data).fit()
        for model_name, formula in formulas.items()
    }
    comparison = pd.DataFrame(
        [
            {
                "Model": model_name,
                "Observations": int(model.nobs),
                "R^2": model.rsquared,
                "Adjusted R^2": model.rsquared_adj,
                "RMSE": np.sqrt(model.mse_resid),
                "AIC": model.aic,
            }
            for model_name, model in models.items()
        ]
    )
    return comparison, models


def compare_scheduled_time_models(
    travel_data: pd.DataFrame, test_fraction: float = 0.2, random_state: int = 42
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit scheduled-time models and compare held-out arrival-delay performance."""
    model_data = travel_data[["CRSElapsedTime", "ArrDelay"]].dropna().copy()
    model_data = model_data.loc[model_data["CRSElapsedTime"] > 0].copy()
    model_data["LogCRSElapsedTime"] = np.log(model_data["CRSElapsedTime"])
    model_data["CRSElapsedTimeSquared"] = model_data["CRSElapsedTime"] ** 2

    row_order = np.random.default_rng(random_state).permutation(len(model_data))
    test_size = int(np.ceil(test_fraction * len(model_data)))
    train_data = model_data.iloc[row_order[test_size:]]
    test_data = model_data.iloc[row_order[:test_size]]
    formulas = {
        "Linear": "ArrDelay ~ CRSElapsedTime",
        "Log": "ArrDelay ~ LogCRSElapsedTime",
        "Quadratic": "ArrDelay ~ CRSElapsedTime + CRSElapsedTimeSquared",
        "Spline (5 df)": "ArrDelay ~ bs(CRSElapsedTime, df=5, degree=3)",
    }
    models = {}
    results = []
    actual_delay = test_data["ArrDelay"].to_numpy()

    for model_name, formula in formulas.items():
        fitted_model = smf.ols(formula, data=train_data).fit()
        predicted_delay = fitted_model.predict(test_data).to_numpy()
        residuals = actual_delay - predicted_delay
        models[model_name] = fitted_model
        results.append(
            {
                "Model": model_name,
                "Test RMSE": np.sqrt(np.mean(residuals**2)),
                "Test MAE": np.mean(np.abs(residuals)),
                "Test R^2": 1
                - np.sum(residuals**2)
                / np.sum((actual_delay - actual_delay.mean()) ** 2),
            }
        )

    comparison = (
        pd.DataFrame(results).sort_values("Test RMSE").reset_index(drop=True)
    )
    return comparison, models


def fit_baseline_ols_models(
    travel_data: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit five baseline arrival-delay OLS models with shared complete cases."""
    model_data = travel_data[
        [
            "ArrDelay",
            "CRSElapsedTime",
            "Origin",
            "Dest",
            "Reporting_Airline",
        ]
    ].dropna()
    formulas = {
        "CRS": "ArrDelay ~ CRSElapsedTime",
        "Airports": "ArrDelay ~ C(Origin) + C(Dest)",
        "Airports + CRS": "ArrDelay ~ C(Origin) + C(Dest) + CRSElapsedTime",
        "Airports + Airline": (
            "ArrDelay ~ C(Origin) + C(Dest) + C(Reporting_Airline)"
        ),
        "Full": (
            "ArrDelay ~ C(Origin) + C(Dest) + C(Reporting_Airline) "
            "+ CRSElapsedTime"
        ),
    }
    return _fit_route_model_formulas(model_data, formulas)


def fit_route_feature_models(
    travel_data: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit arrival-delay models using route features, CRS time, and carrier."""
    model_data = travel_data[
        [
            "ArrDelay",
            "OriginLatitude",
            "OriginLongitude",
            "DestinationLatitude",
            "DestinationLongitude",
            "HaversineDistanceKm",
            "CRSElapsedTime",
            "Reporting_Airline",
        ]
    ].dropna()
    coordinates = (
        "OriginLatitude + OriginLongitude + "
        "DestinationLatitude + DestinationLongitude"
    )
    formulas = {
        "Coordinates + CRS + carrier": (
            f"ArrDelay ~ {coordinates} + CRSElapsedTime + C(Reporting_Airline)"
        ),
        "Distance + CRS + carrier": (
            "ArrDelay ~ HaversineDistanceKm + CRSElapsedTime "
            "+ C(Reporting_Airline)"
        ),
        "Coordinates + distance + CRS + carrier": (
            f"ArrDelay ~ {coordinates} + HaversineDistanceKm "
            "+ CRSElapsedTime + C(Reporting_Airline)"
        ),
    }
    return _fit_route_model_formulas(model_data, formulas)


def fit_mds_route_feature_models(
    travel_data: pd.DataFrame, airport_data: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    """Fit route models replacing raw coordinates with a 2D metric MDS embedding."""
    airport_mds_coordinates = calculate_airport_mds_coordinates(airport_data)
    model_data = travel_data.copy()
    for endpoint, airport_column in (("Origin", "Origin"), ("Destination", "Dest")):
        for dimension in ("MDS1", "MDS2"):
            model_data[f"{endpoint}{dimension}"] = model_data[airport_column].map(
                airport_mds_coordinates[dimension]
            )
    model_data = model_data[
        [
            "ArrDelay",
            "OriginMDS1",
            "OriginMDS2",
            "DestinationMDS1",
            "DestinationMDS2",
            "HaversineDistanceKm",
            "CRSElapsedTime",
            "Reporting_Airline",
        ]
    ].dropna()
    coordinates = "OriginMDS1 + OriginMDS2 + DestinationMDS1 + DestinationMDS2"
    formulas = {
        "MDS coordinates + CRS + carrier": (
            f"ArrDelay ~ {coordinates} + CRSElapsedTime + C(Reporting_Airline)"
        ),
        "Distance + CRS + carrier": (
            "ArrDelay ~ HaversineDistanceKm + CRSElapsedTime "
            "+ C(Reporting_Airline)"
        ),
        "MDS coordinates + distance + CRS + carrier": (
            f"ArrDelay ~ {coordinates} + HaversineDistanceKm "
            "+ CRSElapsedTime + C(Reporting_Airline)"
        ),
    }
    comparison, models = _fit_route_model_formulas(model_data, formulas)
    return comparison, models, airport_mds_coordinates


def fit_crs_route_feature_models(
    travel_data: pd.DataFrame, airport_data: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Fit CRS models using endpoint coordinates, route distance, or MDS coordinates."""
    airport_mds_coordinates = calculate_airport_mds_coordinates(airport_data)
    model_data = travel_data.copy()
    for endpoint, airport_column in (("Origin", "Origin"), ("Destination", "Dest")):
        for dimension in ("MDS1", "MDS2"):
            model_data[f"{endpoint}{dimension}"] = model_data[airport_column].map(
                airport_mds_coordinates[dimension]
            )
    model_data = model_data[
        [
            "ArrDelay",
            "CRSElapsedTime",
            "OriginLatitude",
            "OriginLongitude",
            "DestinationLatitude",
            "DestinationLongitude",
            "HaversineDistanceKm",
            "OriginMDS1",
            "OriginMDS2",
            "DestinationMDS1",
            "DestinationMDS2",
        ]
    ].dropna()
    coordinates = (
        "OriginLatitude + OriginLongitude + "
        "DestinationLatitude + DestinationLongitude"
    )
    mds_coordinates = "OriginMDS1 + OriginMDS2 + DestinationMDS1 + DestinationMDS2"
    formulas = {
        "Origin/destination coordinates": f"CRSElapsedTime ~ {coordinates}",
        "Haversine distance": "CRSElapsedTime ~ HaversineDistanceKm",
        "MDS coordinates": f"CRSElapsedTime ~ {mds_coordinates}",
    }
    comparison, models = _fit_route_model_formulas(model_data, formulas)
    residuals = pd.DataFrame(
        {
            "CoordinateCRSResidual": models[
                "Origin/destination coordinates"
            ].resid,
            "DistanceCRSResidual": models["Haversine distance"].resid,
            "MDSCRSResidual": models["MDS coordinates"].resid,
        },
        index=model_data.index,
    )
    return comparison, models, airport_mds_coordinates, residuals


def fit_arrival_delay_residual_models(
    travel_data: pd.DataFrame, crs_residuals: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Fit full arrival-delay models replacing CRS with each CRS-model residual."""
    residual_columns = [
        "CoordinateCRSResidual",
        "DistanceCRSResidual",
        "MDSCRSResidual",
    ]
    model_data = travel_data[
        ["ArrDelay", "Origin", "Dest", "Reporting_Airline"]
    ].join(crs_residuals[residual_columns], how="inner")
    model_data = model_data.dropna()
    common_predictors = "C(Origin) + C(Dest) + C(Reporting_Airline)"
    formulas = {
        "Coordinate CRS residual": (
            f"ArrDelay ~ {common_predictors} + CoordinateCRSResidual"
        ),
        "Distance CRS residual": (
            f"ArrDelay ~ {common_predictors} + DistanceCRSResidual"
        ),
        "MDS CRS residual": f"ArrDelay ~ {common_predictors} + MDSCRSResidual",
    }
    return _fit_route_model_formulas(model_data, formulas)


def fit_date_adjusted_distance_residual_model(
    travel_data: pd.DataFrame, crs_residuals: pd.DataFrame
) -> tuple[pd.DataFrame, object]:
    """Fit the full arrival-delay model with distance residual and date effects."""
    model_data = travel_data[
        ["ArrDelay", "Origin", "Dest", "Reporting_Airline", "FlightDate"]
    ].join(crs_residuals[["DistanceCRSResidual"]], how="inner")
    model_data = model_data.dropna()
    formula = (
        "ArrDelay ~ C(Origin) + C(Dest) + C(Reporting_Airline) "
        "+ DistanceCRSResidual + C(FlightDate, Treatment)"
    )
    comparison, models = _fit_route_model_formulas(
        model_data, {"Distance CRS residual + date effects": formula}
    )
    return comparison, models["Distance CRS residual + date effects"]
