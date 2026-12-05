import numpy as np
import pandas as pd


def calculate_route_features(
    travel_data: pd.DataFrame, airport_data: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return row-aligned endpoint coordinates and haversine route distances."""
    airport_lookup = airport_data.set_index("iata_code")[
        ["latitude_deg", "longitude_deg"]
    ]
    origin_coordinates = pd.DataFrame(
        {
            "OriginLatitude": travel_data["Origin"].map(
                airport_lookup["latitude_deg"]
            ),
            "OriginLongitude": travel_data["Origin"].map(
                airport_lookup["longitude_deg"]
            ),
        },
        index=travel_data.index,
    )
    destination_coordinates = pd.DataFrame(
        {
            "DestinationLatitude": travel_data["Dest"].map(
                airport_lookup["latitude_deg"]
            ),
            "DestinationLongitude": travel_data["Dest"].map(
                airport_lookup["longitude_deg"]
            ),
        },
        index=travel_data.index,
    )

    if (
        origin_coordinates.isna().any().any()
        or destination_coordinates.isna().any().any()
    ):
        raise ValueError("Airport coordinates are missing for one or more flights.")

    origin_lat = np.radians(origin_coordinates["OriginLatitude"])
    origin_lon = np.radians(origin_coordinates["OriginLongitude"])
    destination_lat = np.radians(destination_coordinates["DestinationLatitude"])
    destination_lon = np.radians(destination_coordinates["DestinationLongitude"])
    delta_lat = destination_lat - origin_lat
    delta_lon = destination_lon - origin_lon
    haversine_a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(origin_lat)
        * np.cos(destination_lat)
        * np.sin(delta_lon / 2) ** 2
    )
    haversine_distance = pd.DataFrame(
        {"HaversineDistanceKm": 2 * 6371 * np.arcsin(np.sqrt(haversine_a))},
        index=travel_data.index,
    )
    return origin_coordinates, destination_coordinates, haversine_distance


def build_travel_feature_data(
    travel_data: pd.DataFrame, airport_data: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Append row-aligned airport coordinates and haversine distance to flight data."""
    origin_coordinates, destination_coordinates, haversine_distance = (
        calculate_route_features(travel_data, airport_data)
    )
    travel_with_features = pd.concat(
        [travel_data, origin_coordinates, destination_coordinates, haversine_distance],
        axis=1,
    )
    return (
        travel_with_features,
        origin_coordinates,
        destination_coordinates,
        haversine_distance,
    )


def calculate_airport_mds_coordinates(airport_data: pd.DataFrame) -> pd.DataFrame:
    """Create a two-dimensional classical MDS embedding of airport distances."""
    airports = airport_data[
        ["iata_code", "latitude_deg", "longitude_deg"]
    ].drop_duplicates("iata_code")
    if airports[["latitude_deg", "longitude_deg"]].isna().any().any():
        raise ValueError("Airport coordinates are missing for MDS.")
    if len(airports) < 2:
        raise ValueError("At least two airports are required for MDS.")

    latitudes = np.radians(airports["latitude_deg"].to_numpy())
    longitudes = np.radians(airports["longitude_deg"].to_numpy())
    delta_lat = latitudes[:, None] - latitudes[None, :]
    delta_lon = longitudes[:, None] - longitudes[None, :]
    haversine_a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(latitudes[:, None])
        * np.cos(latitudes[None, :])
        * np.sin(delta_lon / 2) ** 2
    )
    distances = 2 * 6371 * np.arcsin(np.sqrt(np.clip(haversine_a, 0, 1)))

    centering = np.eye(len(airports)) - np.ones(distances.shape) / len(airports)
    gram_matrix = -0.5 * centering @ (distances**2) @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram_matrix)
    largest_eigenvalues = np.argsort(eigenvalues)[-2:][::-1]
    mds_coordinates = eigenvectors[:, largest_eigenvalues] * np.sqrt(
        np.maximum(eigenvalues[largest_eigenvalues], 0)
    )
    airport_mds_coordinates = pd.DataFrame(
        mds_coordinates,
        columns=["MDS1", "MDS2"],
        index=pd.Index(airports["iata_code"], name="iata_code"),
    )
    return airport_mds_coordinates
