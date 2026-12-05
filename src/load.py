from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).parent.parent / "data"


def load_travel(year: int) -> pd.DataFrame:
    """Load the air travel CSV into a pandas DataFrame."""
    data = pd.read_csv(DATA_DIR / "air_travel.csv")
    return data[data["Year"] == year].copy()


def load_airports(top50_only: bool = True) -> pd.DataFrame:
    """Load airport data, optionally limiting it to top 50 origin airports."""
    airports = pd.read_csv(DATA_DIR / "airports.csv")
    if top50_only:
        airports = airports.loc[airports["is_top50_origin"] == 1]
    return airports.copy()
