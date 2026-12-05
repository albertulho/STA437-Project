import pandas as pd

class TravelQuery:
    """A class to query the air travel data."""

    def __init__(self, data: pd.DataFrame):
        self.data = data

    def get_dir_mean_delay(self) -> pd.DataFrame:
        """Get the mean arrival delay and count of flights for each route."""
        return (
            self.data.groupby(['Origin', 'Dest'])
            .agg(
                mean_arr_delay=('ArrDelay', 'mean'),
                count=('ArrDelay', 'size')
            )
            .reset_index()
        )

    def get_route_delay(self) -> pd.DataFrame:
        """Get mean arrival delay and count for unordered Origin-Dest pairs."""
        route_data = self.data.assign(
            Airport1=self.data[['Origin', 'Dest']].min(axis=1),
            Airport2=self.data[['Origin', 'Dest']].max(axis=1),
        )

        return (
            route_data.groupby(['Airport1', 'Airport2'])
            .agg(
                mean_arr_delay=('ArrDelay', 'mean'),
                dev_arr_delay=('ArrDelay', 'std'),
                count=('ArrDelay', 'size')
            )
            .reset_index()
        )