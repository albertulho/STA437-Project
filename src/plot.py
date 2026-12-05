from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.figure import Figure

from src.load import load_airports


def _save_report_plot(fig: Figure, filename: str) -> None:
    plots_dir = Path(__file__).resolve().parent.parent / "report" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(plots_dir / filename, dpi=300, bbox_inches="tight")


def plot_destination_arrival_delay_heatmaps(
    flights_by_year: Mapping[int, pd.DataFrame],
) -> Figure:
    """Plot mean arrival delays by destination airport and sample date."""
    if not flights_by_year:
        raise ValueError("Provide flight data for at least one year.")

    airport_codes = load_airports(top50_only=True)["iata_code"].tolist()
    if len(airport_codes) != 50:
        raise ValueError(f"Expected 50 top airports, found {len(airport_codes)}.")

    mean_delays_by_year: dict[int, pd.DataFrame] = {}
    dates_by_year: dict[int, list[pd.Timestamp]] = {}
    for year, flights in sorted(flights_by_year.items()):
        completed = flights.loc[
            (flights["FlightStatus"] == "Completed")
            & flights["ArrDelay"].notna()
        ].copy()
        if completed.empty:
            raise ValueError(
                f"No completed flights with arrival delays for {year}."
            )

        completed["FlightDate"] = pd.to_datetime(completed["FlightDate"])
        dates = sorted(pd.to_datetime(flights["FlightDate"]).dropna().unique())
        if len(dates) != 14:
            raise ValueError(
                f"Expected 14 sample dates for {year}, found {len(dates)}."
            )

        mean_delays = completed.pivot_table(
            index="Dest",
            columns="FlightDate",
            values="ArrDelay",
            aggfunc="mean",
        ).reindex(index=airport_codes, columns=dates)
        if mean_delays.shape != (50, 14):
            raise ValueError(
                f"Expected a 50-by-14 delay matrix for {year}, "
                f"found {mean_delays.shape}."
            )
        mean_delays_by_year[year] = mean_delays
        dates_by_year[year] = dates

    finite_delays = np.concatenate(
        [
            matrix.to_numpy(dtype=float).ravel()
            for matrix in mean_delays_by_year.values()
        ]
    )
    finite_delays = finite_delays[np.isfinite(finite_delays)]
    if finite_delays.size == 0:
        raise ValueError("No airport/date arrival-delay values are available.")
    color_limit = float(np.max(np.abs(finite_delays)))
    if color_limit == 0:
        color_limit = 1.0

    years = list(mean_delays_by_year)
    fig, axes = plt.subplots(
        1,
        len(years),
        figsize=(10 * len(years), 18),
        sharey=False,
        squeeze=False,
        constrained_layout=True,
    )
    axes = axes.ravel()
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#d9d9d9")
    for ax, year in zip(axes, years):
        image = ax.imshow(
            np.ma.masked_invalid(mean_delays_by_year[year].to_numpy(dtype=float)),
            aspect="auto",
            cmap=cmap,
            vmin=-color_limit,
            vmax=color_limit,
            interpolation="nearest",
        )
        ax.set_title(str(year))
        ax.set_xticks(range(len(dates_by_year[year])))
        ax.set_xticklabels(
            [
                pd.Timestamp(date).strftime("%b %d")
                for date in dates_by_year[year]
            ],
            rotation=45,
            ha="right",
        )
        ax.set_yticks(range(len(airport_codes)))
        ax.set_yticklabels(airport_codes, fontsize=7)
        ax.set_xlabel("Sample date")

    axes[0].set_ylabel("Destination airport")
    fig.suptitle("Mean Arrival Delay by Destination Airport and Sample Date")
    fig.colorbar(
        image,
        ax=axes.tolist(),
        label="Mean arrival delay (minutes)",
        shrink=0.75,
    )
    _save_report_plot(fig, "destination_arrival_delay_heatmaps.png")
    return fig


def plot_arrival_delay_distribution(
    flights_by_year: Mapping[int, pd.DataFrame],
) -> Figure:
    """Plot completed-flight arrival delays and mark 1.5*IQR outliers by year."""
    if not flights_by_year:
        raise ValueError("Provide flight data for at least one year.")

    delays_by_year: dict[int, pd.Series] = {}
    outliers_by_year: dict[int, pd.Series] = {}
    inlier_minima: list[float] = []
    inlier_maxima: list[float] = []

    for year, flights in sorted(flights_by_year.items()):
        completed = flights.loc[
            (flights["FlightStatus"] == "Completed")
            & flights["ArrDelay"].notna()
        ]
        delays = completed["ArrDelay"]
        if delays.empty:
            raise ValueError(
                f"No completed flights with arrival delays for {year}."
            )

        q1, q3 = delays.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outlier_mask = (delays < lower_fence) | (delays > upper_fence)
        inliers = delays.loc[~outlier_mask]

        delays_by_year[year] = delays
        outliers_by_year[year] = delays.loc[outlier_mask]
        inlier_minima.append(float(inliers.min()))
        inlier_maxima.append(float(inliers.max()))

    zoom_span = max(inlier_maxima) - min(inlier_minima)
    margin = max(5.0, zoom_span * 0.1)
    zoom_min = min(min(inlier_minima), 0.0) - margin
    zoom_max = max(max(inlier_maxima), 0.0) + margin
    histogram_bins = np.linspace(zoom_min, zoom_max, 81)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    year_colors = {
        year: colors[i % len(colors)]
        for i, year in enumerate(delays_by_year)
    }

    fig, (histogram_ax, outlier_ax) = plt.subplots(
        2,
        1,
        figsize=(12, 8),
        gridspec_kw={"height_ratios": [4, 1]},
    )

    for year, delays in delays_by_year.items():
        histogram_ax.hist(
            delays.loc[delays.between(zoom_min, zoom_max)],
            bins=histogram_bins,
            alpha=0.55,
            color=year_colors[year],
            label=str(year),
        )

    histogram_ax.axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
        label="No delay",
    )
    histogram_ax.set_title(
        "Arrival Delays Near the IQR Range; Outliers Shown Below"
    )
    histogram_ax.set_xlabel("Arrival delay (minutes; zoomed)")
    histogram_ax.set_ylabel("Number of flights")
    histogram_ax.legend()
    histogram_ax.grid(axis="y", alpha=0.2)

    year_labels = [str(year) for year in outliers_by_year]
    track_positions = np.arange(len(year_labels)) * 0.45
    rng = np.random.default_rng(42)
    for position, (year, outliers) in enumerate(outliers_by_year.items()):
        jitter = rng.uniform(-0.12, 0.12, len(outliers))
        outlier_ax.scatter(
            outliers,
            track_positions[position] + jitter,
            color=year_colors[year],
            alpha=0.35,
            s=8,
            linewidths=0,
            rasterized=True,
            label=f"{year} IQR outliers",
        )

    linear_limit = max(
        10.0,
        max(abs(float(value)) for value in inlier_minima),
        max(abs(float(value)) for value in inlier_maxima),
    )
    outlier_ax.set_xscale("symlog", linthresh=linear_limit)
    outlier_ax.axvline(0, color="black", linestyle="--", linewidth=1)
    outlier_ax.set_yticks(track_positions, year_labels)
    outlier_ax.set_ylim(-0.35, track_positions[-1] + 0.5)
    outlier_ax.set_xlabel("Arrival delay (minutes; full range, symlog scale)")
    outlier_ax.set_ylabel("Year")
    outlier_ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=len(year_labels),
    )
    outlier_ax.grid(axis="x", alpha=0.2)

    fig.tight_layout(rect=(0, 0, 0.78, 1))
    _save_report_plot(fig, "arrival_delay_distribution.png")
    return fig


def plot_daily_arrival_delay_boxplots(
    flights_by_year: Mapping[int, pd.DataFrame],
) -> Figure:
    """Plot sample-day arrival delays and mark daily IQR outliers by year."""
    if not flights_by_year:
        raise ValueError("Provide flight data for at least one year.")

    daily_delays: dict[int, dict[str, pd.Series]] = {}
    daily_outliers: dict[int, dict[str, pd.Series]] = {}

    for year, flights in sorted(flights_by_year.items()):
        completed = flights.loc[
            (flights["FlightStatus"] == "Completed")
            & flights["ArrDelay"].notna()
        ].copy()
        if completed.empty:
            raise ValueError(
                f"No completed flights with arrival delays for {year}."
            )

        sample_start = pd.to_datetime(flights["FlightDate"]).min().normalize()
        completed["_sample_day"] = (
            pd.to_datetime(completed["FlightDate"]).dt.normalize() - sample_start
        ).dt.days + 1
        daily_delays[year] = {}
        daily_outliers[year] = {}

        for sample_day, day_flights in completed.groupby("_sample_day", sort=True):
            delays = day_flights["ArrDelay"]
            q1, q3 = delays.quantile([0.25, 0.75])
            iqr = q3 - q1
            lower_fence = q1 - 1.5 * iqr
            upper_fence = q3 + 1.5 * iqr
            outlier_mask = (delays < lower_fence) | (delays > upper_fence)

            daily_delays[year][int(sample_day)] = delays
            daily_outliers[year][int(sample_day)] = delays.loc[outlier_mask]

    sample_days = sorted(
        {sample_day for year_days in daily_delays.values() for sample_day in year_days}
    )
    positions = {sample_day: i for i, sample_day in enumerate(sample_days)}
    years = list(daily_delays)
    offsets = (
        np.linspace(-0.2, 0.2, len(years))
        if len(years) > 1
        else np.array([0.0])
    )
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    markers = ("o", "^", "s", "D")
    rng = np.random.default_rng(42)

    fig, (box_ax, outlier_ax) = plt.subplots(
        2,
        1,
        figsize=(14, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [4, 2]},
    )

    for year_index, year in enumerate(years):
        color = colors[year_index % len(colors)]
        marker = markers[year_index % len(markers)]
        year_box_data: list[np.ndarray] = []
        year_box_positions: list[float] = []

        for sample_day, delays in daily_delays[year].items():
            position = positions[sample_day] + offsets[year_index]
            year_box_data.append(delays.to_numpy())
            year_box_positions.append(position)

            outliers = daily_outliers[year][sample_day]
            if not outliers.empty:
                jitter = rng.uniform(-0.045, 0.045, len(outliers))
                outlier_ax.scatter(
                    position + jitter,
                    outliers,
                    color=color,
                    marker=marker,
                    alpha=0.4,
                    s=8,
                    linewidths=0,
                    rasterized=True,
                )

        box = box_ax.boxplot(
            year_box_data,
            positions=year_box_positions,
            widths=0.34,
            patch_artist=True,
            showfliers=False,
            whis=1.5,
            manage_ticks=False,
            medianprops={"color": "black", "linewidth": 1},
            whiskerprops={"color": color, "linewidth": 0.9},
            capprops={"color": color, "linewidth": 0.9},
        )
        for box_patch in box["boxes"]:
            box_patch.set_facecolor(color)
            box_patch.set_alpha(0.65)

    year_legend = [
        Patch(
            facecolor=colors[i % len(colors)],
            edgecolor=colors[i % len(colors)],
            alpha=0.65,
            label=str(year),
        )
        for i, year in enumerate(years)
    ]
    box_ax.legend(handles=year_legend, title="Year")
    box_ax.set_title("Arrival Delays by Sample Day")
    box_ax.set_ylabel("Arrival delay (minutes)")
    box_ax.grid(axis="y", alpha=0.2)

    outlier_legend = [
        Line2D(
            [0],
            [0],
            color=colors[i % len(colors)],
            marker=markers[i % len(markers)],
            linestyle="",
            markersize=5,
            label=f"{year} daily IQR outliers",
        )
        for i, year in enumerate(years)
    ]
    outlier_ax.legend(handles=outlier_legend, title="IQR outliers by year")
    outlier_ax.set_yscale("symlog", linthresh=60)
    outlier_ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    outlier_ax.set_ylabel("Outlier delay\n(minutes; symlog)")
    outlier_ax.set_xlabel("Day number from the start of each sample period")
    outlier_ax.set_xticks(
        range(len(sample_days)),
        [f"Day {sample_day}" for sample_day in sample_days],
        rotation=45,
        ha="right",
    )
    outlier_ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Daily Arrival Delays: 2017 vs 2022 (Aligned by Sample Day)\n"
        "Boxes show quartiles and 1.5*IQR whiskers; colored points are daily outliers"
    )
    fig.tight_layout()
    _save_report_plot(fig, "daily_arrival_delay_boxplots.png")
    return fig
