"""
Builds data/ from the sibling strava-history-analysis project:

- data/spine.parquet:  that project's spine, plus "Track Points" (0 if there is no GPS track) and
  "Missing Start" / "Missing End": metres on the odometer before the first and after the last GPS
  point. Strava's API trims a few hundred metres off both ends; late GPS fixes show up here too.
- data/tracks.parquet: every recorded GPS point of every activity, one row per point, with columns
  "Activity ID", "timestamp" (UTC), "lat", "lng" (degrees) and "distance" (odometer, m). Points are in recorded order within
  each activity, and activities are in spine order.

This needs the parsers from strava-history-analysis, so run it in that project's environment, from
the root of this repo:

    uv run --project ../strava-history-analysis python scripts/build_data.py

It copies the spine as it is on disk and never polls Strava. To pick up new activities, update the
spine over there first and then rerun this.
"""

import argparse
import os
from pathlib import Path

import polars as pl
from strava_history_analysis.time_series_parser import get_activity_time_series

REPO_ROOT = Path(__file__).resolve().parent.parent


def extract_track(spine: pl.DataFrame, activity: dict, root_path: str) -> pl.DataFrame:
    """All samples with a GPS fix, at the resolution they were recorded at."""
    series = get_activity_time_series(
        spine, activity["Activity ID"], root_path=root_path, resample_1hz=False
    )
    recorded_length = pl.col("distance").max()
    if activity["Filename"].endswith(".json"):
        # API streams are cut short at the end, so their odometer never reaches the full distance.
        recorded_length = pl.lit(activity["Distance"] * 1e3)
    return series.select(
        pl.lit(activity["Activity ID"], dtype=pl.Int64).alias("Activity ID"),
        "timestamp",
        "lat",
        "lng",
        # cum_max because many TCX files reset the odometer to 0 in their last sample
        pl.col("distance").cum_max().forward_fill().backward_fill(),
        recorded_length.alias("recorded_length"),
    ).filter(
        pl.col("lat").is_not_null(),
        pl.col("lng").is_not_null(),
        # (0, 0) is what some devices write when they have no fix
        ~((pl.col("lat") == 0) & (pl.col("lng") == 0)),
    )


def write_atomically(df: pl.DataFrame, path: Path) -> None:
    temp_path = path.with_suffix(".parquet.tmp")
    df.write_parquet(temp_path)
    os.replace(temp_path, path)


def main() -> None:
    arg_parser = argparse.ArgumentParser(description="Build data/ (see module docstring)")
    arg_parser.add_argument(
        "--source",
        type=Path,
        default=REPO_ROOT.parent / "strava-history-analysis",
        help="path to the strava-history-analysis checkout",
    )
    source = arg_parser.parse_args().source

    spine = pl.read_parquet(source / "database" / "spine.parquet")
    tracks, failures = [], []
    for activity in spine.iter_rows(named=True):
        try:
            tracks.append(extract_track(spine, activity, str(source)))
        except Exception as e:  # noqa: BLE001 (one bad file shouldn't stop the build)
            failures.append((activity["Activity ID"], repr(e)))

    all_tracks = pl.concat(tracks)
    counts = all_tracks.group_by("Activity ID").agg(
        pl.len().cast(pl.Int64).alias("Track Points"),
        pl.col("distance").first().clip(0).fill_null(0).alias("Missing Start"),
        (pl.col("recorded_length") - pl.col("distance"))
        .last()
        .clip(0)
        .fill_null(0)
        .alias("Missing End"),
    )
    spine = spine.join(counts, on="Activity ID", how="left", maintain_order="left").with_columns(
        pl.col("Track Points").fill_null(0)
    )

    data_dir = REPO_ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    write_atomically(all_tracks.drop("recorded_length"), data_dir / "tracks.parquet")
    write_atomically(spine, data_dir / "spine.parquet")

    print(
        f"{spine.height} activities, {counts.height} with a GPS track, {all_tracks.height} points"
    )
    for activity_id, error in failures:
        print(f"FAILED to parse {activity_id}: {error}")


if __name__ == "__main__":
    main()
