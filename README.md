# activity-winding-numbers
Compute winding numbers for a collection of GPS activities

## Usage

```python
import numpy as np
import polars as pl
from activity_winding_numbers import load

activities = load("data")
result = activities.winding_number(
    lat=39.9526,
    lng=-75.1652,
    where=(pl.col("Activity Type") == "Ride") & (pl.col("Activity Date").dt.year() == 2025),
)
result.total  # signed, unrounded sum of turns; counterclockwise is positive
result.unmoved_total  # the same without pulling in loops that just miss (see below)
result.activities  # turns per activity, and whether each is uncertain
result.unbalanced  # places with more departures than arrivals, or the reverse

# How stable is the total? Perturbs the uncertain parts of the tracks near the coordinate.
totals = activities.perturbed_totals(lat=39.9526, lng=-75.1652, where=pl.col("Commute"))
np.percentile(totals, [5, 50, 95])
```

`where` is any Polars expression over the columns of `activities.spine`.

## How it works

Turns are summed without rounding, so rides that aren't loops count: a ride to work and a ride home on another day add up to a loop. The total is a whole number when every place has as many departures as arrivals and `unmatched_ends` is 0.

- Places are clusters of untrimmed starts and finishes (150 m radius, at least 5 ends). They are in `activities.places`.
- Each end is joined by a straight line to a place within 150 m, or within reach of the distance missing from that end.
- If neither end has a place and the track nearly closes, it is closed with a straight line. Other ends are left where they are.
- Loops that miss the coordinate by up to 50 m count as if they went around it (`include_within_m`; 0 turns this off). The track must clear the coordinate by 10 m after the move, so that riding out and back on one street doesn't count as a loop. One-way rides are paired into round trips for this, closest in time first. The `pulled_in` column shows what was added. This is a choice to count near misses, not a better estimate of the strict winding number.
- `uncertain` counts activities with a missing stretch that could have passed on either side of the coordinate. Outside those stretches the straight line gives the same answer as the real route. Close to home most trimmed activities are uncertain, and the total can be off by tens of turns.
- `perturbed_totals` recomputes `unmoved_total` many times. Recorded passes close to the coordinate are shifted by GPS noise (5 m by default), and missing stretches that could matter are replaced by random routes of the missing length. Rides with the same missing stretch share a route, since repeated errors add up. The spread is a guide to stability, not an exact confidence interval.

## Data

`data/` is gitignored. Build it from a sibling checkout of `strava-history-analysis` with

```sh
uv run --project ../strava-history-analysis python scripts/build_data.py
```

- `data/spine.parquet`: one row per activity (type, name, date, gear, distance, ...), plus `Track Points` (0 for activities without GPS) and `Missing Start` / `Missing End`, the metres ridden before the first and after the last GPS point.
- `data/tracks.parquet`: every recorded GPS point, one row per point: `Activity ID`, `timestamp` (UTC), `lat`, `lng` (degrees), `distance` (odometer, m), in recorded order within each activity.

Things to know:

- Activities pulled from the Strava API (`Filename` ending in `.json`) are usually missing the first and last few hundred metres, apparently because Strava applies map privacy settings to the streams. Tracks from the bulk export are not trimmed this way.
- Virtual rides have GPS tracks too, at the location the virtual course is mapped to. They are typed `Virtual Ride` (bulk export) or `VirtualRide` (API).
- Pauses and GPS dropouts are not filled, so consecutive points can be far apart.
