"""
Finds the places activities start and end at, and decides which place each activity end belongs to.

Tracks from the Strava API have both ends trimmed, so the end of one ride and the start of the next
don't meet even when both are at home. Extending every end to a shared place fixes that.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from activity_winding_numbers.geometry import distance_m, missing_path_budget

PLACE_RADIUS_M = 150.0
MIN_ENDS_PER_PLACE = 5
# Only ends missing less than this are used to locate places.
UNTRIMMED_MISSING_M = 50.0
# Ends that could belong to several places go to the one used most within this many days.
TIE_BREAK_DAYS = 90
NO_PLACE = -1


@dataclass
class Ends:
    """One entry per activity end (a start or a finish)."""

    lat: np.ndarray
    lng: np.ndarray
    missing_m: np.ndarray
    day: np.ndarray  # days since the epoch, as float


def find_places(ends: Ends) -> pl.DataFrame:
    """Greedy clustering of the untrimmed ends: repeatedly take the densest 150 m disc."""
    untrimmed = ends.missing_m < UNTRIMMED_MISSING_M
    lat, lng = ends.lat[untrimmed], ends.lng[untrimmed]
    near = distance_m(lat[:, None], lng[:, None], lat, lng) < PLACE_RADIUS_M
    remaining = np.ones(len(lat), dtype=bool)
    rows = []
    while remaining.any():
        counts = np.where(remaining, (near & remaining).sum(axis=1), 0)
        densest = counts.argmax()
        if counts[densest] < MIN_ENDS_PER_PLACE:
            break
        members = near[densest] & remaining
        rows.append((len(rows), np.median(lat[members]), np.median(lng[members]), counts[densest]))
        remaining &= ~members
    return pl.DataFrame(
        rows,
        schema={"place": pl.Int64, "lat": pl.Float64, "lng": pl.Float64, "ends": pl.Int64},
        orient="row",
    )


def assign_places(ends: Ends, places: pl.DataFrame) -> np.ndarray:
    """
    The place each end belongs to, or NO_PLACE.

    A place is a candidate if the missing distance could have reached it (or it is within
    PLACE_RADIUS_M). Among several candidates, the one with the most unambiguous ends within
    TIE_BREAK_DAYS wins, then the nearest.
    """
    assigned = np.full(len(ends.lat), NO_PLACE)
    if places.height == 0:
        return assigned
    distances = distance_m(
        ends.lat[:, None],
        ends.lng[:, None],
        places["lat"].to_numpy(),
        places["lng"].to_numpy(),
    )
    reach = np.maximum(missing_path_budget(ends.missing_m), PLACE_RADIUS_M)
    candidate = distances <= reach[:, None]
    n_candidates = candidate.sum(axis=1)
    unique = n_candidates == 1
    assigned[unique] = candidate[unique].argmax(axis=1)
    for i in np.flatnonzero(n_candidates > 1):
        recent = unique & (np.abs(ends.day - ends.day[i]) <= TIE_BREAK_DAYS)
        options = np.flatnonzero(candidate[i])
        assigned[i] = max(options, key=lambda p: ((assigned[recent] == p).sum(), -distances[i, p]))
    return assigned
