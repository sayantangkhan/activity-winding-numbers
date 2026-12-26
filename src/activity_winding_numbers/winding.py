"""
The cumulative winding number of a set of activities around a coordinate.

Each activity contributes the angle it sweeps around the coordinate, in turns, positive for
counterclockwise. The turns are summed without rounding, so activities that aren't loops count too:
a ride to work and a ride home on another day add up to a closed loop. The total is a whole number
when every place has as many departures as arrivals and every end has a place.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from activity_winding_numbers.geometry import EARTH_RADIUS_M, distance_m, missing_path_budget
from activity_winding_numbers.inclusion import (
    candidate_moves,
    pair_round_trips,
    turns_after_smallest_move,
)
from activity_winding_numbers.perturbation import (
    gps_noise_changes,
    missing_route_changes,
    turns_swept,
)
from activity_winding_numbers.places import NO_PLACE, Ends, assign_places, find_places

# An activity with neither end at a known place is closed up directly if its ends are this close,
# or if the distance missing from its ends could cover the gap between them.
LOOP_TOLERANCE_M = 200.0
# Steps longer than this between consecutive points count as missing track.
GAP_M = 50.0
# Loops that would wind around the coordinate if moved this far count as if they did.
INCLUDE_WITHIN_M = 50.0


@dataclass
class WindingResult:
    total: float
    """Signed, unrounded sum of turns and pulled_in; positive is counterclockwise."""
    unmoved_total: float
    """The total without pulling the coordinate into loops that only just miss it."""
    activities: pl.DataFrame
    """Per activity: turns, pulled_in, uncertain, start_place, end_place, closed_directly."""
    unbalanced: pl.DataFrame
    """Places whose departures and arrivals differ. These make the total fractional."""
    unmatched_ends: int
    """Activity ends at no known place. These make the total fractional too."""
    uncertain: int
    """Activities with a missing stretch that could have passed either side of the coordinate."""


@dataclass
class Activities:
    spine: pl.DataFrame
    places: pl.DataFrame
    ends: pl.DataFrame
    """Per activity with a track: start_place, end_place (null if unknown), closed_directly."""
    # The completed paths, concatenated. budget[i] bounds the true length of the step that arrives
    # at point i if that stretch of track is missing, and is NaN for ordinary steps.
    _index: np.ndarray
    _lat: np.ndarray
    _lng: np.ndarray
    _budget: np.ndarray

    def winding_number(
        self,
        lat: float,
        lng: float,
        where: pl.Expr | None = None,
        *,
        include_within_m: float = INCLUDE_WITHIN_M,
    ) -> WindingResult:
        """
        The cumulative winding number around (lat, lng) of the activities matching `where`, an
        expression over the columns of `spine`. Activities without a GPS track are ignored.

        Loops that don't wind around the coordinate, but would if the track near it moved by at
        most include_within_m, count as if they did; see inclusion.py. One-way rides are paired
        into round trips for this, and a pair's change is listed under its return ride. Pass 0 to
        turn it off.
        """
        selected = self._selected(where)
        start, end, index, budget, _ = self._edges(lat, lng, selected)
        n = len(selected)
        turns = np.bincount(index, weights=turns_swept(start, end), minlength=n)
        in_ellipse = _could_pass_either_side(start, end, budget)
        uncertain = np.bincount(index, weights=in_ellipse, minlength=n) > 0

        pulled_in = self._pulled_in(start, end, index, turns, selected, include_within_m)

        activities = self.ends.with_columns(
            pl.Series("turns", turns),
            pl.Series("pulled_in", pulled_in),
            pl.Series("uncertain", uncertain),
        ).filter(pl.Series(selected))
        return WindingResult(
            total=float(activities["turns"].sum() + activities["pulled_in"].sum()),
            unmoved_total=float(activities["turns"].sum()),
            activities=activities,
            unbalanced=self._unbalanced(activities),
            unmatched_ends=self._unmatched_ends(activities),
            uncertain=int(activities["uncertain"].sum()),
        )

    def _pulled_in(self, start, end, index, turns, selected, within_m) -> np.ndarray:
        """Per activity, the turns gained by moving loops that only just miss the coordinate."""
        pulled_in = np.zeros(len(selected), dtype=np.int64)
        moves = candidate_moves(within_m)
        if len(moves) == 0:
            return pulled_in
        chosen = np.flatnonzero(selected)
        ends = self.ends[chosen]
        start_place, end_place = ends["start_place"].to_list(), ends["end_place"].to_list()
        is_loop = ends["closed_directly"].to_numpy() | np.array(
            [p is not None and p == q for p, q in zip(start_place, end_place, strict=True)],
            dtype=bool,
        )
        day = (
            ends.join(self.spine, on="Activity ID", how="left", maintain_order="left")[
                "Activity Date"
            ]
            .dt.epoch("s")
            .to_numpy()
            / 86400
        )
        loops = [(i,) for i in np.flatnonzero(is_loop)]
        # The ride listed last gets the pair's change
        for pair in pair_round_trips(start_place, end_place, day):
            loops.append(tuple(sorted(pair, key=lambda i: day[i])))
        for loop in loops:
            rides = chosen[list(loop)]
            if round(turns[rides].sum()) != 0:
                continue
            edges = np.concatenate(
                [np.arange(*np.searchsorted(index, [ride, ride + 1])) for ride in rides]
            )
            pulled_in[rides[-1]] = turns_after_smallest_move(start[edges], end[edges], moves)
        return pulled_in

    def perturbed_totals(
        self,
        lat: float,
        lng: float,
        where: pl.Expr | None = None,
        *,
        gps_noise_m: float = 5.0,
        trials: int = 500,
        seed: int = 0,
    ) -> np.ndarray:
        """
        The `unmoved_total` of `winding_number` in each of `trials` random perturbations of the uncertain
        parts of the tracks near (lat, lng); see perturbation.py. gps_noise_m is the standard
        deviation of the GPS error in each direction.
        """
        start, end, index, budget, contiguous = self._edges(lat, lng, self._selected(where))
        rng = np.random.default_rng(seed)
        missing = _could_pass_either_side(start, end, budget)
        path_end = np.append(index[1:] != index[:-1], True)
        fixed = missing | ~contiguous | path_end
        straight = np.linalg.norm(end - start, axis=1)
        length = np.maximum((budget - 30.0) / 1.1, 1.02 * straight)  # undoes the safety margins
        return (
            turns_swept(start, end).sum()
            + gps_noise_changes(start, end, contiguous, fixed, gps_noise_m, trials, rng)
            + missing_route_changes(start[missing], end[missing], length[missing], trials, rng)
        )

    def _selected(self, where: pl.Expr | None) -> np.ndarray:
        """Mask over `ends` of the activities matching `where`."""
        chosen = self.spine if where is None else self.spine.filter(where)
        return self.ends["Activity ID"].is_in(chosen["Activity ID"].to_list()).to_numpy()

    def _edges(self, lat: float, lng: float, selected: np.ndarray):
        """
        The edges of the selected paths as start and end points in metres east and north of
        (lat, lng), with their activity index, budget, and whether each continues the previous one.
        """
        keep = selected[self._index]
        index, budget = self._index[keep], self._budget[keep]
        # Only scaling, so straight lines stay straight.
        metres_per_degree = np.radians(1) * EARTH_RADIUS_M
        points = np.column_stack(
            [
                (self._lng[keep] - lng) * metres_per_degree * np.cos(np.radians(lat)),
                (self._lat[keep] - lat) * metres_per_degree,
            ]
        )
        same = index[1:] == index[:-1]
        edge_index = index[1:][same]
        contiguous = np.diff(edge_index, prepend=-1) == 0
        return points[:-1][same], points[1:][same], edge_index, budget[1:][same], contiguous

    def _unbalanced(self, activities: pl.DataFrame) -> pl.DataFrame:
        def count(column: str, name: str) -> pl.DataFrame:
            return (
                activities.select(pl.col(column).alias("place"))
                .drop_nulls()
                .group_by("place")
                .agg(pl.len().cast(pl.Int64).alias(name))
            )

        return (
            self.places.select("place", "lat", "lng")
            .join(count("start_place", "departures"), on="place", how="left")
            .join(count("end_place", "arrivals"), on="place", how="left")
            .with_columns(pl.col("departures", "arrivals").fill_null(0))
            .filter(pl.col("departures") != pl.col("arrivals"))
            .sort("place")
        )

    @staticmethod
    def _unmatched_ends(activities: pl.DataFrame) -> int:
        open_paths = activities.filter(~pl.col("closed_directly"))
        return open_paths["start_place"].null_count() + open_paths["end_place"].null_count()


def load(data_dir: str | Path = "data") -> Activities:
    """Reads data/ (see scripts/build_data.py) and completes the tracks."""
    data_dir = Path(data_dir)
    return complete_tracks(
        pl.read_parquet(data_dir / "spine.parquet"),
        pl.read_parquet(data_dir / "tracks.parquet"),
    )


def complete_tracks(spine: pl.DataFrame, tracks: pl.DataFrame) -> Activities:
    """Extends every track to the places it starts and ends at, or closes it up directly."""
    lat, lng = tracks["lat"].to_numpy(), tracks["lng"].to_numpy()
    odometer = tracks["distance"].cast(pl.Float64).fill_null(float("nan")).to_numpy()
    index = tracks["Activity ID"].rle_id().to_numpy().astype(np.int64)
    first = np.flatnonzero(np.diff(index, prepend=-1))
    last = np.append(first[1:], len(index)) - 1

    activities = pl.DataFrame({"Activity ID": tracks["Activity ID"].gather(first)})
    if activities["Activity ID"].n_unique() != activities.height:
        raise ValueError("The points of each activity must be contiguous in tracks")
    meta = activities.join(spine, on="Activity ID", how="left", maintain_order="left")
    day = meta["Activity Date"].dt.epoch("s").to_numpy() / 86400
    missing_start = meta["Missing Start"].to_numpy()
    missing_end = meta["Missing End"].to_numpy()
    n = len(first)

    ends = Ends(
        lat=np.concatenate([lat[first], lat[last]]),
        lng=np.concatenate([lng[first], lng[last]]),
        missing_m=np.concatenate([missing_start, missing_end]),
        day=np.concatenate([day, day]),
    )
    places = find_places(ends)
    assigned = assign_places(ends, places)
    start_place, end_place = assigned[:n], assigned[n:]

    gap = distance_m(lat[first], lng[first], lat[last], lng[last])
    loop_budget = missing_path_budget(missing_start + missing_end)
    closed_directly = (
        (start_place == NO_PLACE)
        & (end_place == NO_PLACE)
        & (gap <= np.maximum(loop_budget, LOOP_TOLERANCE_M))
    )

    # Budgets of the recorded steps: only long steps count as missing track.
    step = np.zeros(len(lat))
    step[1:] = distance_m(lat[:-1], lng[:-1], lat[1:], lng[1:])
    ridden = np.nan_to_num(np.diff(odometer, prepend=np.nan))
    budget = np.where(np.maximum(step, ridden) > GAP_M, _budget(step, ridden), np.nan)
    budget[first] = np.nan

    # Add a point before the start and after the end of each path that needs one. Sorting by
    # (activity, position) then puts them in place.
    place_lat, place_lng = places["lat"].to_numpy(), places["lng"].to_numpy()
    has_start = np.flatnonzero(start_place != NO_PLACE)
    has_end = np.flatnonzero(end_place != NO_PLACE)
    closing = np.flatnonzero(closed_directly)
    s_lat, s_lng = (p[start_place[has_start]] for p in (place_lat, place_lng))
    e_lat, e_lng = (p[end_place[has_end]] for p in (place_lat, place_lng))
    s_first, e_last = first[has_start], last[has_end]
    # A budget belongs to the step's arrival point, which for the start is the first recorded one.
    budget[s_first] = _budget(
        distance_m(s_lat, s_lng, lat[s_first], lng[s_first]), missing_start[has_start]
    )
    end_budget = _budget(distance_m(e_lat, e_lng, lat[e_last], lng[e_last]), missing_end[has_end])
    closing_budget = _budget(gap, missing_start + missing_end)[closing]

    all_index = np.concatenate([has_start, index, has_end, closing])
    order = np.argsort(all_index, kind="stable")
    return Activities(
        spine=spine,
        places=places,
        ends=activities.with_columns(
            pl.Series("start_place", start_place).replace(NO_PLACE, None),
            pl.Series("end_place", end_place).replace(NO_PLACE, None),
            pl.Series("closed_directly", closed_directly),
        ),
        _index=all_index[order],
        _lat=np.concatenate([s_lat, lat, e_lat, lat[first[closing]]])[order],
        _lng=np.concatenate([s_lng, lng, e_lng, lng[first[closing]]])[order],
        _budget=np.concatenate(
            [np.full(len(has_start), np.nan), budget, end_budget, closing_budget]
        )[order],
    )


def _could_pass_either_side(start, end, budget) -> np.ndarray:
    """
    Whether each edge is a missing stretch that could have passed either side of the origin. A path
    of length at most `budget` stays in the ellipse with its endpoints as foci; if the origin is
    outside, every such path sweeps the same angle. Ordinary edges have a NaN budget.
    """
    return np.linalg.norm(start, axis=1) + np.linalg.norm(end, axis=1) <= budget


def _budget(straight_m, missing_m):
    """Bound on a missing stretch's length, never shorter than the straight line plus 10%."""
    return np.maximum(missing_path_budget(missing_m), 1.1 * straight_m)
