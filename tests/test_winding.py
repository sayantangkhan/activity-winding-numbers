import itertools
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from activity_winding_numbers.winding import complete_tracks

M = 1 / 111_194.93  # degrees per metre, near (0, 0)
HOME, WORK = (0.0, 0.0), (3000.0, 0.0)


def path(*corners):
    """Points every ~10 m along straight lines between (x, y) corners in metres."""
    pieces = [np.array(corners[:1], dtype=float)]
    for a, b in itertools.pairwise(corners):
        k = int(np.hypot(b[0] - a[0], b[1] - a[1]) // 10)
        t = np.linspace(0, 1, k + 1)[1:, None]
        pieces.append(np.array(a) + t * (np.array(b) - np.array(a)))
    return np.concatenate(pieces)


def build(*rides):
    """rides are (points, trim in metres). Trimming also records what is missing."""
    spine, tracks = [], []
    for i, (xy, trim) in enumerate(rides):
        steps = np.hypot(*np.diff(xy, axis=0).T)
        d = np.concatenate([[0], np.cumsum(steps)])
        keep = (d >= trim) & (d <= d[-1] - trim)
        spine.append(
            {
                "Activity ID": i,
                "Activity Date": datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=i),
                "Missing Start": float(d[keep][0]),
                "Missing End": float(d[-1] - d[keep][-1]),
            }
        )
        tracks.append(
            pl.DataFrame(
                {"lat": xy[keep, 1] * M, "lng": xy[keep, 0] * M, "distance": d[keep]}
            ).with_columns(pl.lit(i, dtype=pl.Int64).alias("Activity ID"))
        )
    return complete_tracks(pl.DataFrame(spine), pl.concat(tracks))


LOOP = path(HOME, (2000, 0), (2000, 2000), (0, 2000), HOME)
OUT_LOW = path(HOME, (0, -1000), (3000, -1000), WORK)
BACK_HIGH = path(WORK, (3000, 1000), (0, 1000), HOME)
# Untrimmed rides that establish HOME and WORK as places
COMMUTES = [(OUT_LOW, 0), (OUT_LOW[::-1], 0)] * 5


@pytest.mark.parametrize("trim", [0, 300])
def test_loop_away_from_any_place_is_closed_directly(trim):
    result = build((LOOP, trim)).winding_number(1000 * M, 1000 * M)
    assert result.total == pytest.approx(1)
    assert result.activities["closed_directly"].to_list() == [True]
    assert (result.unmatched_ends, result.uncertain) == (0, 0)


def test_direction_is_signed():
    data = build((LOOP, 300), (LOOP[::-1], 300))
    result = data.winding_number(1000 * M, 1000 * M)
    assert result.activities["turns"].to_list() == pytest.approx([1, -1])
    assert result.total == pytest.approx(0)


def test_two_trimmed_one_way_rides_add_up_to_a_loop():
    data = build(*COMMUTES, (OUT_LOW, 300), (BACK_HIGH, 300))
    result = data.winding_number(0.0, 1500 * M, pl.col("Activity ID") >= 10)
    assert result.total == pytest.approx(1)
    assert result.unbalanced.height == 0
    assert (result.unmatched_ends, result.uncertain) == (0, 0)
    assert all(abs(t) < 0.9 for t in result.activities["turns"])


def test_one_way_ride_is_left_fractional_and_reported():
    data = build(*COMMUTES, (OUT_LOW, 300))
    result = data.winding_number(0.0, 1500 * M, pl.col("Activity ID") == 10)
    assert result.total == pytest.approx(0.5)
    assert result.unbalanced.select("departures", "arrivals").rows() == [(1, 0), (0, 1)]


def test_uncertain_only_when_the_missing_stretch_could_matter():
    data = build((LOOP, 300))
    assert data.winding_number(100 * M, 100 * M).uncertain == 1
    assert data.winding_number(1000 * M, 1000 * M).uncertain == 0


def test_gap_in_the_middle_is_uncertain_nearby():
    data = build((LOOP, 0))
    ordinary = data.winding_number(1000 * M, 1990 * M)
    assert ordinary.uncertain == 0
    points = np.concatenate([LOOP[:250], LOOP[350:]])  # skip 1 km around (2000, 1000)
    gappy = build((points, 0))
    assert gappy.winding_number(1000 * M, 1990 * M).uncertain == 1


def test_empty_selection():
    result = build((LOOP, 0)).winding_number(0.0, 0.0, pl.col("Activity ID") == 99)
    assert (result.total, result.activities.height) == (0, 0)


def test_perturbation_leaves_distant_coordinates_alone():
    data = build((LOOP, 300))
    totals = data.perturbed_totals(1000 * M, 1000 * M, trials=50)
    assert totals == pytest.approx(np.ones(50))


def test_gps_noise_matters_next_to_the_track():
    data = build((LOOP, 0))
    just_inside = data.perturbed_totals(1000 * M, 1998 * M, gps_noise_m=5, trials=400)
    assert set(np.round(just_inside, 6)) == {0, 1}
    # Crosses when the eastward shift is below -2 m: P(N(0, 5) < -2) = 0.34
    assert np.mean(just_inside < 0.5) == pytest.approx(0.34, abs=0.08)


def test_missing_routes_are_shared_between_repeated_rides():
    totals = build(*[(LOOP, 300)] * 4).perturbed_totals(60 * M, 60 * M, trials=200)
    assert len(set(np.round(totals, 6))) > 1
    # All four rides change together, so the total moves in steps of four.
    assert np.allclose(np.round(totals) % 4, 0)


def test_loop_that_just_misses_is_pulled_in_with_its_own_sign():
    data = build((LOOP, 0), (LOOP[::-1], 0))
    for ride, sign in [(0, 1), (1, -1)]:
        just_outside = data.winding_number(1000 * M, -30 * M, pl.col("Activity ID") == ride)
        assert just_outside.unmoved_total == pytest.approx(0)
        assert just_outside.total == pytest.approx(sign)
    assert data.winding_number(1000 * M, -60 * M, pl.col("Activity ID") == 0).total == (
        pytest.approx(0)
    )


def test_coordinate_already_inside_is_not_counted_twice():
    assert build((LOOP, 0)).winding_number(1000 * M, 1980 * M).total == pytest.approx(1)


def test_out_and_back_on_one_street_is_not_a_loop():
    # 8 m between the two directions
    ride = path(HOME, (3000, 0), (3000, 8), (0, 8))
    assert build((ride, 0)).winding_number(-20 * M, 1500 * M).total == pytest.approx(0)


def test_round_trip_of_two_rides_is_pulled_in():
    data = build(*COMMUTES, (OUT_LOW, 300), (BACK_HIGH, 300))
    result = data.winding_number(1030 * M, 1500 * M, pl.col("Activity ID") >= 10)
    assert result.unmoved_total == pytest.approx(0)
    assert result.total == pytest.approx(1)
    assert result.activities["pulled_in"].to_list() == [0, 1]
