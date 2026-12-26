"""
Counts the coordinate as inside loops that only just miss it.

If a loop does not wind around the coordinate but would after moving the nearby track by at most
some distance, it counts as if it had been moved, by the smallest move that works. Moving the
nearby track one way is the same as moving the coordinate the other way, so this looks for the
nearest spot the loop does wind around.

Out-and-back rides enclose slivers between their two directions because of GPS error and riding on
opposite sides of the road. To ignore those, the spot must be CLEARANCE_M away from the track.
"""

import numpy as np

from activity_winding_numbers.perturbation import distance_to_origin

CLEARANCE_M = 10.0
_GRID_M = 4.0


def candidate_moves(within_m: float) -> np.ndarray:
    """Grid of moves (x, y) of length at most within_m, shortest first."""
    axis = np.arange(-(within_m // _GRID_M), within_m // _GRID_M + 1) * _GRID_M
    moves = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    length = np.linalg.norm(moves, axis=1)
    order = np.argsort(length, kind="stable")
    return moves[order][(length[order] > 0) & (length[order] <= within_m)]


def turns_after_smallest_move(a: np.ndarray, b: np.ndarray, moves: np.ndarray) -> int:
    """
    For a loop with edges a -> b that has winding number 0 around the origin: its winding number
    around the nearest of `moves` where that is nonzero, or 0 if there is none.
    """
    # Only edges near the origin can be crossed on the way to a move, or be too close to it.
    near = distance_to_origin(a, b) <= np.linalg.norm(moves[-1]) + CLEARANCE_M
    a, b = a[near], b[near]
    if len(a) == 0:
        return 0
    turns = _crossings(a, b, moves)
    for i in np.flatnonzero(turns):
        if distance_to_origin(a - moves[i], b - moves[i]).min() >= CLEARANCE_M:
            return int(turns[i])
    return 0


def _crossings(a: np.ndarray, b: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """
    Change in winding number from the origin to each move: +1 for every edge crossed from its
    right side to its left, -1 for the reverse.
    """

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    m = moves[:, None]
    straddles = (cross(m, a) > 0) != (cross(m, b) > 0)
    origin_left = cross(b - a, -a) > 0
    move_left = cross(b - a, m - a) > 0
    return (straddles * (move_left.astype(int) - origin_left.astype(int))).sum(axis=1)


def pair_round_trips(start_place, end_place, day) -> list[tuple[int, int]]:
    """
    Pairs one-way rides between the same two places in opposite directions, closest in time first.
    Entries are positions in the inputs; places are None where unknown.
    """
    by_trip: dict[tuple, list[int]] = {}
    for i, trip in enumerate(zip(start_place, end_place, strict=True)):
        if None not in trip and trip[0] != trip[1]:
            by_trip.setdefault(trip, []).append(i)
    pairs = []
    for (start, end), out in by_trip.items():
        back = by_trip.get((end, start), [])
        if start > end or not back:
            continue
        gap = np.abs(day[out][:, None] - day[back])
        used_out, used_back = set(), set()
        for flat in np.argsort(gap, axis=None, kind="stable"):
            i, j = divmod(int(flat), len(back))
            if i not in used_out and j not in used_back:
                used_out.add(i)
                used_back.add(j)
                pairs.append((out[i], back[j]))
    return pairs
