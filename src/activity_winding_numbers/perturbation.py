"""
How much the winding number moves when the uncertain parts of the tracks are perturbed.

The winding number only changes when an edge crosses the coordinate, so only nearby edges matter:

- Recorded edges that pass close by are shifted by GPS noise. GPS error drifts slowly, so all the
  vertices of one pass are shifted together; different passes are independent.
- Missing stretches (trimmed ends, dropouts) are replaced by random smooth routes of about the
  missing length. Stretches between the same two spots share a route within each trial, because they
  are probably the same streets every time and their errors add up instead of averaging out.
"""

import numpy as np

# Endpoints of missing stretches in the same cell of this size count as the same spot.
SAME_SPOT_M = 75.0
_HARMONICS = 3
_ROUTE_STEPS = 24
_CHUNK = 100


def turns_swept(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed turns around the origin along straight edges a -> b; the last axis is (x, y)."""
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return np.arctan2(cross, (a * b).sum(axis=-1)) / (2 * np.pi)


def distance_to_origin(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from the origin to each segment a -> b."""
    d = b - a
    length_sq = (d**2).sum(axis=-1)
    t = np.clip(-(a * d).sum(axis=-1) / np.where(length_sq > 0, length_sq, 1), 0, 1)
    return np.linalg.norm(a + t[..., None] * d, axis=-1)


def gps_noise_changes(
    a: np.ndarray,
    b: np.ndarray,
    contiguous: np.ndarray,
    fixed: np.ndarray,
    noise_m: float,
    trials: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Change in total turns per trial from shifting each close pass by Gaussian noise.

    a, b: the edges, in path order. contiguous[i]: edge i starts where edge i - 1 ends.
    fixed: edges whose endpoints must not move (missing stretches and the ends of paths).
    """
    changes = np.zeros(trials)
    close = (distance_to_origin(a, b) < 5 * noise_m) & ~fixed
    # move_a/move_b: whether each edge's endpoints are on a close edge and free to move
    move_a, move_b = close.copy(), close.copy()
    move_a[1:] |= close[:-1] & contiguous[1:]
    move_b[:-1] |= close[1:] & contiguous[1:]
    frozen_a, frozen_b = fixed.copy(), fixed.copy()
    frozen_a[1:] |= fixed[:-1] & contiguous[1:]
    frozen_b[:-1] |= fixed[1:] & contiguous[1:]
    move_a &= ~frozen_a
    move_b &= ~frozen_b
    edges = np.flatnonzero(move_a | move_b)
    if len(edges) == 0:
        return changes
    # A pass is a run of consecutive affected edges
    new_pass = np.ones(len(edges), dtype=bool)
    new_pass[1:] = (np.diff(edges) > 1) | ~contiguous[edges[1:]]
    pass_id = np.cumsum(new_pass) - 1
    before = turns_swept(a[edges], b[edges]).sum()
    for trial in range(trials):
        shift = rng.normal(0, noise_m, (pass_id[-1] + 1, 2))[pass_id]
        after = turns_swept(
            a[edges] + shift * move_a[edges, None], b[edges] + shift * move_b[edges, None]
        )
        changes[trial] = after.sum() - before
    return changes


def missing_route_changes(
    a: np.ndarray, b: np.ndarray, length_m: np.ndarray, trials: int, rng: np.random.Generator
) -> np.ndarray:
    """Change in total turns per trial from replacing each edge by a random route of length_m."""
    changes = np.zeros(trials)
    if len(a) == 0:
        return changes
    # Same pair of spots, in either direction -> same route
    cells = np.concatenate([np.round(a / SAME_SPOT_M), np.round(b / SAME_SPOT_M)], axis=1)
    flipped = (cells[:, 0] > cells[:, 2]) | (
        (cells[:, 0] == cells[:, 2]) & (cells[:, 1] > cells[:, 3])
    )
    cells[flipped] = cells[flipped][:, [2, 3, 0, 1]]
    _, group = np.unique(cells, axis=0, return_inverse=True)
    group = group.ravel()
    start = np.where(flipped[:, None], b, a)
    end = np.where(flipped[:, None], a, b)
    sign = np.where(flipped, -1.0, 1.0)

    t = np.linspace(0, 1, _ROUTE_STEPS + 1)
    k = np.arange(1, _HARMONICS + 1)
    waves = np.sin(np.pi * k[:, None] * t) / k[:, None]
    weights = rng.normal(size=(group.max() + 1, trials, 2, _HARMONICS))
    bends = np.moveaxis(weights @ waves, 2, 3)  # group, trial, step, xy

    for i in range(0, len(a), _CHUNK):
        chunk = slice(i, i + _CHUNK)
        s, e = start[chunk, None, None], end[chunk, None, None]
        line = s + t[:, None] * (e - s)
        bend = bends[group[chunk]]
        route = line + _scale_to_length(line, bend, length_m[chunk])[..., None, None] * bend
        swept = turns_swept(route[:, :, :-1], route[:, :, 1:]).sum(axis=2)
        straight = turns_swept(start[chunk], end[chunk])[:, None]
        changes += (sign[chunk, None] * (swept - straight)).sum(axis=0)
    return changes


def _scale_to_length(line, bend, length_m) -> np.ndarray:
    """How strongly to bend each line so that the route has the wanted length, by bisection."""
    line_step, bend_step = np.diff(line, axis=2), np.diff(bend, axis=2)
    low = np.zeros(bend.shape[:2])
    bend_length = np.linalg.norm(bend_step, axis=-1).sum(axis=-1)
    # Bending this much makes the route at least length_m long, by the triangle inequality
    straight = np.linalg.norm(line_step, axis=-1).sum(axis=-1)
    high = (length_m[:, None] + straight) / bend_length
    for _ in range(20):
        middle = (low + high) / 2
        length = np.linalg.norm(line_step + middle[..., None, None] * bend_step, axis=-1)
        too_long = length.sum(axis=-1) > length_m[:, None]
        high = np.where(too_long, middle, high)
        low = np.where(too_long, low, middle)
    return low
