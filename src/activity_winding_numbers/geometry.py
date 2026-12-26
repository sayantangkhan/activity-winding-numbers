import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def distance_m(lat1, lng1, lat2, lng2):
    """Great-circle distance in metres; broadcasts over arrays of degrees."""
    lat1, lng1, lat2, lng2 = (np.radians(x) for x in (lat1, lng1, lat2, lng2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def missing_path_budget(missing_m):
    """
    Upper bound (m) on the length of a path whose odometer length was missing_m, allowing 10% for
    odometer error and 30 m for GPS error.
    """
    return 1.1 * missing_m + 30.0
