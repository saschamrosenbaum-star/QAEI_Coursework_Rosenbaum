"""
grid_mission.py
---------------
Place the mission on the globe: evenly spaced great-circle waypoints between two
airports, and (optionally) a crude allocation of emissions/fuel burn to a 1 x 1 deg grid.
"""

from __future__ import annotations

import numpy as np

R_EARTH_KM = 6371.0


def calc_waypoints(start: tuple[float, float], end: tuple[float, float], N: int):
    """
    N evenly spaced waypoints along the great-circle arc from `start` of the flight to `end` of the flight.

    Parameters
    ----------
    start, end : (lat, lon) in degrees
    N : number of waypoints, INCLUDING both end points (N >= 2)

    Returns
    -------
    waypoints : (N, 2) array of [lat, lon] pairs in degrees (lons wrapped to [-180, 180)).
        Split with `lats, lons = waypoints.T` (e.g. for grid_emissions).
    ------
    (Method slightly different from slides)
    1. Central angle sigma between the points (haversine, as in cruise_mission).
    2. Initial azimuth at start (phi = lat, lam = lon, dlam = lam2 - lam1):
           alpha1 = atan2( sin(dlam) cos(phi2),
                           cos(phi1) sin(phi2) - sin(phi1) cos(phi2) cos(dlam) )
    3. Angular distance of waypoint i:  sigma_i = sigma * i / (N - 1)
    4. Point after sigma_i on bearing alpha1:
           sin(phi_i) = sin(phi1) cos(sigma_i) + cos(phi1) sin(sigma_i) cos(alpha1)
           lam_i = lam1 + atan2( sin(alpha1) sin(sigma_i) cos(phi1),
                                 cos(sigma_i) - sin(phi1) sin(phi_i) )
    Radians in, degrees out; wrap longitude with (lon + 180) % 360 - 180.
    """
    phi1, lam1 = np.radians(start)
    phi2, lam2 = np.radians(end)
    dlam = lam2 - lam1

    # 1) central angle (haversine: more accurate than arccos for short routes)
    sigma = 2 * np.arcsin(np.sqrt(np.sin((phi2 - phi1) / 2) ** 2
                                  + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2))
    # 2) initial azimuth at `start` (fixed for the whole arc)
    alpha1 = np.arctan2(np.sin(dlam) * np.cos(phi2),
                        np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlam))

    lat_lon_arr = []
    for i in range(N):
        sigma_i = sigma * i / (N - 1)        # angle travelled so far (N-1 steps -> includes both ends)
        # 3) point reached after sigma_i on bearing alpha1 (computed directly from `start`)
        phi_i = np.arcsin(np.sin(phi1) * np.cos(sigma_i)
                          + np.cos(phi1) * np.sin(sigma_i) * np.cos(alpha1))
        lam_i = lam1 + np.arctan2(np.sin(alpha1) * np.sin(sigma_i) * np.cos(phi1),
                                  np.cos(sigma_i) - np.sin(phi1) * np.sin(phi_i))
        lat_lon_arr.append((np.degrees(phi_i), (np.degrees(lam_i) + 180) % 360 - 180))

    return np.array(lat_lon_arr)             # shape (N, 2): columns are [lat, lon]


def grid_emissions(lats, lons, total_kg: float, lat_edges=None, lon_edges=None):
    """
    Spread `total_kg` (fuel, NOx, ...) evenly along the waypoints and bin onto a
    1 x 1 deg grid (default edges -90..90, -180..180).

    Returns
    -------
    kg_per_cell : (n_lat, n_lon) mass in each cell (kg)
    kg_per_km2  : same / cell area (kg km-2), for maps such as Fuelburn.png
    """
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    if lat_edges is None:
        lat_edges = np.arange(-90.0, 90.0 + 1.0, 1.0)      # 181 edges -> 180 cells
    if lon_edges is None:
        lon_edges = np.arange(-180.0, 180.0 + 1.0, 1.0)    # 361 edges -> 360 cells
    lat_edges = np.asarray(lat_edges, dtype=float)
    lon_edges = np.asarray(lon_edges, dtype=float)

    # equal share of the total per waypoint, summed per cell
    weights = np.full(lats.shape, total_kg / lats.size)
    kg_per_cell, _, _ = np.histogram2d(lats, lons, bins=[lat_edges, lon_edges], weights=weights)

    # spherical cell area: R^2 * dlon * (sin(lat_top) - sin(lat_bottom))
    dlon = np.radians(np.diff(lon_edges))
    band = np.sin(np.radians(lat_edges[1:])) - np.sin(np.radians(lat_edges[:-1]))
    area_km2 = R_EARTH_KM ** 2 * band[:, None] * dlon[None, :]

    kg_per_km2 = kg_per_cell / area_km2
    return kg_per_cell, kg_per_km2

