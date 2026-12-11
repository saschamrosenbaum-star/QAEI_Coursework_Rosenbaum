"""
cruise_mission.py
-----------------
Great-circle distance and cruise flight time between two airports.
"""

from __future__ import annotations
import numpy as np

R_EARTH_KM = 6371.0
GAMMA_AIR = 1.4
R_AIR = 287.05  # J/(kg K)


def cruise_mission(origin: tuple[float, float], destination: tuple[float, float],
                   mach: float, cruise_temp_k: float = 216.65):
    """
    Parameters
    ----------
    origin, destination : (lat, lon) in degrees
    mach : cruise Mach number
    cruise_temp_k : ambient temperature at cruise (K), used for speed of sound

    Returns
    -------
    distance_km : float   great-circle distance
    flight_time_s : float cruise flight time
    """
    lat1, lon1 = np.radians(origin)
    lat2, lon2 = np.radians(destination)

    # Haversine great-circle distance
    a = np.sin((lat2 - lat1) / 2) ** 2 \
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    distance_km = 2 * R_EARTH_KM * np.arcsin(np.sqrt(a))

    # Cruise speed = Mach * speed of sound at cruise temperature
    speed_of_sound = np.sqrt(GAMMA_AIR * R_AIR * cruise_temp_k)   # m/s
    flight_time_s = distance_km * 1000.0 / (mach * speed_of_sound)

    return distance_km, flight_time_s
