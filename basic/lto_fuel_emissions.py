"""
lto_fuel_emissions.py
---------------------
Landing/Take-Off (LTO) cycle fuel burn and emissions (below 3,000 ft).

Inputs come from the ICAO Engine Emissions Databank (EEDB): fuel flow and
emission indices at the four certification thrust settings
(7 %, 30 %, 85 %, 100 % of rated thrust).
"""

from __future__ import annotations

import numpy as np

# ICAO standard thrust settings and times-in-mode (could be overridden from main)
ICAO_THRUST_SETTINGS = np.array([0.07, 0.30, 0.85, 1.00])      # idle/taxi, approach, climb-out, take-off
ICAO_TIME_IN_MODE_S = np.array([26.0, 4.0, 2.2, 0.7]) * 60.0  # s  (taxi, approach, climb-out, take-off)


def calc_LTO(ei_vec, fuel_flow_vec, time_in_mode_s=ICAO_TIME_IN_MODE_S, n_engines: int = 2):
    """
    Full LTO-cycle fuel burn and emissions of one species.

    Parameters
    ----------
    ei_vec : array-like (4,)
        Emission index of the species in each LTO mode (g species / kg fuel).
    fuel_flow_vec : array-like (4,)
        Fuel flow PER ENGINE in each LTO mode (kg/s).
    time_in_mode_s : array-like (4,)
        Time spent in each mode (s).
    n_engines : int
        Number of engines.

    Returns
    -------
    fuel_kg : float
        Total LTO-cycle fuel burn (kg).
    emissions_kg : float
        Total LTO-cycle emissions of the species (kg).
    """
    
    ei = np.asarray(ei_vec, dtype=float)               # g/kg
    ff = np.asarray(fuel_flow_vec, dtype=float)        # kg/s per engine
    dt = np.asarray(time_in_mode_s, dtype=float)       # s

    fuel_kg = np.sum(ff * dt) * n_engines              # sum_i mdot(i) * dt(i)
    emissions_kg = np.sum(ff * ei * dt) * n_engines / 1000.0   # E = sum_i mdot(i) EI(i) dt(i), g -> kg

    return fuel_kg, emissions_kg


