"""
cruise_fuel.py
--------------
Total cruise fuel burn required to fly a given distance.
"""
import numpy as np

#from __future__ import annotations
from cruise_mission import cruise_mission


def cruise_fuel(
    L_over_D: float,
    distance: float,
    mass_initial: float,
    m_OEW: float,
    sfc: float | None = None,
    speed: float | None = None,
    eta_0: float = 0.3,
    LHV: float = 44.1e6
) -> float:
    """
    Calculates cruise fuel burn using the Breguet range equation.

    Parameters
    ----------
    L_over_D : float
        Cruise lift-to-drag ratio (dimensionless).
    distance : float
        Cruise distance in kilometers (km).
    mass_initial : float
        Aircraft mass at start of cruise (kg).
    m_OEW : float
        Operating empty weight (kg), used to check physical feasibility.
    sfc : float, optional
        Thrust Specific Fuel Consumption in kg / (N * s).
        (Note: if you have g/(kN*s), divide by 1e6 first).
    speed : float, optional
        True cruise airspeed in m/s.
    eta_0 : float, optional
        Overall propulsion efficiency (dimensionless, default 0.3).
        Used if sfc and speed are not provided.
    LHV : float, optional
        Lower heating value of kerosene in J/kg (default 44.1e6).

    Returns
    -------
    fuel_kg : float
        Total cruise fuel burn (kg).
    """
    g = 9.81  # m/s^2
    distance_m = distance * 1000.0  # Convert km to meters

    if sfc is not None and speed is not None:
        # Jet Breguet formulation: B = (V / (g * TSFC)) * (L/D)
        breguet_factor = (speed / (g * sfc)) * L_over_D
    else:
        # Energy Breguet formulation: B = (eta_0 * H_f / g) * (L/D)

        breguet_factor = (eta_0 * LHV / g) * L_over_D

    # m_final = m_initial * exp(-distance / B)
    # m_fuel = m_initial - m_final
    m_fuel = mass_initial * (1.0 - np.exp(-distance_m / breguet_factor))

    #sanity check against Operating Empty Weight
    if (mass_initial - m_fuel) < m_OEW:
        raise ValueError("Required cruise fuel exceeds available mass above OEW.")

    return float(m_fuel)


