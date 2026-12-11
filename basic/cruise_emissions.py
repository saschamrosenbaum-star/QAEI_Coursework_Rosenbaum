"""
cruise_emissions.py
-------------------
Cruise emissions of CO2, H2O, SOx, NOx and nvPM.

Bulk species (CO2, H2O, SOx) scale directly with the fuel burned.
Fuel-flow-dependent species (NOx, nvPM) use the Boeing Fuel Flow Method 2
(BFFM2) with ICAO EEDB certification data
"""

from __future__ import annotations

import numpy as np

# Emission indices for conventional jet fuel (g/kg fuel) - Tutorial 1 slides
EI_CO2 = 3160.0
EI_H2O = 1240.0

# Fuel sulphur content (mass fraction of S in fuel). 600 ppm = 6e-4 for conventional
# jet fuel; 0 for sulphur-free SAF.
FSC_CONVENTIONAL = 6.0e-4
SO2_CONVERSION = 0.98        # fraction of fuel S emitted as SO2
SO4_CONVERSION = 0.02        # fraction of fuel S emitted as SO4 (sulphate)
M_RATIO_SO2_S = 64.0 / 32.0  # molar mass SO2 / S
M_RATIO_SO4_S = 96.0 / 32.0  # molar mass SO4 / S


# ---------------------------------------------------------------------------
# 1) Bulk species from EI
# ---------------------------------------------------------------------------
def ei_sox_from_fsc(fsc: float = FSC_CONVENTIONAL) -> tuple[float, float]:
    """
    SO2 and SO4 emission indices (g/kg fuel) from the fuel sulphur content.

    EI_SO2 = 0.98 * FSC * 2 ; EI_SO4 = 0.02 * FSC * 3   (kg/kg -> x1000 for g/kg)
    For FSC = 6e-4 these are 1.176 g/kg and 0.036 g/kg.
    """
    ei_so2 = SO2_CONVERSION * fsc * M_RATIO_SO2_S * 1000.0
    ei_so4 = SO4_CONVERSION * fsc * M_RATIO_SO4_S * 1000.0
    return ei_so2, ei_so4


def cruise_emissions_bulk(fuel_kg: float, ei_co2: float = EI_CO2,
                          ei_h2o: float = EI_H2O,
                          fsc: float = FSC_CONVENTIONAL) -> dict[str, float]:
    """
    Total cruise emissions of CO2, H2O and SOx from fuel burn and EIs.

    Returns
    -------
    dict with keys 'CO2', 'H2O', 'SO2', 'SO4' (kg)
    """
    ei_so2, ei_so4 = ei_sox_from_fsc(fsc)
    return {
        "CO2": fuel_kg * ei_co2 / 1000.0,
        "H2O": fuel_kg * ei_h2o / 1000.0,
        "SO2": fuel_kg * ei_so2 / 1000.0,
        "SO4": fuel_kg * ei_so4 / 1000.0,
    }


# ---------------------------------------------------------------------------
# 2) BFFM2 helpers: ambient ratios and sea-level fuel flow
#    (needed ONLY to look up NOx / nvPM EIs in the EEDB table)
# ---------------------------------------------------------------------------
def isa_ratios(T: float, p: float) -> tuple[float, float]:
    """Return (theta_amb, delta_amb) = (T / 288.15 K, p / 101325 Pa)."""
    return T / 288.15, p / 101325.0


def ff_sea_level(ff: float, M: float, T: float, p: float) -> float:
    """
    Convert fuel flow at cruise to the equivalent sea-level (reference) fuel flow.

        W_ff,SL = W_ff,alt * theta_amb**3.8 / delta_amb * exp(0.2 * M**2)

    Parameters
    ----------
    ff : fuel flow PER ENGINE at cruise (kg/s)  [= m_fuel / t_cruise / n_engines]
    M, T, p : Mach number, ambient temperature (K), ambient pressure (Pa)

    Returns
    -------
    ff_sl : float   sea-level-equivalent fuel flow per engine (kg/s)

    Notes
    -----
    EEDB fuel flows are per engine and uninstalled; optionally apply the BFFM2
    installation corrections to the EEDB flows (or state that you neglect them).
    """
    theta_amb, delta_amb = isa_ratios(T, p)
    return ff * theta_amb**3.8 / delta_amb * np.exp(0.2 * M**2)
# ---------------------------------------------------------------------------
# BFFM2 helper: sea-level EI from EEDB data (log-log interpolation)
# ---------------------------------------------------------------------------
def ei_sea_level_loglog(ei_vec, ff_ref_vec, ff_sl: float) -> float:
    """
    Sea-level emission index at fuel flow `ff_sl`, by linear interpolation of the
    EEDB points in log-log space. Extends the first/last segment outside the
    EEDB range (np.interp would clamp). All EEDB EIs must be > 0.

    ei_vec : (4,) EEDB EIs;  ff_ref_vec : (4,) EEDB fuel flows per engine (kg/s)
    """
    ff_ref = np.asarray(ff_ref_vec, dtype=float)
    ei_ref = np.asarray(ei_vec, dtype=float)
    order = np.argsort(ff_ref)                 # sort once: keeps flow/EI pairs together
    x = np.log(ff_ref[order])
    y = np.log(ei_ref[order])
    lx = np.log(ff_sl)

    if lx < x[0]:
        ly = y[0] + (y[1] - y[0]) / (x[1] - x[0]) * (lx - x[0])
    elif lx > x[-1]:
        ly = y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (lx - x[-1])
    else:
        ly = np.interp(lx, x, y)
    return float(np.exp(ly))


# ---------------------------------------------------------------------------
# 3) NOx emission index at cruise
# ---------------------------------------------------------------------------
def NOx_EI(ei_vec, M: float, T: float, p: float, ff: float,
           ff_ref_vec, q: float = 0.0):
    """
    NOx emission index at cruise conditions (g NO2 / kg fuel) via BFFM2.

    Steps
    -----
    1. ff_sl = ff_sea_level(ff, M, T, p)
    2. EI_SL = interpolate EEDB (ff_ref_vec, ei_vec) at ff_sl, LINEARLY IN LOG-LOG
       SPACE (log both axes, interpolate, exp the result). Extrapolate along the
       nearest segment if ff_sl falls outside the EEDB range (np.interp clamps!).
    3. EI_alt = EI_SL * sqrt(delta**1.02 / theta**3.3) * exp(H),  H = -19 (q - 0.0063)

    Parameters
    ----------
    ei_vec : (4,) EEDB NOx EIs at the certification settings (g/kg)
    M, T, p : cruise Mach, temperature (K), pressure (Pa)
    ff : cruise fuel flow per engine (kg/s)
    ff_ref_vec : (4,) EEDB fuel flows per engine (kg/s)
    q : specific humidity (kg H2O / kg air); q = 0 

    Returns
    -------
    ei_nox : float (g/kg)
    """
    theta_amb, delta_amb = isa_ratios(T, p)

    # 1) Equivalent sea-level fuel flow
    ff_sl = ff_sea_level(ff, M, T, p)

    # 2) Sea-level EI: log-log interpolation of the EEDB data
    ei_nox_sl = ei_sea_level_loglog(ei_vec, ff_ref_vec, ff_sl)

    # 3) Ambient correction (pressure, temperature, humidity)
    H = -19.0 * (q - 0.0063)
    ei_nox = ei_nox_sl * np.sqrt(delta_amb**1.02 / theta_amb**3.3) * np.exp(H)

    return float(ei_nox)  # NOx emission index at cruise (g/kg)


# ---------------------------------------------------------------------------
# 4) nvPM number emission index at cruise
# ---------------------------------------------------------------------------
def nvPM_EI(ei_num_vec, M: float, T: float, p: float, ff: float, ff_ref_vec,
            method: str = "BFFM2", **kwargs) -> float:
    """
    nvPM NUMBER emission index (#/kg fuel) at cruise conditions.

    Parameters
    ----------
    ei_num_vec : (4,) EEDB nvPM number EIs at the certification settings (#/kg)
    M, T, p : cruise Mach, temperature (K), pressure (Pa)
    ff : cruise fuel flow per engine (kg/s)
    ff_ref_vec : (4,) EEDB fuel flows per engine (kg/s)
    method : {"BFFM2", "MEEM"}
    **kwargs : method-specific inputs for MEEM (OPR, ...)

    Returns
    -------
    ei_number : float   (#/kg fuel)

    Notes
    -----
    BFFM2 basic method: the EI is interpolated (log-log) at the sea-level-equivalent
    fuel flow and used at cruise WITHOUT an altitude correction. The BFFM2 altitude
    correlations (theta/delta, humidity) are defined for NOx, CO and HC only and
    are not valid for soot; a proper nvPM altitude correction belongs to MEEM.
    """
    method = method.upper()
    if method == "BFFM2":
        ff_sl = ff_sea_level(ff, M, T, p)
        return ei_sea_level_loglog(ei_num_vec, ff_ref_vec, ff_sl)
    elif method == "MEEM":
        # TODO (advanced)
        raise NotImplementedError
    raise ValueError(f"Unknown nvPM method '{method}'; use 'BFFM2' or 'MEEM'.")
