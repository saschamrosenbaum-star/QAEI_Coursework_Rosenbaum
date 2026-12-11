"""
contrail_forcing.py
-------------------
Basic method for contrails (Set 3): using the supplied pyContrails/CoCiP results.

Files  <data_dir>/QAEI_Contrails/ATLANTIC_MM.npz   (MM = 01..12; check the real folder name, the Drive download
is called "drive-download-...-001"). Each file holds, for 2019 meteorology and a 09:00 UTC take-off every day:
    distance_in_km  scalar route length (km)
    waypoints       (N, 2) trajectory as [LON, LAT] degrees
    ef              (D,)  contrail energy forcing of ONE flight on each day (J);  negative = net cooling
    time            (D,)  datetime64 stamps
ATLANTIC: 517 waypoints, 5168 km, D = 31/28/30..; mean EF per km: Jan +14, Feb -14, Mar -6, Apr -7,
May +3, Jun +10, Jul +8, Aug +3, Sep -2, Oct -11, Nov -13, Dec -3 GJ/km
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

AGWP100_CO2 = 8.8e-14       # W m-2 yr kg-1, absolute GWP of CO2 over 100 yr (value on the tutorial slide)
ERF_OVER_RF = 0.42          # contrail ERF / RF efficacy (Lee et al. 2021; used by Teoh et al.)
EARTH_AREA_M2 = 5.1e14
SECONDS_PER_YEAR = 365.25 * 24 * 3600
DAYS_IN_MONTH_2019 = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def load_contrail_month(data_dir, name: str, month: int) -> dict:
    """Load <name>_<MM>.npz (month 1-12) into a dict: distance_in_km, waypoints, ef, time."""
    fname = f"{name}_{month:02d}.npz"
    matches = sorted(Path(data_dir).rglob(fname))
    if not matches:
        raise FileNotFoundError(f"{fname} not found under {data_dir}")
    with np.load(matches[0], allow_pickle=True) as d:
        return {k: d[k] for k in d.files}


def mean_ef_per_km(month_data: dict) -> float:
    """Mean over the daily entries of ef divided by distance_in_km (J/km)."""
    return float(np.mean(month_data["ef"]) / float(month_data["distance_in_km"]))


def annual_contrail_ef(data_dir, name: str, flights_per_year: int) -> dict:
    """
    Annual contrail energy forcing (J) of the airline.

    The files give the EF of one flight per day (09:00 take-off). Each day's value is scaled to
    flights_per_year / 365 flights, so annual EF is sum over the days of the year, times flights per day;
    """
    flights_per_day = flights_per_year / 365.0
    monthly_ef, ef_per_km = [], []
    for m in range(1, 13):
        d = load_contrail_month(data_dir, name, m)
        monthly_ef.append(float(np.sum(d["ef"])) * flights_per_day)
        ef_per_km.append(mean_ef_per_km(d))
    return {"monthly_ef_J": np.array(monthly_ef), "annual_ef_J": float(np.sum(monthly_ef)),
            "ef_per_km_J": np.array(ef_per_km)}


def ef_to_co2e(ef_joule: float, agwp100: float = AGWP100_CO2, erf_over_rf: float = ERF_OVER_RF) -> float:
    """
    Convert a contrail energy forcing (J) to tonnes of CO2-equivalent (GWP100), tutorial slide / Teoh et al.:

        GWP100 [kg CO2e] = EF_contrail * (ERF/RF) / ( AGWP100_CO2 * m_CO2 * A_earth * seconds_per_year )

    with m_CO2 = 1 kg, AGWP100 = 8.8e-14 yr W m-2 kg-1, A_earth = 5.1e14 m2, 365.25 d.
    The denominator is the energy 1 kg of CO2 puts into the Earth system over 100 years, = 1.42e9 J.
    Returns tonnes (negative = net cooling).
    """
    ef_co2_100 = agwp100 * 1.0 * EARTH_AREA_M2 * SECONDS_PER_YEAR      # J per kg CO2
    return ef_joule * erf_over_rf / ef_co2_100 / 1e3


def contrail_gwp100(ef_joule: float, co2_kg: float) -> float:
    """
    Dimensionless contrail GWP100, Teoh et al. (2024) Eqs. (11)-(12):

        GWP100 = EF_contrail * (ERF/RF) / EF_CO2,100 ,   EF_CO2,100 = AGWP100 * (365*24*3600 s) * m_CO2 * S_Earth

    i.e. the contrail effect per kg of CO2 emitted by the SAME flights (m_CO2 = the airline's annual CO2, kg).
    Equals ef_to_co2e(EF) [kg] / m_CO2 [kg]. Paper (global 2019 fleet): 0.30; Lee et al. (2021): 0.63.
    (Paper constants: S_Earth = 5.101e14 m2, 365-day year, AGWP100 = 88.0e-15)
    """
    return ef_to_co2e(ef_joule) * 1e3 / co2_kg


def flight_fractions(data_dir, name: str) -> dict:
    """
    Fraction of flights (all days of the year) with a net cooling / net warming contrail, in %.
    ef < 0 cooling, ef > 0 warming, ef == 0 no contrail.
    """
    ef = np.concatenate([load_contrail_month(data_dir, name, m)["ef"] for m in range(1, 13)])
    n = ef.size
    return {"cooling_pct": 100 * np.sum(ef < 0) / n, "warming_pct": 100 * np.sum(ef > 0) / n,
            "none_pct": 100 * np.sum(ef == 0) / n}
