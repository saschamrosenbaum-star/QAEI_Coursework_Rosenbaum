"""
route_profile.py   --   the LHR-BOS cruise profile of the advanced fuel-burn model (from one SimBrief flight plan)
==========================================================================================================
The Poll-Schumann model needs, along the route, pressure, Mach, the air temperature and the TIME
spent on each leg. These come from the SimBrief OFP: extract_simbrief.py turned its flight log into
data/simbrief_LHR_BOS.csv once; this file loads it and builds the cruise profile (top of climb -> top of descent).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def fl_to_pressure(fl) -> np.ndarray:
    """Static pressure (Pa) at pressure altitude FL x 100 ft in the ISA: troposphere power law, exponential above 11 km."""
    h = np.asarray(fl, dtype=float) * 100.0 * 0.3048
    p_trop = 101325.0 * (1.0 - 2.25577e-5 * h) ** 5.25588
    p_strat = 22632.06 * np.exp(-(h - 11000.0) / 6341.62)
    return np.where(h <= 11000.0, p_trop, p_strat)


def load_simbrief_csv(path: Path) -> list[dict]:
    """
    Read data/simbrief_LHR_BOS.csv (made once by extract_simbrief.py from the OFP's flight log). One dict per waypoint,
    numbers converted to float (empty -> None). The flight conditions (fl, mach, tas_kt, oat_c, wind) of a row describe
    the leg that ENDS at that waypoint; FIR-boundary rows have none.

    REFERENCE NUMBERS from the OFP (LHR-BOS, 09 Dec 2026, A321neo / LEAP-1A32, cost index 5), to validate against:
        TOW 93,500 kg (maximum), ZFW 71,652 kg, 207 pax; trip fuel 17,825 kg in 7 h 18 min (brakes-off to on)
        ground distance 3,016 NM, air distance 3,098 NM, great circle 2,829 NM; average wind 246/21 (11 kt headwind)
        flight levels FL320 -> 330 -> 340 (steps at PIKIL, DORYY); Mach 0.78 at the top of climb, 0.76 across the Atlantic
        planned burn at TOC 2.6 t, at TOD 17.7 t  ->  cruise fuel ~ 15.1 t (+-0.1-0.2 t, only 0.1 t resolution)
    The OFP is WESTBOUND only (headwind): a return leg needs its own OFP (BOS-LHR) for the annual number.
    """
    import csv
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if v not in ("", None) and k != "ident" else (v if k == "ident" else None))
                         for k, v in r.items()})
    return rows


def cruise_profile_from_simbrief(rows: list[dict], tow_kg: float = 93500.0) -> dict:
    """
    Build the CRUISE profile (top of climb -> top of descent) in the format cruise_fuel_along_profile expects:
        duration_s, p_pa, mach, T_K     (one entry per leg)
    plus, for reporting: leg_nm (ground distance), fl, tas_kt, gs_kt, headwind_kt, and mass_toc_kg = tow_kg - burn at TOC.
    Rules:
      * legs run between consecutive rows from 'T O C' to 'T O D'; duration = difference in cumulative time ttlt_min
        (1-minute resolution), ground distance = difference in rdis_nm;
      * flight conditions come from the row that ENDS the leg; a FIR-boundary row (fl is None) has none, so it inherits
        them from the next row that has some;
      * p from fl_to_pressure(fl); T = 273.15 + oat_c (the OFP temperature, not ISA).
    Check values for the LHR-BOS OFP: 21 legs, 379 min, 2731 NM, mass at TOC 90,900 kg.
    """
    idents = [r["ident"] for r in rows]
    i_toc, i_tod = idents.index("T O C"), idents.index("T O D")
    legs = {k: [] for k in ("duration_s", "leg_nm", "fl", "mach", "oat_c", "tas_kt", "gs_kt", "headwind_kt")}
    for i in range(i_toc + 1, i_tod + 1):
        j = i
        while rows[j]["fl"] is None:                     # FIR-boundary row: take the conditions of the next full row
            j += 1
        c = rows[j]
        legs["duration_s"].append((rows[i]["ttlt_min"] - rows[i - 1]["ttlt_min"]) * 60.0)
        legs["leg_nm"].append(rows[i - 1]["rdis_nm"] - rows[i]["rdis_nm"])
        for k in ("fl", "mach", "oat_c", "tas_kt", "gs_kt", "headwind_kt"):
            legs[k].append(c[k])
    out = {k: np.array(v, dtype=float) for k, v in legs.items()}
    out["p_pa"] = fl_to_pressure(out["fl"])
    out["T_K"] = 273.15 + out["oat_c"]
    out["mass_toc_kg"] = tow_kg - rows[i_toc]["pbrn_t"] * 1000.0
    out["ofp_cruise_fuel_kg"] = (rows[i_tod]["pbrn_t"] - rows[i_toc]["pbrn_t"]) * 1000.0     # for validation (+-0.1-0.2 t)
    return out
