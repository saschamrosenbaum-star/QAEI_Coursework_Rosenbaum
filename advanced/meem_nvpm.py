"""
meem_nvpm.py
------------
Advanced method, step 3: nvPM emission indices at altitude with the Mission Emissions Estimation Methodology (MEEM).

Source: Ahrens, Mery, Guenard & Miake-Lye (2023), "A New Approach to Estimate Particulate Matter Emissions From
Ground Certification Data: The nvPM Mission Emissions Estimation Methodology", J. Eng. Gas Turbines Power 145(3),
031019.

The method turns the four ground certification (LTO) nvPM values of the ICAO EEDB into emission indices at altitude:

    Step 0  smoke number -> EI_mass, EI_num at the four LTO points (only needed if the EEDB has no nvPM data)
    Step 1  in-flight combustor-inlet pressure P3 and temperature T3 from altitude, Mach and the engine's pressure
            ratio pi00 (a simple compressor model)
    Step 2  ground-reference (GR) state with the SAME T3 at sea level static -> GR thrust fraction F_GR/F00
    Step 3  interpolate the EEDB EIs (linearly, vs thrust fraction) to that GR thrust fraction
    Step 4  transpose ground -> flight:  EI_alt = EI_GR * (P3_alt/P3_GR)^1.35 * 1.1^2.5, number EI scaled by the
            ground ratio EI_num/EI_mass

Inputs the engine needs (from the EEDB data card): the operating pressure ratio pi00 and the four-mode nvPM EIs.
The thrust F00 is NOT needed for the EIs (Step 2 gives a thrust RATIO), only to quote an absolute thrust.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GAMMA = 1.4
T_AMB_SL = 288.15           # K,  sea-level ISA (Step 2, "Tamb")
P_AMB_SL = 101325.0         # Pa, sea-level ISA (Step 2, "Pamb")
LTO_THRUST = np.array([0.07, 0.30, 0.85, 1.00])      # idle, approach, climb-out, take-off (fraction of F00)
PEAK_FRACTION = {"mid": 0.575, "high": 0.925}        # where the 5th (peak) point is placed (Step 3)
EXP_P3 = 1.35               # pressure exponent of the transposition, Eq. 15
EXP_PHI = 2.5               # equivalence-ratio exponent, Eq. 15
ENRICHMENT = 1.1            # EF = phi_alt/phi_gr, Eq. 14

# Table 3: compressor efficiency and pressure coefficient per phase
ETA_COMP = {"climb": 0.88, "cruise": 0.88, "descent": 0.70}
PI_CRUISE, PI_DESCENT = 0.95, 0.12


@dataclass
class MEEMEngine:
    """
    Engine data needed by MEEM.

    pi00 : operating pressure ratio at take-off, sea level static (the EEDB 'Pressure Ratio (rated output)').
           PLACEHOLDER 32.8: it is the maximum take-off OPR of a PW1127G-JM performance deck from the open UNICADO
           engine library, NOT the EEDB value. Replace it with the number on your data card.
    bpr  : bypass ratio, only used by Step 0 (smoke number route).
    ei_mass_mg_kg, ei_num_per_kg : EEDB nvPM EIs at 7 / 30 / 85 / 100 % thrust (idle, approach, climb-out, take-off).
    peak_mass_mg_kg, peak_num_per_kg, peak_where : the reported maximum EI between 7 and 100 % thrust and whether it
           lies between 30-85 % ("mid") or 85-100 % ("high"); None = use the 4-point method.
    """
    pi00: float = 32.8
    bpr: float = 12.5
    ei_mass_mg_kg: tuple = (2.7, 0.4, 31.4, 37.7)
    ei_num_per_kg: tuple = (3.25e14, 4.07e13, 4.01e14, 3.12e14)
    peak_mass_mg_kg: float | None = None
    peak_num_per_kg: float | None = None
    peak_where: str | None = None


# ---------------------------------------------------------------------------------------------------------------
# Step 0: smoke number -> EI at the LTO points (SCOPE11); not needed when the EEDB has nvPM data
# ---------------------------------------------------------------------------------------------------------------
AFR_LTO = np.array([106.0, 83.0, 51.0, 45.0])        # Wayson et al.: idle, approach, climb-out, take-off
GMD_LTO_NM = np.array([20.0, 20.0, 40.0, 40.0])      # geometric mean diameters [nm]


def ei_from_smoke_number(sn, bpr: float, afr=AFR_LTO, gmd_nm=GMD_LTO_NM):
    """
    Eqs. 1-5. For each LTO mode returns (EI_mass [mg/kg], EI_num [#/kg]) from the smoke number SN.
    (The paper prints the logistic exponent as -1.099 in the text and -1.098 in Fig. 2; the SCOPE11 value, 1.098, is
    used. The difference is negligible.)
    """
    sn, afr, gmd = np.asarray(sn, float), np.asarray(afr, float), np.asarray(gmd_nm, float)
    ci = 648.4 * np.exp(0.0766 * sn) / (1.0 + np.exp(-1.098 * (sn - 3.064)))              # Eq. 1   [ug/m3]
    q = 0.776 * afr * (1.0 + bpr) + 0.767                                                 # Eq. 2   [m3/kg]
    kslm = np.log((3.219 * ci * (1.0 + bpr) + 312.5) / (ci * (1.0 + bpr) + 42.6))         # Eq. 3
    ei_mass = ci * q * kslm                                                               # Eq. 4   [ug/kg]
    ei_mass_mg = ei_mass / 1000.0                                                         # Eq. 4 is quoted in mg/kg
    # Eq. 5: mean particle mass for a log-normal size distribution (density 1 g/cm3 = 1e9 mg/m3, sigma_g = 1.8)
    m_particle_mg = np.pi / 6.0 * 1e9 * (gmd * 1e-9) ** 3 * np.exp(4.5 * np.log(1.8) ** 2)
    return ei_mass_mg, ei_mass_mg / m_particle_mg


# ---------------------------------------------------------------------------------------------------------------
# Step 1: in-flight combustor inlet conditions
# ---------------------------------------------------------------------------------------------------------------
def isa(h_ft, mach):
    """Tables 1 and 2: static and total temperature [K] and pressure [Pa] at altitude h [ft] and Mach number."""
    h = np.asarray(h_ft, dtype=float)
    t_alt = np.where(h < 36089.0, 288.15 * (1.0 - h / 145442.0), 288.15 * 0.751865)
    p_alt = np.where(h < 36089.0, 101325.0 * (1.0 - h / 145442.0) ** 5.255876,
                     101325.0 * 0.223361 * np.exp(-(h - 36089.0) / 20806.0))
    f = 1.0 + 0.5 * (GAMMA - 1.0) * np.asarray(mach, float) ** 2
    return dict(t_K=t_alt, p_Pa=p_alt, tt_K=t_alt * f, pt_Pa=p_alt * f ** (GAMMA / (GAMMA - 1.0)))


def pressure_coefficient(phase: str, h_ft=None, h_cruise_ft: float = 30000.0):
    """Table 3 / Eq. 9: cruise 0.95, descent 0.12, climb 0.85 -> 1.15 linearly from 3000 ft to the cruise altitude."""
    if phase == "cruise":
        return PI_CRUISE
    if phase == "descent":
        return PI_DESCENT
    if phase == "climb":
        return 0.85 + (1.15 - 0.85) * (np.asarray(h_ft, float) - 3000.0) / (h_cruise_ft - 3000.0)    # Eq. 9
    raise ValueError(f"phase must be 'climb', 'cruise' or 'descent', got {phase!r}")


def step1_p3t3(h_ft, mach, pi00: float, phase: str = "cruise", h_cruise_ft: float = 30000.0) -> dict:
    """Eqs. 6-8: combustor-inlet pressure P3 [Pa] and temperature T3 [K] at altitude."""
    a = isa(h_ft, mach)
    pi_alt = pressure_coefficient(phase, h_ft, h_cruise_ft)
    p3_over_pt = 1.0 + pi_alt * (pi00 - 1.0)                                              # Eq. 7
    eta = ETA_COMP[phase]
    t3_over_tt = 1.0 + (p3_over_pt ** ((GAMMA - 1.0) / GAMMA) - 1.0) / eta                # Eq. 8
    return dict(p3_Pa=p3_over_pt * a["pt_Pa"], t3_K=t3_over_tt * a["tt_K"], **{k: a[k] for k in ("tt_K", "pt_Pa")})


# ---------------------------------------------------------------------------------------------------------------
# Step 2: ground reference state (same T3 at sea level static)
# ---------------------------------------------------------------------------------------------------------------
def step2_ground_reference(t3_K, pi00: float, phase: str = "cruise") -> dict:
    """Eqs. 11-12: P3 [Pa] and thrust fraction F_GR/F00 of the sea-level engine that has T3_GR = T3_alt."""
    eta = ETA_COMP[phase]
    p3_over_pamb = (1.0 + eta * (np.asarray(t3_K, float) / T_AMB_SL - 1.0)) ** (GAMMA / (GAMMA - 1.0))   # Eq. 11
    return dict(p3gr_Pa=p3_over_pamb * P_AMB_SL, f_ratio=(p3_over_pamb - 1.0) / (pi00 - 1.0))             # Eq. 12


# ---------------------------------------------------------------------------------------------------------------
# Step 3: interpolation of the EEDB values to the GR thrust fraction
# ---------------------------------------------------------------------------------------------------------------
def step3_interpolate(f_ratio, ei_lto, peak: float | None = None, peak_where: str | None = None):
    """
    Linear interpolation of an EEDB emission index (4 LTO points, or 5 with the reported peak) at the GR thrust
    fraction. np.interp holds the end values outside 7-100 % (no extrapolation), as the paper recommends.
    """
    x, y = list(LTO_THRUST), list(ei_lto)
    if peak is not None and peak_where in PEAK_FRACTION:           # 5-point method; a peak at an LTO point -> 4-point
        xp = PEAK_FRACTION[peak_where]
        x.append(xp)
        y.append(peak)
        order = np.argsort(x)
        x, y = np.asarray(x)[order], np.asarray(y)[order]
    return np.interp(f_ratio, x, y)


# ---------------------------------------------------------------------------------------------------------------
# Step 4: ground -> flight transposition
# ---------------------------------------------------------------------------------------------------------------
def step4_transpose(ei_mass_gr, ei_num_gr, p3_alt_Pa, p3_gr_Pa, enrichment: float = ENRICHMENT):
    """Eqs. 15-16: EI_mass,alt = EI_mass,GR (P3_alt/P3_GR)^1.35 EF^2.5; EI_num,alt = EI_mass,alt EI_num,GR/EI_mass,GR."""
    ei_mass_alt = ei_mass_gr * (p3_alt_Pa / p3_gr_Pa) ** EXP_P3 * enrichment ** EXP_PHI
    return ei_mass_alt, ei_mass_alt * ei_num_gr / ei_mass_gr


# ---------------------------------------------------------------------------------------------------------------
# All steps together
# ---------------------------------------------------------------------------------------------------------------
def meem_ei(h_ft, mach, eng: MEEMEngine | None = None, phase: str = "cruise", h_cruise_ft: float = 30000.0,
            p3_Pa=None, t3_K=None, enrichment: float = ENRICHMENT) -> dict:
    """
    nvPM emission indices at altitude for scalar or array flight conditions.

    p3_Pa, t3_K : optional combustor-inlet conditions from another source (for example the pyCycle engine) that
                  replace Step 1. Steps 2-4 then run from them.
    Returns EI_mass [mg/kg], EI_num [#/kg] and the intermediate quantities (P3, T3, GR thrust fraction, ...).
    """
    eng = eng or MEEMEngine()
    if p3_Pa is None or t3_K is None:
        s1 = step1_p3t3(h_ft, mach, eng.pi00, phase, h_cruise_ft)
        p3, t3 = s1["p3_Pa"], s1["t3_K"]
    else:
        p3, t3 = np.asarray(p3_Pa, float), np.asarray(t3_K, float)
    s2 = step2_ground_reference(t3, eng.pi00, phase)
    f = s2["f_ratio"]
    ei_m_gr = step3_interpolate(f, eng.ei_mass_mg_kg, eng.peak_mass_mg_kg, eng.peak_where)
    ei_n_gr = step3_interpolate(f, eng.ei_num_per_kg, eng.peak_num_per_kg, eng.peak_where)
    ei_m, ei_n = step4_transpose(ei_m_gr, ei_n_gr, p3, s2["p3gr_Pa"], enrichment)
    return dict(ei_mass_mg_kg=ei_m, ei_num_per_kg=ei_n, ei_mass_gr_mg_kg=ei_m_gr, ei_num_gr_per_kg=ei_n_gr,
                p3_Pa=p3, t3_K=t3, p3gr_Pa=s2["p3gr_Pa"], f_gr_over_f00=f)


def cruise_nvpm(profile: dict, perf: dict, eng: MEEMEngine | None = None, p3_Pa=None, t3_K=None,
                enrichment: float = ENRICHMENT, h_cruise_ft: float | None = None) -> dict:
    """
    nvPM emitted over the cruise legs of the SimBrief profile.
        mass   = EI_mass * fuel_leg      [mg]   -> kg
        number = EI_num  * fuel_leg      [#]
    with fuel_leg from the Poll-Schumann model (perf['fuel_flow_kg_s'] x duration), so nvPM is tied to the same fuel
    total as NOx. Altitude and Mach come from the profile (flight level x 100 ft); temperature and pressure are the
    ISA values the paper uses. Leave p3_Pa / t3_K as None to use MEEM's own Step 1.
    """
    h_ft = np.asarray(profile["fl"], float) * 100.0
    mach = np.asarray(profile["mach"], float)
    r = meem_ei(h_ft, mach, eng, "cruise", h_cruise_ft or float(h_ft.max()), p3_Pa, t3_K, enrichment)
    fuel = np.asarray(perf["fuel_flow_kg_s"], float) * np.asarray(profile["duration_s"], float)   # [kg] per leg
    mass_kg, number = r["ei_mass_mg_kg"] * fuel * 1e-6, r["ei_num_per_kg"] * fuel
    return dict(r, fuel_kg_leg=fuel, nvpm_mass_kg_leg=mass_kg, nvpm_number_leg=number,
                fuel_kg=float(fuel.sum()), nvpm_mass_kg=float(mass_kg.sum()), nvpm_number=float(number.sum()),
                ei_mass_mean_mg_kg=float(mass_kg.sum() / fuel.sum() * 1e6),
                ei_num_mean_per_kg=float(number.sum() / fuel.sum()))
