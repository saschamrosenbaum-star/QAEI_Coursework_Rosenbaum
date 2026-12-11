"""
contrail_epm.py
---------------
Simple "early plume model" (EPM) for contrails

    1. Can a contrail FORM?    Schmidt-Appleman criterion (SAC)   -> mixing_line, estimate_critical_temperature
    2. Can it PERSIST?          ice supersaturation, RHi > 100 %    -> p_sat_ice
    3. How many crystals form?  activation (Braeuer et al. 2021)   -> activation_fraction
    4. How many survive?        vortex losses (Lottermoser & Unterstrasser 2025) -> survival_fraction
    5. Put together             N_ice = (mdot_f / V) * n_eng * EI_nvPM * f_a * f_Ns   -> predict_contrail

Units: T in K, pressures in Pa, lengths in m, EI in kg/kg (or #/kg), energy in J.

FILE NOT USED IN ACTUAL BAU BASIC METHOD CALCULATIONS - IMPLEMENTATION OF SLIDE EARLY PLUME CONTRAIL MODEL 
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ETA_OVERALL = 0.3      # overall engine efficiency assumed throughout the coursework
EI_H2O = 1.24          # kg water per kg fuel (same value as the cruise emissions, 1240 g/kg)
Q_FUEL = 44.1e6        # J/kg, lower heating value (as in cruise_fuel)
CP_AIR = 1004.0        # J/(kg K), isobaric specific heat of air
EPS = 0.622            # molar-mass ratio M_H2O / M_air
R_V = 461.5            # J/(kg K), gas constant of water vapour
R_AIR = 287.05        # J/(kg K), gas constant of dry air
GRAV = 9.81            # m s-2
KAPPA = 3.5            # adiabatic index used by L&U2025
GAMMA_D = 9.8e-3       # K/m, dry adiabatic lapse rate

# Lottermoser & Unterstrasser (2025) fit coefficients, Eqs. (13a)-(13g)
LU_BETA0, LU_BETA1, LU_ALPHA0 = 0.42, 1.31, -1.00
LU_ALPHA_ATM, LU_ALPHA_EMIT, LU_ALPHA_DESC, LU_GAMMA = 1.27, 0.42, 0.49, 0.16
LU_N0_REF = 3.38e12    # m-1, reference initial ice crystal number per metre (A350 reference)
LU_BSPAN_REF = 60.3    # m
LU_N0_STAR_REF = 3.38e12 / (2 * np.pi * (1.5 + 0.314 * 60.3) ** 2)   # = n0,ref = 1.29e9 m-3 (check!)


# ---------------------------------------------------------------------------
# 1. Saturation vapour pressures
# ---------------------------------------------------------------------------
def p_sat_liquid(T):
    """
    Saturation vapour pressure over liquid water (Pa), WMO approximation, T in K:

        e_s,l = 611.2 * exp( (17.62 T - 4812.9) / (T - 30.03) )
    """
    e_sl = 611.2 * np.exp((17.62 * T - 4812.9 ) / (T - 30.03))
    return e_sl


def p_sat_ice(T):
    """
    Saturation vapour pressure over ice (Pa), WMO approximation, T in K:

        e_s,i = 611.2 * exp( (22.46 T - 6134.9) / (T - 0.53) )
    """
    e_si = 611.2 * np.exp( (22.46* T - 6134.9) / (T - 0.53) )
    return e_si

# ---------------------------------------------------------------------------
# 2. Mixing line and Schmidt-Appleman criterion
# ---------------------------------------------------------------------------
def mixing_line(p, eta: float = ETA_OVERALL, ei_h2o: float = EI_H2O, cp: float = CP_AIR,
                eps: float = EPS, q_fuel: float = Q_FUEL):
    """
    Gradient G (Pa/K) of the exhaust mixing line in the (T, p_H2O) diagram:

        G = EI_H2O * cp * p_amb / ( eps * Q * (1 - eta) )

    p   : ambient pressure (Pa)          eta : overall engine efficiency (-), default 0.3 (coursework assumption)
    Reference value: p = 23842 Pa (our cruise), eta = 0.3, Q = 44.1 MJ/kg -> G = 1.55 Pa/K  
    """
    G = (ei_h2o * cp * p) / (eps * q_fuel * (1 - eta) )
    return G # mixing line gradient 


def estimate_critical_temperature(G, p_h2o):
    """
    Critical (liquid-saturation) temperature T_LC (K) below which a contrail forms, for mixing-line
    gradient G (Pa/K) and ambient water-vapour partial pressure p_h2o (Pa).

    Use Gierens (2021) for the tangent point T_LM (valid G <= 2 Pa/K):

        T_LM = 226.69 + 9.43 ln(G - 0.053) + 0.720 (ln(G - 0.053))^2
        T_LC = T_LM - ( e_s,l(T_LM) - p_h2o ) / G

    Return T_LC (and optionally T_LM).  Then  dT_SAC = T_amb - T_LC :
        dT_SAC > 0  -> no contrail;   dT_SAC < 0 -> contrail forms;   dT_SAC << 0 -> big, long-lived contrail.
    p_h2o = RHi * p_sat_ice(T_amb) for an ambient relative humidity w.r.t. ice RHi (fraction).

    Tutorial table (slides, eta = 0.3): (220 K, 200 hPa, RHi 99 %) -> -1.58 K (slide: -1.5; forms, no persist);
    (230 K, 300 hPa, 110 %) -> +1.56 K (slide: +1.6; no formation; G = 1.95 is at the edge of the fit);
    (240 K, 250 hPa, 105 %) -> +0.69 K (no formation).
    """
    ln_g = np.log(G - 0.053)
    t_lm = 226.69 + 9.43 * ln_g + 0.720 * ln_g ** 2          # tangent point of mixing line with liquid curve (K)
    t_lc = t_lm - (p_sat_liquid(t_lm) - p_h2o) / G           # critical temperature (K)
    return t_lc


# ---------------------------------------------------------------------------
# 3. Activation (Braeuer et al. 2021, fit from Teoh et al. 2022)
# ---------------------------------------------------------------------------
def activation_fraction(dT_sac):
    """
    Fraction f_a of emitted soot particles that activate into ice crystals:

        f_a = -0.661 * exp(dT_sac) + 1        (dT_sac in K, only meaningful for dT_sac < 0)

    Return 0 if dT_sac >= 0 (no formation) and keep 0 <= f_a <= 1.  (Large negative dT_sac -> f_a -> 1.)
    """
    dT_sac = np.asarray(dT_sac, dtype=float)
    f_a = np.where(dT_sac < 0, -0.661 * np.exp(dT_sac) + 1, 0.0)
    return float(f_a) if f_a.ndim == 0 else f_a
     


# ---------------------------------------------------------------------------
# 4. Vortex-phase survival (Lottermoser & Unterstrasser 2025, "L&U2025" & activation function from Braeuer et al 2021)
# ---------------------------------------------------------------------------
def survival_fraction(T, p, rhi, n_bv, b_span, mass, speed, fuel_per_m, ei_ice_per_kg,
                      ei_h2o: float = EI_H2O, gamma0=None):
    """
    Fraction f_N,s of initial ice crystals that survive the vortex phase (L&U2025 Sect. 3.3 & Appendix A).

    Inputs
        T, p    : ambient temperature (K) and pressure (Pa) at flight level
        rhi     : ambient relative humidity w.r.t. ice (fraction, >1 if supersaturated); s_i = rhi - 1
        n_bv    : Brunt-Vaisala frequency (s-1); ~0.01 in the stratosphere-like cruise layer
        b_span  : wingspan (m);  mass: aircraft mass (kg);  speed: true airspeed (m/s)
        fuel_per_m    : fuel burned per metre of flight path, mdot_f / V (kg/m)
        ei_ice_per_kg : EI of initial ice crystals, # per kg fuel (soot number EI x f_a)
        gamma0  : optional circulation (m2/s); if None it is computed from mass, speed and density

    Steps (all lengths in metres)
      1. Aircraft quantities
           b_0     = pi/4 * b_span               (initial vortex separation)
           r_p     = 0.4 b_0 + 1.5               (plume radius, = 1.5 + 0.314 b_span; Eq. A6 of U2016)
           A_p     = 2 pi r_p^2                  (new in L&U2025;  A350 reference gives A_p ~ 2.6e3 m2)
           Gamma_0 = M g / (rho_air b_0 V)        (initial vortex circulation, m2/s; the authors' code falls back to
                                                      10 b_span - 70 if you have no better value)
           N_0     = fuel_per_m * ei_ice_per_kg   (ice crystals per metre of flight path)
           n_0     = N_0 / A_p ;   n_0* = n_0 / n_0,ref ;   Psi = 1 / n_0*      (Eq. 10, A1)
      2. Length scales (analytic fits, Appendix A3, T205 = T - 205):
           z_atm  = 607.46 m * s_i^0.897 * (T/205 K)^2.225
           z_emit = 1106.6 m * (rho_emit / 10 mg m-3)^(0.678 + 0.0116 T205) * exp(-(0.0807 + 0.000428 T205) T205)
                    with rho_emit = fuel_per_m * ei_h2o / A_p   (emitted water vapour concentration, kg/m3)
           z_desc = ( 8 Gamma_0 / (pi N_BV) )^(1/2)
      3. Combine (Eq. 9):
           z_1 = Psi^gamma * ( alpha_atm z_atm + alpha_emit z_emit ) - alpha_desc z_desc     
      4. Survival (Eqs. 11-12):
           f_N,s = beta0 + (beta1 / pi) * arctan( alpha0 + z_1 / 100 m )      clipped to [0, 1]
    Return 0 when rhi <= 1 (no persistence).
    """

    rhi = np.asarray(rhi, dtype=float)
    s_i = np.maximum(rhi - 1.0, 0.0)                                  # supersaturation (-)

    # 1) aircraft quantities
    rho_air = p / (R_AIR * T)
    b_0 = np.pi / 4 * b_span                                          # initial vortex separation (m)
    r_p = 0.314 * b_0 + 1.5                                             # plume radius (m) = 1.5 + 0.314 b_span
    A_p = 2 * np.pi * r_p ** 2                                        # plume cross-section (m2)
    if gamma0 is None:
        gamma0 = mass * GRAV / (rho_air * b_0 * speed)                # initial circulation (m2/s)
    N_0 = fuel_per_m * ei_ice_per_kg                                  # ice crystals per metre of flight path
    n_0 = N_0 / A_p
    n_0_ref = LU_N0_REF / (2 * np.pi * (0.4 * np.pi / 4 * LU_BSPAN_REF + 1.5) ** 2)
    psi = n_0_ref / n_0                                               # = 1 / n_0*

    # 2) length scales (m)
    T205 = T - 205.0
    rho_emit = fuel_per_m * ei_h2o / A_p                              # kg m-3
    z_atm = 607.46 * s_i ** 0.897 * (T / 205.0) ** 2.225
    z_emit = (1106.6 * (rho_emit / 1e-5) ** (0.678 + 0.0116 * T205)
              * np.exp(-(0.0807 + 0.000428 * T205) * T205))
    z_desc = np.sqrt(8 * gamma0 / (np.pi * n_bv))

    # 3) combine
    z_delta = psi ** LU_GAMMA * (LU_ALPHA_ATM * z_atm + LU_ALPHA_EMIT * z_emit) - LU_ALPHA_DESC * z_desc

    # 4) survival fraction (arctan fit), kept in [0, 1]; no persistence if rhi <= 1
    f_n_s = LU_BETA0 + (LU_BETA1 / np.pi) * np.arctan(LU_ALPHA0 + z_delta / 100.0)
    f_n_s = np.where(rhi > 1.0, np.clip(f_n_s, 0.0, 1.0), 0.0)
    return float(f_n_s) if f_n_s.ndim == 0 else f_n_s


# ---------------------------------------------------------------------------
# 5. Put it together
# ---------------------------------------------------------------------------
def predict_contrail(T, p, rhi, eta, n_bv, b_span, mass, speed, fuel_flow_per_engine, n_eng,
                     ei_nvpm_per_kg, return_details: bool = False):
    """
    Will a contrail form and persist at this waypoint, and how many ice crystals survive?

        1. persist?  rhi > 1  (else return 0)
        2. form?     dT_SAC = T - T_LC < 0   (G = mixing_line(p, eta); T_LC from estimate_critical_temperature,
                     with p_h2o = rhi * p_sat_ice(T))  else return 0
        3. f_a = activation_fraction(dT_SAC);  f_Ns = survival_fraction(...)
        4. N_ice (per metre of flight path)
              = (mdot_f / V) * n_eng * EI_nvPM * f_a * f_Ns        (mdot_f per engine, so fuel_per_m = mdot_f * n_eng / V)

    Returns N_ice (# per metre), or 0. With return_details=True returns a dict {dT_sac, f_a, f_Ns, N_ice_per_m}.
    Scalar inputs only (call per waypoint).
    """
    out = {"dT_sac": np.nan, "f_a": 0.0, "f_Ns": 0.0, "N_ice_per_m": 0.0}

    # 1) persistence: ice-supersaturated air
    if rhi <= 1.0:
        return out if return_details else 0.0

    # 2) formation: Schmidt-Appleman criterion
    G = mixing_line(p, eta)
    t_lc = estimate_critical_temperature(G, rhi * p_sat_ice(T))
    dT_sac = T - t_lc
    out["dT_sac"] = float(dT_sac)
    if dT_sac >= 0:
        return out if return_details else 0.0

    # 3) activation and vortex survival
    f_a = activation_fraction(dT_sac)
    fuel_per_m = fuel_flow_per_engine * n_eng / speed                  # kg of fuel per metre of flight path
    f_ns = survival_fraction(T, p, rhi, n_bv, b_span, mass, speed, fuel_per_m, ei_nvpm_per_kg * f_a)

    # 4) surviving ice crystals per metre of flight path
    n_ice = fuel_per_m * ei_nvpm_per_kg * f_a * f_ns
    out.update({"f_a": float(f_a), "f_Ns": float(f_ns), "N_ice_per_m": float(n_ice)})
    return out if return_details else float(n_ice)
