"""
aircraft_performance.py   --   ADVANCED METHOD 1: cruise fuel burn with the Poll & Schumann model
===============================================================================================
Poll & Schumann (2021), Aeronautical Journal.  Part 1 = the model, Part 2 = the aircraft constants + the engine
extension (both in the project folder). Replaces the basic Breguet-style `cruise_fuel` (constant L/D) with a model that
knows about Mach number, altitude (pressure), aircraft mass and Reynolds number.

THEORY
    In cruise thrust = drag and lift = weight, so the fuel burned per unit distance flown THROUGH THE AIR is   (Eq. 1)

        dm_f/dS = m g / ( (eta_o L/D) * LCV )          LCV = 43e6 J/kg

    (eta_o L/D) = engine overall efficiency x lift-to-drag ratio. Direct recipe (Part 2, Appendix A, Eqs. A-1..A-12,
    with M_o = psi4); given mass m, static pressure p, Mach M and temperature T:

        C_L  = m g / (0.5 gamma p M^2 S_ref)                          (5)
        Re   = sqrt(S_ref) * rho * V / mu ,  rho = p/(R T), V = M sqrt(gamma R T), mu = Sutherland          (3), (25)
        C_F  = a / Re**b ,   a = 0.0269, b = 0.14                                                            (7)
        r    = M / psi4
        (eta_o L/D)_B = f1(r) * psi1 * C_F**(-(1+tau)/2)              best value at this Mach                (A-10)
        (C_L)_B       = f2(r) * psi2 * C_F**((1-tau)/2)               lift coefficient where that occurs     (A-11)
        eta_o L/D     = (eta_o L/D)_B * [ 1 + A/2 (C_L/(C_L)_B - 1)^2 + B/6 (C_L/(C_L)_B - 1)^3 ]            (A-4)
    f1: A-2 (r < 0.99) / A-3 (0.99 <= r < 1.08);  f2: A-9;  A, B: A-5..A-7;  all valid for 0.80 < r < 1.08.

    ENGINE SPLIT (Part 2, section 11) -- needed for thrust / fuel flow, i.e. the later NOx and nvPM models:
        (eta_o)_B = eta1 * M**eta2                                                                           (35)
        eta_o/(eta_o)_B = 1 - 0.53 (1 - 0.84 M^2) (xi - 1)^2 + 0.25 (xi - 1)^3 ,  xi = C_L/(C_L)_B          (91)
        L/D = (eta_o L/D)/eta_o ;   F_n = m g/(L/D) (Eq. 95) ;   fuel flow = F_n V / (eta_o LCV)   (Eq. 2)

AIRCRAFT CONSTANTS (Part 2, Table 2, A21N = A321neo; engine in the paper: CFM LEAP-1A32, BPR 10.5):
    eta2 0.369, psi0 8.584, tau 0.197, psi1 0.152, psi2 8.04, psi3 0.468, psi4 0.753, psi5 6.29e7, psi6 0.835,
    eta1 0.360;  Sref 122.4 m2, span 35.27 m, MTOM 93,500 kg.
    Even though our engine is the PW1100G, and they use a LEAP engine, we assume similar performance for the same aircraft
    (BPR ~12.5): eta1/eta2 are engine-specific (eta2 ~ 0.70 (1 - 0.045 BPR), Eq. 36) --
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

LCV = 43.0e6        # J/kg, lower calorific value of kerosene                         (Part 2, Eq. 1 and nomenclature)
G0 = 9.80665        # m/s2                                                            (nomenclature)
R_AIR = 287.05      # J/(kg K), gas constant of air                                   (nomenclature)
GAMMA = 1.4         # ratio of specific heats of air                                  (nomenclature)
SKIN_A, SKIN_B = 0.0269, 0.14       # constants of the skin-friction law              (Eq. 7)
P_TROPOPAUSE = 22632.0              # Pa, ISA tropopause pressure
T_TROPOPAUSE = 216.65               # K, ISA stratosphere temperature
R_VALID = (0.80, 1.08)              # range of M/M_o in which the fits f1, f2, A, B are valid (A-2, A-3, A-9)


@dataclass
class PSAircraft:
    """Aircraft + engine constants (defaults: Part 2, Tables 1 and 2, A21N)."""
    name: str = "A321neo"
    s_ref: float = 122.4       # m2   reference wing area                                  (Table 1)
    span: float = 35.27        # m                                                         (Table 1)
    mtom: float = 93500.0      # kg                                                        (Table 1)
    bpr: float = 10.5          # nominal bypass ratio of the engine in Table 1
    weight_variant: float = 52
    lambda_w_deg: float = 25
    M_mo: float = 0.82
    fl_mo: float = 391
    eta2: float = 0.369        # exponent in (eta_o)_B = eta1 M**eta2                       (Eq. 35, 36; Table 2)
    psi0: float = 8.584
    tau: float = 0.197         # Oswald-factor exponent                                    (Eq. 8, 13)
    psi1: float = 0.152        # (eta_o L/D)_o * C_F**((1+tau)/2)                          (Eq. 9)
    psi2: float = 8.04         # (C_L)_o / C_F**((1-tau)/2)                                (Eq. 10)
    psi3: float = 0.468        # (L/D)_o * C_F**((1+tau)/2)                                (Eq. 11)
    psi4: float = 0.753        # optimum Mach number M_o                                   (Eq. 12)
    psi5: float = 6.29e7
    psi6: float = 0.835
    eta1: float = 0.360        # max overall efficiency (eta_o)_B = eta1 * M**eta2         (Eq. 35, 89)


# Part 2, Table 1 (geometry) and Table 2 (constants) for two other types, as sanity-check cases
_TABLE = {
    "A21N": {},    # defaults above
    "A20N": dict(name="A320neo", bpr=12.2, weight_variant=54, mtom=79000.0, span=35.10, fl_mo=410, eta2=0.316,
                 psi0=7.978, tau=0.189, psi1=0.175, psi2=8.00, psi3=0.502, psi4=0.753, psi5=6.29e7, psi6=0.705,
                 eta1=0.382),
    "A320": dict(name="A320-200", bpr=5.9, weight_variant=0, mtom=73500.0, span=34.10, fl_mo=410, eta2=0.514,
                 psi0=7.846, tau=0.162, psi1=0.156, psi2=8.05, psi3=0.513, psi4=0.753, psi5=6.29e7, psi6=0.656,
                 eta1=0.351),
}


def load_ps_params(icao: str = "A21N") -> PSAircraft:
    """Constants for a type from Part 2, Tables 1-2 (A21N default; A20N and A320 as sanity-check cases)."""
    return PSAircraft(**_TABLE[icao])


# ---------------------------------------------------------------------------------------------- atmosphere
def isa_temperature(p_pa):
    """
    ISA temperature (K) at static pressure p (Pa): T = 288.15 (p/101325)^(L R/g) in the troposphere (L = 6.5 K/km,
    exponent 0.190263), constant 216.65 K above the tropopause (226.32 hPa). Standard atmosphere, not from the paper.
    Use the measured/forecast temperature (e.g. SimBrief OAT) instead when you have it.
    """
    return np.maximum(288.15 * (np.asarray(p_pa, dtype=float) / 101325.0) ** 0.190263, T_TROPOPAUSE)


def viscosity(T):
    """Dynamic viscosity (Pa s) from Sutherland's law (Part 1, Eq. 25)."""
    return (1.458e-6 * T**1.5) / (T + 110.4)


def reynolds_ac(p_pa, mach, T, s_ref):
    """
    Aircraft Reynolds number (Eq. 3):  Re = sqrt(S_ref) * (gamma p / (mu a)) * M  with a = sqrt(gamma R T).
    (Identical to sqrt(S_ref) rho V / mu.)
    """
    a = np.sqrt(GAMMA * R_AIR * T)
    return np.sqrt(s_ref) * GAMMA * p_pa * mach / (viscosity(T) * a)


def skin_friction_ac(re):
    """Mean skin-friction coefficient C_F = a / Re**b, a = 0.0269, b = 0.14 (Eq. 7). Fit valid for Re ~ 3e7-3e8."""
    return SKIN_A / re**SKIN_B


# ---------------------------------------------------------------------------------------------- universal functions
def _check_ratio(r):
    r = np.asarray(r, dtype=float)
    if np.any(r < R_VALID[0]) or np.any(r > R_VALID[1]):
        warnings.warn(f"M/M_o = {r} is outside {R_VALID}: the Poll-Schumann fits are not valid there", stacklevel=3)


def f1(m_ratio):
    """
    f1 = (eta_o L/D)_B / (eta_o L/D)_o as a function of r = M/M_o.
    Eq. A-2 for 0.80 < r < 0.99:  1 - 6.00 x^2 - 15.0 x^3
    Eq. A-3 for 0.99 <= r < 1.08: 1 - 5.8965 x^2 + 0.36024 x^3 - 31.684 x^4 - 53313 x^5      (x = r - 1)
    """
    r = np.asarray(m_ratio, dtype=float)
    _check_ratio(r)
    x = r - 1.0
    low = 1.0 - 6.00 * x**2 - 15.0 * x**3
    high = 1.0 - 5.8965 * x**2 + 0.36024 * x**3 - 31.684 * x**4 - 53313.0 * x**5
    return np.where(r < 0.99, low, high)


def f2(m_ratio):
    """f2 = (C_L)_B / (C_L)_o (Eq. A-9), x = r - 0.80:  1.05 - 14.80 x^3 + 116.75 x^4 - 370 x^5, valid 0.80 < r < 1.08."""
    r = np.asarray(m_ratio, dtype=float)
    _check_ratio(r)
    x = r - 0.80
    return 1.05 - 14.80 * x**3 + 116.75 * x**4 - 370.0 * x**5


def coeffs_AB(m_ratio):
    """A, B of Eq. A-4: A = B = -2.6 for r < 0.975 (Eq. A-5), else A = -2.6 + 120 (r-0.975)^2, B = -2.6 + 270 (r-0.975)^2 (A-6, A-7)."""
    r = np.asarray(m_ratio, dtype=float)
    d2 = (r - 0.975) ** 2
    A = np.where(r < 0.975, -2.6, -2.6 + 120.0 * d2)
    B = np.where(r < 0.975, -2.6, -2.6 + 270.0 * d2)
    return A, B


# ---------------------------------------------------------------------------------------------- the model
def lift_coefficient(mass_kg, p_pa, mach, s_ref):
    """C_L = m g / ((gamma/2) p M^2 S_ref)   (Eq. 5)."""
    return mass_kg * G0 / (0.5 * GAMMA * p_pa * mach**2 * s_ref)


def performance_state(mass_kg, p_pa, mach, T, ac: PSAircraft) -> dict:
    """
    Everything the model gives at one flight condition (so each quantity is computed once, in this order):
      Re (Eq. 3) -> C_F (Eq. 7) -> r = M/M_o with M_o = psi4 (A-12) -> C_L (Eq. 5)
      (eta_o L/D)_B = f1 psi1 C_F^(-(1+tau)/2)   (A-10);   (C_L)_B = f2 psi2 C_F^((1-tau)/2)   (A-11)
      xi = C_L/(C_L)_B ;  eta_o L/D = (eta_o L/D)_B [1 + A/2 (xi-1)^2 + B/6 (xi-1)^3]   (A-1, A-4)
      eta_o = eta1 M^eta2 [1 - 0.53 (1-0.84 M^2)(xi-1)^2 + 0.25 (xi-1)^3]               (35, 91)
      L/D = (eta_o L/D)/eta_o ;  F_n = m g/(L/D)  (95) ;  dm_f/dS = m g/((eta_o L/D) LCV)  (1) ;  fuel flow = dm_f/dS V
    """
    re = reynolds_ac(p_pa, mach, T, ac.s_ref)
    cf = skin_friction_ac(re)
    r = mach / ac.psi4
    cl = lift_coefficient(mass_kg, p_pa, mach, ac.s_ref)
    eta_ld_best = f1(r) * ac.psi1 * cf ** (-(1.0 + ac.tau) / 2.0)
    cl_best = f2(r) * ac.psi2 * cf ** ((1.0 - ac.tau) / 2.0)
    xi = cl / cl_best
    A, B = coeffs_AB(r)
    eta_ld = eta_ld_best * (1.0 + A / 2.0 * (xi - 1.0) ** 2 + B / 6.0 * (xi - 1.0) ** 3)
    eta_o = ac.eta1 * mach**ac.eta2 * (1.0 - 0.53 * (1.0 - 0.84 * mach**2) * (xi - 1.0) ** 2 + 0.25 * (xi - 1.0) ** 3)
    ld = eta_ld / eta_o
    tas = mach * np.sqrt(GAMMA * R_AIR * T)
    fuel_per_m = mass_kg * G0 / (eta_ld * LCV)
    return dict(Re=re, C_F=cf, r=r, C_L=cl, C_L_best=cl_best, xi=xi, eta_L_D_best=eta_ld_best, eta_L_D=eta_ld,
                eta_o=eta_o, L_D=ld, thrust_N=mass_kg * G0 / ld, tas_ms=tas, fuel_per_m=fuel_per_m,
                fuel_flow_kg_s=fuel_per_m * tas)


def eta_L_over_D(mass_kg, p_pa, mach, T, ac: PSAircraft):
    """The range parameter (eta_o L/D) (Eqs. A-1, A-4, A-10, A-11, A-12). Warns if M/M_o leaves 0.80-1.08."""
    return performance_state(mass_kg, p_pa, mach, T, ac)["eta_L_D"]


def fuel_per_air_distance(mass_kg, p_pa, mach, T, ac: PSAircraft):
    """dm_f/dS in kg per metre flown through the air:  m g / ((eta_o L/D) LCV)   (Eq. 1)."""
    return performance_state(mass_kg, p_pa, mach, T, ac)["fuel_per_m"]


def fuel_flow(mass_kg, p_pa, mach, T, ac: PSAircraft):
    """Fuel mass flow (kg/s, whole aircraft) = dm_f/dS * V, V = M sqrt(gamma R T)  (Eq. 1; same as F_n V/(eta_o LCV), Eq. 2)."""
    return performance_state(mass_kg, p_pa, mach, T, ac)["fuel_flow_kg_s"]


def eta_overall(mass_kg, p_pa, mach, T, ac: PSAircraft):
    """Engine overall efficiency: (eta_o)_B = eta1 M^eta2 (Eq. 35) times the thrust-dependent factor (Eq. 91)."""
    return performance_state(mass_kg, p_pa, mach, T, ac)["eta_o"]


def lift_to_drag(mass_kg, p_pa, mach, T, ac: PSAircraft):
    """L/D = (eta_o L/D) / eta_o   (definition, Eq. 2; the paper's equivalent form is Eq. 94)."""
    return performance_state(mass_kg, p_pa, mach, T, ac)["L_D"]


def thrust(mass_kg, p_pa, mach, T, ac: PSAircraft):
    """Total net thrust of all engines F_n = m g / (L/D)   (Eq. 95), in N. Input of the engine model later."""
    return performance_state(mass_kg, p_pa, mach, T, ac)["thrust_N"]


def cruise_fuel_along_profile(profile: dict, mass_start_kg: float, ac: PSAircraft, n_sub: int = 10) -> dict:
    """
    Integrate the cruise fuel burn along a route profile (see route_profile.py). `profile` holds equal-length arrays
        duration_s, p_pa, mach, T_K     (one entry per segment)
    Each segment is split into `n_sub` steps; in each step the CURRENT mass is used and then reduced by the fuel burned
    (explicit Euler, fuel = fuel flow * dt, Eq. 1). Returns the totals (fuel_kg, time_s, air_distance_m) and per-segment
    arrays (mass at segment start/end, mean fuel flow, eta_o L/D, L/D, eta_o, thrust, Mach) for the later NOx/nvPM models.
    """
    dur, p, mach, T = (np.asarray(profile[k], dtype=float) for k in ("duration_s", "p_pa", "mach", "T_K"))
    n = len(dur)
    keys = ("eta_L_D", "L_D", "eta_o", "thrust_N", "fuel_flow_kg_s")
    out = {k: np.zeros(n) for k in keys}
    m_start, m_end, air_dist = np.zeros(n), np.zeros(n), 0.0
    m = float(mass_start_kg)
    for i in range(n):
        m_start[i] = m
        dt = dur[i] / n_sub
        acc = {k: 0.0 for k in keys}
        for _ in range(n_sub):
            st = performance_state(m, p[i], mach[i], T[i], ac)
            m -= st["fuel_flow_kg_s"] * dt
            air_dist += st["tas_ms"] * dt
            for k in keys:
                acc[k] += st[k] / n_sub
        for k in keys:
            out[k][i] = acc[k]
        m_end[i] = m
    out.update(mass_start_kg=m_start, mass_end_kg=m_end, fuel_kg=float(mass_start_kg - m), time_s=float(dur.sum()),
               air_distance_m=air_dist)
    return out



if __name__ == "__main__":
    # check case from the docstring: A321neo, 70 t, 23,842 Pa, M 0.78, 216.65 K
    st = performance_state(70000.0, 23842.0, 0.78, 216.65, PSAircraft())
    for k, v in st.items():
        print(f"{k:15s} {float(v):.5g}")
