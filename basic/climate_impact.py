"""
climate_impact.py
-----------------
Climate impact of the airline's CO2 and NOx using the factors of Lee et al. (2021),
Atmos. Environ. 244, 117834 ("Lee factors", basic method for Set 4).

Two outputs:
  1. CO2-equivalent emissions via GWP (Lee et al. Table 5)       -> the required "tCO2 eq" result
  2. NOx radiative / effective radiative forcing per component    -> mW m-2 (Lee et al. Tables 2 & 3)
"""

from __future__ import annotations

M_N = 14.007
M_NO2 = 46.006
N_PER_NO2 = M_N / M_NO2          # kg N per kg NO2

# GWP of aviation net NOx (short-term O3 + CH4 + long-term O3 + SWV), CO2-equivalent kg per kg N
# Lee et al. (2021) Table 5, 2018 emissions (CO2 = 1 by definition).
GWP_NOX_PER_KG_N = {20: 619.0, 50: 205.0, 100: 114.0}

# Sensitivities per unit NOx emission, mW m-2 (Tg N yr-1)-1 (Table 2 = ERF, Table 3 = RF)
NOX_ERF_SENS = {"short_term_O3": 34.4, "long_term_O3": -9.3, "CH4": -18.7,
                "stratospheric_H2O": -2.8, "net_NOx": 5.5}
NOX_RF_SENS = {"short_term_O3": 25.1, "long_term_O3": -7.9, "CH4": -15.8,
               "stratospheric_H2O": -2.4, "net_NOx": 1.0}


def nox_as_nitrogen(nox_kg_no2: float) -> float:
    """Convert NOx mass expressed as NO2 (kg) to nitrogen mass (kg N)."""
    return nox_kg_no2 * N_PER_NO2


def co2_equivalent(co2_kg: float, nox_kg_no2: float, horizon: int = 100) -> dict:
    """
    CO2-equivalent emissions (tonnes CO2e) of one year of operations, GWP_H metric.

        CO2e_NOx = GWP_NOx(H) * m_N          (m_N = NOx expressed as nitrogen)
        CO2e_CO2 = m_CO2                      (GWP of CO2 = 1)

    horizon : 20, 50 or 100 years (Lee et al. Table 5). GWP100 is the usual choice.
    Contrails and water vapour / soot / SO2 are not included here (contrails are Set 3).
    """
    if horizon not in GWP_NOX_PER_KG_N:
        raise ValueError(f"horizon must be one of {sorted(GWP_NOX_PER_KG_N)}")
    n_kg = nox_as_nitrogen(nox_kg_no2)
    co2e_nox = GWP_NOX_PER_KG_N[horizon] * n_kg
    return {
        "CO2": co2_kg / 1e3,
        "NOx": co2e_nox / 1e3,
        "total": (co2_kg + co2e_nox) / 1e3,
    }


def nox_forcing(nox_kg_no2: float, kind: str = "ERF") -> dict:
    """
    NOx forcing in mW m-2 for the airline, scaling Lee et al.'s per-emission sensitivities:

        F_i = s_i [mW m-2 (Tg N yr-1)-1] * (annual N emission in Tg N yr-1)

    kind : "ERF" (Table 2, preferred) or "RF" (Table 3).
    Returned per component plus "net_NOx" (the net NOx sensitivity is NOT the plain sum of the
    rounded components, so it is taken from the paper).
    Steady annual emission of the airline, near-linear response assumed.
    """
    sens = NOX_ERF_SENS if kind.upper() == "ERF" else NOX_RF_SENS
    n_tg = nox_as_nitrogen(nox_kg_no2) / 1e9           # kg -> Tg
    return {k: s * n_tg for k, s in sens.items()}


def aggregate_co2e(co2_kg: float, nox_kg_no2: float, contrail_co2e_t: float, horizon: int = 100) -> dict:
    """
    Total climate impact in tonnes CO2-eq: CO2 + NOx (GWP, Lee et al. Table 5) + contrails (EF-based GWP100,
    contrail_forcing.ef_to_co2e). Contrails can be NEGATIVE (net cooling); keep the sign.

    Returns {"CO2", "NOx", "contrails", "total"} in tCO2e. Slide's example (different airline):
    262 kt + 48.6 kt - 0.91 kt = 310 kt CO2e.  Feeds monetize_impacts.co2e_to_usd.
    """
    ce = co2_equivalent(co2_kg, nox_kg_no2, horizon)
    return {"CO2": ce["CO2"], "NOx": ce["NOx"], "contrails": contrail_co2e_t,
            "total": ce["CO2"] + ce["NOx"] + contrail_co2e_t}
