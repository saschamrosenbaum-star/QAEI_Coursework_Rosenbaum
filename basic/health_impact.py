"""
health_impact.py
----------------
Exposure -> mortality (Tutorial 4). Both routines use the same log-linear concentration-response function:

    RR      = I / I0 = exp(beta * dX)            relative risk for an exposure change dX/incidence and observed incidence
    dMort   = Pop_30+ * I_obs * ( exp(beta * dX) - 1 )        deaths per year

The result is ANNUAL deaths for ANNUAL flights; dX is the population-weighted mean exposure change returned by process_atmos
(calc_exposure_PM -> ng m-3, calc_exposure_O3 -> pptv; already scaled to the airline).

Population: 8.2e9 people x 65 % aged 30+ = 5.3e9 for BOTH pollutants
"""

from __future__ import annotations

import numpy as np

POP_TOTAL = 8.2e9           # world population (slides, ~2024)
FRAC_30PLUS = 0.65          # fraction aged 30+  ->  POP_30PLUS ~ 5.3e9
POP_30PLUS = POP_TOTAL * FRAC_30PLUS

# --- PM2.5 (EPA: +1 % all-cause mortality (30+) per 1 ug m-3) ---
PM_RR_PER_UG_M3 = 1.01
PM_BETA = np.log(PM_RR_PER_UG_M3)            # per ug m-3  (~0.00995)
PM_BASELINE_MORT = 0.007                     # all-cause mortality rate, 30+ (0.7 % per year)

# --- ozone (14 % increase in respiratory mortality per 10 ppbv) ---
O3_RR_PER_10PPBV = 1.14
O3_BETA = np.log(O3_RR_PER_10PPBV) / 10.0    # per ppbv  (~0.0131)
O3_BASELINE_MORT = 490e-6                    # respiratory mortality, ~490 per million per year


def pm25_to_morts(delta_pm_ng_m3: float, population: float = POP_30PLUS,
                  baseline_rate: float = PM_BASELINE_MORT, beta: float = PM_BETA) -> float:
    """
    Annual premature deaths from a population-weighted PM2.5 change.

    delta_pm_ng_m3 : change in exposure, ng m-3 (calc_exposure_PM; convert to ug m-3 = / 1000 before using beta)
    Returns deaths per year.
    """
    delta_ug_m3 = delta_pm_ng_m3 / 1000.0                      # ng m-3 -> ug m-3 (beta is per ug m-3)
    deaths = population * baseline_rate * np.expm1(beta * delta_ug_m3)   # expm1(x) = exp(x) - 1
    return float(deaths)   # per year




def o3_to_morts(delta_o3_pptv: float, population: float = POP_30PLUS,
                baseline_rate: float = O3_BASELINE_MORT, beta: float = O3_BETA) -> float:
    """
    Annual respiratory deaths from a population-weighted surface-ozone change.

    delta_o3_pptv : change in exposure, PPTV from calc_exposure_O3 (convert: 1 ppbv = 1000 pptv; beta is per ppbv)
    """
    delta_ppbv = delta_o3_pptv / 1000.0                        # pptv -> ppbv (beta is per ppbv)
    deaths = population * baseline_rate * np.expm1(beta * delta_ppbv)
    return float(deaths)   # per year
