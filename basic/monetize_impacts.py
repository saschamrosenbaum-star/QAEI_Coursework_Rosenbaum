"""
monetize_impacts.py
-------------------
Convert health and climate impacts to money (Tutorial 4).

  Health : deaths x value of a statistical life (VSL)       -> deaths_to_usd, calc_us_vsl, adjust_vsl
  Climate: tonnes CO2-eq x social cost of carbon (SCC)      -> co2e_to_usd
Everything is returned in USD of a stated year
"""

from __future__ import annotations

VSL_US_2006 = 7.4e6        # USD(2006), US EPA (the slide notes it is really a Weibull distribution)
INCOME_ELASTICITY_US = 0.7  # epsilon_1, US-specific, US EPA
FRED_G_D = {2006: (54993.5, 84.069), 2024: (68788.5, 125.581)}
# Tutorial-4 slide ratios (the coursework values): G_US,2024/G_US,2006 = 1.86, D_2024/D_2006 = 1.49 -> ~17.0 M USD2024.
SLIDE_G_RATIO = 1.86
SLIDE_D_RATIO = 1.49
SCC_USD2024 = 226.0        # USD(2024) per tonne CO2 (US EPA 2023: 190 USD2020 / 226 USD2024)


def calc_us_vsl(year: int, g_us_y: float | None = None, g_us_2006: float | None = None,
                d_y: float | None = None, d_2006: float | None = None,
                vsl_2006: float = VSL_US_2006, eps: float = INCOME_ELASTICITY_US) -> float:
    """
    US VSL in USD of `year`:

        V_US,y = V_US,2006 * ( G_US,y / G_US,2006 )**eps * ( D_y / D_2006 )

    G : REAL US GDP per capita (FRED);  D : GDP implicit price deflator (FRED);  eps ~ 0.7.
    The first factor lets the value of life grow with income, the second inflates USD2006 to USD(year).
    Pass the FRED numbers in (or put a small table {year: (G, D)} in this module) -- no network access here.
    Slide check for 2024: D ratio 1.49, G ratio 1.86 -> 17.0-17.1 million USD2024.
    """
    if None in (g_us_y, g_us_2006, d_y, d_2006):
        raise ValueError("calc_us_vsl needs g_us_y, g_us_2006, d_y and d_2006 (FRED values)")
    us_vsl = vsl_2006 * ((g_us_y / g_us_2006) ** eps) * d_y / d_2006
    return us_vsl


def us_vsl_from_fred(year: int = 2024) -> float:
    """US VSL in USD(year) from the FRED table above (year 2006 or 2024). 2024 -> ~12.9 million USD2024. Not used but for future consideration"""
    g06, d06 = FRED_G_D[2006]
    g, d = FRED_G_D[year]
    return calc_us_vsl(year, g, g06, d, d06)


def us_vsl_slide() -> float:
    """US VSL in USD2024 using the slide's ratios (G 1.86, D 1.49): 7.4e6 * 1.86**0.7 * 1.49 = ~17.0 million."""
    return calc_us_vsl(2024, SLIDE_G_RATIO, 1.0, SLIDE_D_RATIO, 1.0)


def adjust_vsl(vsl_us: float, income_ratio: float, eps_ratio: float) -> float:
    """
    Translate the US VSL to another country C:   V_C,y = V_US,y * R_y ** eps_2

    income_ratio : R_y = income per capita of C / income per capita of the US in year y (World Bank)
    eps_ratio    : eps_2, the income-elasticity ratio (no single source -- justify your choice, try a range).
    Not needed if you value every death worldwide with the US VSL (the slide's 'putting it together' does this);
    needed if you split deaths by country (we only have a global total, so this is an uncertainty test).
    """
    vsl_adj = vsl_us * income_ratio ** eps_ratio
    return vsl_adj


def deaths_to_usd(deaths: float, vsl_usd: float) -> float:
    """Monetised mortality = deaths x VSL (USD). Slide: (4.5 + 6.8) deaths x 17.1e6 = 193 million USD2024."""
    usd = deaths * vsl_usd
    return usd


def co2e_to_usd(tonnes_co2e: float, scc_usd_per_t: float = SCC_USD2024) -> float:
    """
    Monetised climate impact = tonnes CO2e x SCC (USD, same price year as the SCC).
    Negative tonnes (net-cooling contrails) give a negative cost (a benefit): keep the sign.
    Slide check: 226 x (262 + 48.6 - 0.91) kt = ~70 million USD2024  (CO2 + NOx + contrails; note kt -> t).
    """
    return tonnes_co2e * scc_usd_per_t


def cost_per_ask(total_cost_usd: float, seats: float, distance_km: float, flights_per_year: float,
                 usd_per_unit: float = 1.0) -> float:
    """
    Environmental cost per available seat-km (ASK = seats x km flown), the headline number of the tutorial:
        cost / ( seats * distance_km * flights_per_year ) / usd_per_unit      (e.g. usd_per_unit = USD per GBP)
    Also report the % of the total from climate (CO2 + NOx + contrails) vs air quality (ozone + PM2.5).
    """
    ask_per_year = seats * distance_km * flights_per_year
    return total_cost_usd / ask_per_year / usd_per_unit      # per ASK, in the target currency


def fuel_cost_usd(annual_fuel_kg: float, usd_per_kg: float, price_factor: float = 1.0) -> float:
    """
    Annual fuel bill (USD) = fuel burned x price per kg x price_factor.
    'SAF costs twice as much' -> price_factor = 2: the SAF bill is double the conventional bill for the SAME mass of
    fuel, so the EXTRA cost of switching equals the whole conventional bill.
    """
    return annual_fuel_kg * usd_per_kg * price_factor


def saf_cost_benefit(bau: dict, saf: dict, fuel_bau: dict, fuel_saf: dict,
                     seats: float, flights_per_year: float) -> dict:
    """
    Compare the two scenarios

        environmental benefit = cost_total_USD(bau) - cost_total_USD(saf)        (also split climate / air quality)
        extra fuel cost       = fuel bill(saf) - fuel bill(bau)
        net benefit           = environmental benefit - extra fuel cost           (> 0 favors SAF)
    """
    env_benefit = bau["cost_total_USD"] - saf["cost_total_USD"]
    extra_fuel = fuel_saf["fuel_cost_USD"] - fuel_bau["fuel_cost_USD"]
    ask = seats * bau["distance_km"] * flights_per_year          # same route, same flights in both scenarios
    co2e_avoided = bau["climate_CO2eq_total_incl_contrails_t"] - saf["climate_CO2eq_total_incl_contrails_t"]
    return {
        "env_benefit_total_USD": env_benefit,
        "env_benefit_climate_USD": bau["cost_climate_USD"] - saf["cost_climate_USD"],
        "env_benefit_air_quality_USD": bau["cost_air_quality_USD"] - saf["cost_air_quality_USD"],
        "deaths_avoided_per_year": bau["mortalities_total_per_year"] - saf["mortalities_total_per_year"],
        "co2e_avoided_t": co2e_avoided,
        "extra_fuel_cost_USD": extra_fuel,
        "net_benefit_USD": env_benefit - extra_fuel,
        "net_benefit_per_ASK_USD": (env_benefit - extra_fuel) / ask,
        "BAU_env_cost_per_ASK_USD": bau["cost_total_USD"] / ask,
        "SAF_env_cost_per_ASK_USD": saf["cost_total_USD"] / ask,
        "BAU_env_plus_fuel_per_ASK_USD": (bau["cost_total_USD"] + fuel_bau["fuel_cost_USD"]) / ask,
        "SAF_env_plus_fuel_per_ASK_USD": (saf["cost_total_USD"] + fuel_saf["fuel_cost_USD"]) / ask,
        "extra_fuel_cost_per_tCO2e_avoided_USD": extra_fuel / co2e_avoided if co2e_avoided else float("nan"),
        "break_even_fuel_price_factor": 1 + env_benefit / fuel_bau["fuel_cost_USD"],   # SAF price multiple where net = 0
    }
