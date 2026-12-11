"""
main.py
-------
Entry point:  python3 main.py path/to/data

Defines the flight/aircraft parameters and calls each module in turn.
Change the parameters in `FlightConfig` (or build another config) to analyse
a different airline/route.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from lto_fuel_emissions import calc_LTO
from cruise_mission import cruise_mission
from cruise_fuel import cruise_fuel
from process_atmos import (calc_burden_from_mass, calc_column_from_mass, MOLEC_CM2_PER_DU,
                           load_population, calc_exposure_O3, calc_exposure_PM)
from run_ctm import calc_scale_factor
from contrail_forcing import annual_contrail_ef, ef_to_co2e, contrail_gwp100, flight_fractions
from climate_impact import co2_equivalent, nox_forcing, nox_as_nitrogen, aggregate_co2e
from health_impact import pm25_to_morts, o3_to_morts
from monetize_impacts import us_vsl_from_fred, us_vsl_slide, fuel_cost_usd, saf_cost_benefit, deaths_to_usd, co2e_to_usd, cost_per_ask, SCC_USD2024
from cruise_emissions import (cruise_emissions_bulk, NOx_EI, nvPM_EI,
                              FSC_CONVENTIONAL)


@dataclass
class FlightConfig:
    # --- Airline / route (legacy example: A321neo, Heathrow-Boston) ---
    name: str = "ATLANTIC"                     
    aircraft: str = "Airbus A321neo"
    engine: str = "Pratt & Whitney PW1100G"
    n_engines: int = 2
    origin: tuple = (51.4700, -0.4543)          # (lat, lon) LHR
    destination: tuple = (42.3656, -71.0096)    # (lat, lon) BOS
    flights_per_year: int = 2 * 365             # one round trip per day
    load_factor: float = 0.85
    seats: float = 206 
    valuation_year: int = 2024                   # price year of the VSL and SCC
    vsl_source: str = "slide"                    # slide value
    usd_per_gbp: float = 1.28                    # assumed exchange rate (approx. 2024 average) -- state it in the report
    

    # --- Performance ---
    mach: float = 0.78
    wingspan: float = 35.8 #meters
    L_over_D: float = 20                      
    mass_initial_kg: float = 82000.0            # start-of-cruise mass (kg)
    m_OEW_kg: float = 50100.0                   # operating empty weight (kg)
    cruise_T_K: float = 216.65                  #ISA value
    cruise_p_Pa: float = 23842.0

    # --- EEDB data from data card (4 certification points: 7, 30, 85, 100 % thrust) ---
    eedb: dict = field(default_factory=lambda: {
        "fuel_flow_kg_s": [0.099,0.279,0.839,1.023],   # per engine
        "ei_nox_g_kg": [5.74, 10.79, 22.01, 28.88],
        "ei_nvpm_mass_mg_kg": [2.7, 0.4, 31.4, 37.7],
        "ei_nvpm_num_per_kg": [3.25e14, 4.07e13, 4.01e14, 3.12e14],
    })

    # --- Pre-computed GEOS-Chem output (inside <data_dir>/GC_Output) ---
    ctm_case_file: str = "atlantic_data_v2.npz"   # perturbed run (28.1 Gg NOx on the route)
    ctm_base_file: str = "base_data_v2.npz"       # baseline run (no airline)
    population_file: str = "Population_2015_c48.nc"

    # --- Fuel scenario knobs (the defaults are business as usual; SAF only changes these, see saf_config) ---
    scenario: str = "BAU"              # label only (cfg.name stays ATLANTIC: it is used to find the contrail data files)
    fsc: float = FSC_CONVENTIONAL      # fuel sulphur content (kg/kg); 0 for sulphur-free SAF
    nox_factor: float = 1.0            # multiplies the cruise NOx EI           (SAF: 0.95)
    nvpm_factor: float = 1.0           # multiplies the nvPM number EI          (SAF: 0.50)
    fuel_price_factor: float = 1.0     # price relative to conventional jet fuel (SAF: 2.0)
    jet_fuel_usd_per_kg: float = 1152.88e-3    #  IATA analysis, 2026 EUROPE + CIS originally in $/tonne  https://www.iata.org/en/publications/economics/fuel-monitor/


def run_emissions(cfg: FlightConfig) -> dict:
    """Emissions block: LTO + cruise -> annual fuel burn, CO2, NOx, nvPM."""
    # 1) Mission geometry
    distance_km, time_s = cruise_mission(cfg.origin, cfg.destination, cfg.mach, cfg.cruise_T_K)

    # 2) Cruise fuel
    fuel_cruise_kg = cruise_fuel(cfg.L_over_D, distance_km, cfg.mass_initial_kg,
                                 cfg.m_OEW_kg)

    # 3) Mean cruise fuel flow PER ENGINE, then NOx / nvPM EIs via BFFM2
    ff = fuel_cruise_kg / time_s / cfg.n_engines
    ff_ref_vec = cfg.eedb["fuel_flow_kg_s"]
    ei_nox = NOx_EI(cfg.eedb["ei_nox_g_kg"], cfg.mach, cfg.cruise_T_K,
                    cfg.cruise_p_Pa, ff, ff_ref_vec=ff_ref_vec) * cfg.nox_factor
    # nvPM number EI (#/kg): BFFM2 interpolation of the EEDB number EI, no altitude correction
    ei_nvpm_num = nvPM_EI(cfg.eedb["ei_nvpm_num_per_kg"], cfg.mach, cfg.cruise_T_K,
                          cfg.cruise_p_Pa, ff, ff_ref_vec, method="BFFM2") * cfg.nvpm_factor

    # 4) Bulk species (CO2, H2O, SOx) straight from fuel burn
    bulk = cruise_emissions_bulk(fuel_cruise_kg, fsc=cfg.fsc)

    # 5) LTO (optional - only cruise is required by the coursework)
    # fuel_lto, nox_lto_kg = nox_lto(cfg.eedb["ei_nox_g_kg"], cfg.eedb["fuel_flow_kg_s"],
    #                                n_engines=cfg.n_engines)

    # 6) Scale to annual totals
    n = cfg.flights_per_year
    return {
        "distance_km": distance_km,
        "flight_time_s": time_s,
        "flight_time_hrs": time_s / 3600,
        "fuel_cruise_kg_per_flight": fuel_cruise_kg,
        "annual_fuel_kg": fuel_cruise_kg * n,
        "annual_CO2_kg": bulk["CO2"] * n,
        "annual_H2O_kg": bulk["H2O"] * n,
        "annual_SO2_kg": bulk["SO2"] * n,
        "cruise_EI_NOx_g_per_kg": ei_nox,
        "annual_NOx_kg": fuel_cruise_kg * ei_nox / 1000.0 * n,
        "cruise_EI_nvPM_num_per_kg": ei_nvpm_num,
        "annual_nvPM_number": fuel_cruise_kg * ei_nvpm_num * n,
    }




def run_composition(cfg: FlightConfig, data_dir: Path, annual_nox_kg: float) -> dict:
    """Ozone burden, column and population-weighted surface exposure: perturbed - baseline, scaled linearly."""
    gc = Path(data_dir) / "GC_Output"
    scale = calc_scale_factor(annual_nox_kg)
    with np.load(gc / cfg.ctm_case_file) as case, np.load(gc / cfg.ctm_base_file) as base:
        o3_case, o3_base = case["mean_global_O3"], base["mean_global_O3"]
        area = base["cs_area"]                                   # m2, [face, y, x]

        # Burden (kg): perturbed - baseline, then linear scaling to the airline
        burden_base = calc_burden_from_mass(o3_base)
        d_burden_sim = calc_burden_from_mass(o3_case) - burden_base

        # Column (DU): scaled change, area-weighted global mean and maximum
        d_col_DU = scale * (calc_column_from_mass(o3_case, area)
                            - calc_column_from_mass(o3_base, area)) / MOLEC_CM2_PER_DU
        base_col_DU = calc_column_from_mass(o3_base, area) / MOLEC_CM2_PER_DU

        # Population-weighted exposure: scaled change in surface fields
        pop = load_population(gc / cfg.population_file)
        d_sfc_o3 = scale * (case["mean_sfc_O3"].astype(np.float64) - base["mean_sfc_O3"])   # mol/mol
        d_sfc_pm = scale * (case["mean_sfc_PM"].astype(np.float64) - base["mean_sfc_PM"])   # ug/m3

    return {
        "ctm_scale_factor": scale,
        "O3_burden_baseline_Gg": burden_base / 1e6,
        "dO3_burden_simulated_Gg": d_burden_sim / 1e6,
        "dO3_burden_airline_Gg": scale * d_burden_sim / 1e6,
        "dO3_burden_airline_Tg": scale * d_burden_sim / 1e9,
        "O3_column_baseline_mean_DU": float(np.sum(base_col_DU * area) / np.sum(area)),
        "dO3_column_mean_mDU": float(np.sum(d_col_DU * area) / np.sum(area)) * 1e3,
        "dO3_column_max_mDU": float(d_col_DU.max()) * 1e3,
        "dO3_surface_popweighted_pptv": calc_exposure_O3(d_sfc_o3, pop),
        "dPM25_surface_popweighted_ng_m3": calc_exposure_PM(d_sfc_pm, pop),
    }


def run_climate(annual_co2_kg: float, annual_nox_kg: float) -> dict:
    """CO2-eq (GWP100) and NOx forcing from the Lee et al. (2021) factors."""
    ce = co2_equivalent(annual_co2_kg, annual_nox_kg, horizon=100)
    erf = nox_forcing(annual_nox_kg, "ERF")
    rf = nox_forcing(annual_nox_kg, "RF")
    out = {
        "annual_NOx_as_N_kg": nox_as_nitrogen(annual_nox_kg),
        "climate_CO2eq_CO2_t": ce["CO2"],
        "climate_CO2eq_NOx_GWP100_t": ce["NOx"],
        "climate_CO2eq_total_GWP100_t": ce["total"],
    }
    out.update({f"NOx_ERF_{k}_mW_m2": v for k, v in erf.items()})
    out.update({f"NOx_RF_{k}_mW_m2": v for k, v in rf.items()})
    return out


def run_contrails(cfg: FlightConfig, data_dir: Path, annual_co2_kg: float) -> dict:
    """Basic method: supplied pyContrails energy forcing -> annual EF and GWP100 CO2-equivalent."""
    c = annual_contrail_ef(data_dir, cfg.name, cfg.flights_per_year)
    out = {
        "contrail_EF_annual_J": c["annual_ef_J"],
        "contrail_CO2eq_GWP100_t": ef_to_co2e(c["annual_ef_J"]),
        "contrail_GWP100": contrail_gwp100(c["annual_ef_J"], annual_co2_kg),   # per kg of the airline's CO2
    }
    out.update({f"contrail_{k}": v for k, v in flight_fractions(data_dir, cfg.name).items()})
    return out


def run_impact(cfg: FlightConfig, results: dict) -> dict:
    """Mortality (PM2.5, ozone), CO2-eq totals and monetary value (USD2024, plus GBP and per-ASK)."""
    deaths_pm = pm25_to_morts(results["dPM25_surface_popweighted_ng_m3"])
    deaths_o3 = o3_to_morts(results["dO3_surface_popweighted_pptv"])
    vsl = us_vsl_slide()

    co2e = aggregate_co2e(results["annual_CO2_kg"], results["annual_NOx_kg"], results["contrail_CO2eq_GWP100_t"])
    cost = {
        "CO2": co2e_to_usd(co2e["CO2"]),
        "NOx": co2e_to_usd(co2e["NOx"]),
        "contrails": co2e_to_usd(co2e["contrails"]),
        "ozone": deaths_to_usd(deaths_o3, vsl),
        "PM2.5": deaths_to_usd(deaths_pm, vsl),
    }
    climate = cost["CO2"] + cost["NOx"] + cost["contrails"]
    air_quality = cost["ozone"] + cost["PM2.5"]
    total = climate + air_quality
    out = {
        "mortalities_ozone_per_year": deaths_o3,
        "mortalities_PM25_per_year": deaths_pm,
        "mortalities_total_per_year": deaths_o3 + deaths_pm,
        "VSL_USD": vsl,
        "SCC_USD_per_tCO2": SCC_USD2024,
        "climate_CO2eq_total_incl_contrails_t": co2e["total"],
    }
    out.update({f"cost_{k}_USD": v for k, v in cost.items()})
    out.update({
        "cost_climate_USD": climate,
        "cost_air_quality_USD": air_quality,
        "cost_total_USD": total,
        "cost_total_GBP": total / cfg.usd_per_gbp,
        "climate_share_pct": 100 * climate / total,
        "cost_per_ASK_USD": cost_per_ask(total, cfg.seats, results["distance_km"], cfg.flights_per_year),
        "cost_per_ASK_GBP": cost_per_ask(total, cfg.seats, results["distance_km"], cfg.flights_per_year, cfg.usd_per_gbp),
    })
    return out


def run_maps(cfg: FlightConfig, data_dir: Path, results: dict, out_dir: Path) -> None:
    """Coursework maps (cartopy): annual fuel burn per cell, change in surface O3 and PM2.5, scaled to the airline."""
    from maps import fuelburn_map, surface_change_maps
    scale = calc_scale_factor(results["annual_NOx_kg"])
    fuelburn_map(cfg.origin, cfg.destination, results["annual_fuel_kg"], out_dir / "Fuelburn.png")
    surface_change_maps(data_dir, scale, cfg.ctm_case_file, cfg.ctm_base_file, out_dir)

def saf_config(cfg: FlightConfig) -> FlightConfig:
    """
    The SAF scenario = the SAME FlightConfig with a few knobs turned (spec: sulphur-free, 50% fewer particles,
    5% less NOx, twice the price of conventional jet fuel). Everything downstream then runs unchanged.
    """
    return replace(cfg, scenario="SAF", fsc=0.0, nox_factor=0.95, nvpm_factor=0.50, fuel_price_factor=2.0)


def run_scenario(cfg: FlightConfig, data_dir: Path) -> dict:
    """The whole chain for ONE fuel scenario (emissions -> composition -> climate -> contrails -> impact)."""
    results = run_emissions(cfg)                                                      # NOx, nvPM already scaled
    results.update(run_composition(cfg, data_dir, results["annual_NOx_kg"]))          # NOx -> ozone / PM (linear)
    results.update(run_climate(results["annual_CO2_kg"], results["annual_NOx_kg"]))
    results.update(run_contrails(cfg, data_dir, results["annual_CO2_kg"]))            
    results.update(run_impact(cfg, results))
    results.update(run_fuel_cost(cfg, results))
    return results


def run_fuel_cost(cfg: FlightConfig, results: dict) -> dict:
    """Fuel bill of this scenario, and its extra cost relative to buying the same fuel at the conventional price."""
    cost = fuel_cost_usd(results["annual_fuel_kg"], cfg.jet_fuel_usd_per_kg, cfg.fuel_price_factor)
    conventional = fuel_cost_usd(results["annual_fuel_kg"], cfg.jet_fuel_usd_per_kg, 1.0)
    return {"fuel_cost_USD": cost, "fuel_extra_vs_conventional_USD": cost - conventional}


def write_results(results: dict, path: Path) -> None:
    with open(path, "w") as f:
        for k, v in results.items():
            f.write(f"{k}: {v}\n")


def write_summary(results: dict, path: Path) -> None:
    """Condensed results file: only the quantities the coursework asks for, with units."""
    r = results
    rows = [
        ("Annual cruise fuel burn (kg)", r["annual_fuel_kg"]),
        ("Annual CO2 emitted (kg)", r["annual_CO2_kg"]),
        ("Annual NOx emitted (kg, as NO2)", r["annual_NOx_kg"]),
        ("Annual nvPM emitted (number of particles)", r["annual_nvPM_number"]),
        ("Change in global ozone burden (Tg)", r["dO3_burden_airline_Tg"]),
        ("Ozone mortalities worldwide (per year)", r["mortalities_ozone_per_year"]),
        ("PM2.5 mortalities worldwide (per year)", r["mortalities_PM25_per_year"]),
        ("Climate impact of CO2 (tCO2e)", r["climate_CO2eq_CO2_t"]),
        ("Climate impact of NOx (tCO2e, GWP100)", r["climate_CO2eq_NOx_GWP100_t"]),
        ("Climate impact of CO2 + NOx (tCO2e)", r["climate_CO2eq_total_GWP100_t"]),
        ("Climate impact of contrails (tCO2e, GWP100)", r["contrail_CO2eq_GWP100_t"]),
        ("Flights producing a net cooling contrail (%)", r["contrail_cooling_pct"]),
        ("Flights producing a net warming contrail (%)", r["contrail_warming_pct"]),
        ("Monetary value: CO2 (USD)", r["cost_CO2_USD"]),
        ("Monetary value: NOx (USD)", r["cost_NOx_USD"]),
        ("Monetary value: contrails (USD)", r["cost_contrails_USD"]),
        ("Monetary value: climate total (USD)", r["cost_climate_USD"]),
        ("Monetary value: ozone (USD)", r["cost_ozone_USD"]),
        ("Monetary value: PM2.5 (USD)", r["cost_PM2.5_USD"]),
        ("Monetary value: air quality total (USD)", r["cost_air_quality_USD"]),
        ("Monetary value: TOTAL (USD)", r["cost_total_USD"]),
        ("Monetary value: TOTAL (GBP)", r["cost_total_GBP"]),
    ]
    with open(path, "w") as f:
        for label, v in rows:
            f.write(f"{label}: {v:.6g}\n")


def main(data_dir: Path) -> None:
    out_dir = Path(__file__).resolve().parent / "Results_Basic"      
    out_dir.mkdir(exist_ok=True)

    # --- Business as usual (conventional jet fuel) ---
    cfg = FlightConfig()
    bau = run_scenario(cfg, data_dir)
    run_maps(cfg, data_dir, bau, out_dir)                 # coursework maps are for Business as usual (BAU)
    write_results(bau, out_dir / "numerical_detailed.dat")
    write_summary(bau, out_dir / "numerical.dat")

    # --- SAF scenario ---
    cfg_saf = saf_config(cfg)
    saf = run_scenario(cfg_saf, data_dir)
    write_results(saf, out_dir / "numerical_SAF_detailed.dat")
    write_summary(saf, out_dir / "numerical_SAF.dat")

    # --- Cost-benefit: environmental saving vs extra fuel bill ---
    fuel_bau = {"fuel_cost_USD": bau["fuel_cost_USD"]}
    fuel_saf = {"fuel_cost_USD": saf["fuel_cost_USD"]}
    write_results(saf_cost_benefit(bau, saf, fuel_bau, fuel_saf, cfg.seats, cfg.flights_per_year),
                  out_dir / "SAF_cost_benefit.dat")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path, nargs="?", default=Path(__file__).resolve().parent.parent,
                        help="Directory containing GC_Output, ATLANTIC.nc and the contrail data (default: parent folder)")
    main(parser.parse_args().data_dir)
