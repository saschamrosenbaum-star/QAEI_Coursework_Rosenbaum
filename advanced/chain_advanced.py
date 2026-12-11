"""
chain_advanced.py
-----------------
Advanced method, step 4: push the advanced emissions (Poll-Schumann fuel, pyCycle NOx, MEEM nvPM) through the SAME
downstream chain as the basic method (ozone and PM2.5 response -> climate -> contrails -> health -> money), compare
basic vs advanced, and quantify the uncertainty that comes from the advanced methods.

What changes and what does not
------------------------------
  changes   fuel burn (Poll-Schumann on the SimBrief route), cruise NOx (pyCycle P3/T3 + GasTurb correlation),
            cruise nvPM (MEEM). Annual totals use half westbound / half eastbound flights (one round trip a day).
  unchanged the supplied pyContrails energy forcing (it is a fixed input, independent of the fuel), the GEOS-Chem
            perturbation and its linear scaling, the health functions, the valuation. nvPM is an inventory result:
            the monetised PM2.5 comes from the GEOS-Chem run scaled by NOx, so nvPM does not enter the cost.

Eastbound flights: only a westbound plan exists. The eastbound flight is estimated by reversing the sign of the
plan's winds (tailwind = east_wind_factor x the westbound headwind of each leg), same true airspeed, level and start
mass, with the same emission indices per leg.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from main import (FlightConfig, run_emissions, run_composition, run_climate, run_contrails, run_impact,
                  run_fuel_cost)
from cruise_emissions import cruise_emissions_bulk

import aircraft_performance as ap
import engine_nox as en
import meem_nvpm as mm

# ---------------------------------------------------------------------------------------------------------------
# Inputs that carry the advanced methods' uncertainty. Distributions are ASSUMPTIONS (documented in uncertainty.dat),
# chosen from what the cited papers say about their own accuracy where they say something.
# ---------------------------------------------------------------------------------------------------------------
LOG_SIGMA_NOX = 0.10          # GasTurb correlation: 1-sigma 10 % (the NOx fuel-flow method agrees with the full method within 10-20 %)
LOG_SIGMA_NVPM_METHOD = 0.15  # MEEM vs the manufacturers' full method: "mostly within 20-30 %"  -> 1-sigma 15 %
LOG_SIGMA_NVPM_MEAS = 0.13    # EEDB nvPM number certification data, measurement uncertainty up to 11-15 %
PSI1_RANGE = (0.95, 1.05)     # Poll-Schumann efficiency constant, +-5 %
EAST_WIND_RANGE = (0.0, 3.0)  # eastbound tailwind = factor x the plan's westbound headwind per leg (1 = mirrored)
HUMIDITY_RANGE = (0.0, en.HUMIDITY_AUTHORS)      # specific humidity in the NOx correlation (authors fix 0.03)
ENRICHMENT_RANGE = (1.0, 1.2)                    # MEEM enrichment factor, Table 6 of the paper


@dataclass
class Knobs:
    """One value of every uncertain input. The defaults are the central (best-estimate) case."""
    psi1_scale: float = 1.0
    east_wind_factor: float = 1.0
    nox_scale: float = 1.0
    humidity: float = en.HUMIDITY_AUTHORS
    enrichment: float = mm.ENRICHMENT
    nvpm_method_scale: float = 1.0
    nvpm_meas_scale: float = 1.0
    start_mass_kg: float | None = None            # None = the plan's mass at top of climb (scenario, not sampled)


INPUT_LABELS = {
    "psi1_scale": "Poll-Schumann efficiency constant ψ1 (±5%)",
    "east_wind_factor": "Eastbound winds (0-3 × mirrored plan winds)",
    "nox_scale": "NOx correlation error (σ 10%)",
    "humidity": "NOx humidity term (0-0.03)",
    "enrichment": "MEEM enrichment factor (1.0-1.2)",
    "nvpm_method_scale": "MEEM vs full method (σ 15%)",
    "nvpm_meas_scale": "EEDB nvPM measurement (σ 13%)",
}


def sample_knobs(n: int, seed: int = 2026) -> dict:
    """n independent samples of every input, as a dict of arrays."""
    rng = np.random.default_rng(seed)
    return dict(
        psi1_scale=rng.uniform(*PSI1_RANGE, n),
        east_wind_factor=rng.uniform(*EAST_WIND_RANGE, n),
        nox_scale=np.exp(rng.normal(0.0, LOG_SIGMA_NOX, n)),
        humidity=rng.uniform(*HUMIDITY_RANGE, n),
        enrichment=rng.uniform(*ENRICHMENT_RANGE, n),
        nvpm_method_scale=np.exp(rng.normal(0.0, LOG_SIGMA_NVPM_METHOD, n)),
        nvpm_meas_scale=np.exp(rng.normal(0.0, LOG_SIGMA_NVPM_MEAS, n)),
    )


def input_quantiles(q: float) -> dict:
    """The q-quantile of every input distribution (for the one-at-a-time bars)."""
    from statistics import NormalDist
    z = NormalDist().inv_cdf(q)
    u = lambda lo_hi: lo_hi[0] + q * (lo_hi[1] - lo_hi[0])
    return dict(psi1_scale=u(PSI1_RANGE), east_wind_factor=u(EAST_WIND_RANGE), nox_scale=float(np.exp(z * LOG_SIGMA_NOX)),
                humidity=u(HUMIDITY_RANGE), enrichment=u(ENRICHMENT_RANGE),
                nvpm_method_scale=float(np.exp(z * LOG_SIGMA_NVPM_METHOD)),
                nvpm_meas_scale=float(np.exp(z * LOG_SIGMA_NVPM_MEAS)))


# ---------------------------------------------------------------------------------------------------------------
# The advanced emissions model
# ---------------------------------------------------------------------------------------------------------------
class AdvancedEmissions:
    """
    Cruise fuel, NOx and nvPM along the SimBrief route, for any set of Knobs.

    profile : cruise profile (route_profile.cruise_profile_from_simbrief)
    deck    : array [n_legs, 2+] = T3 [K], P3 [kPa] per leg from the pyCycle engine deck (data/engine_deck.csv)
    """

    def __init__(self, cfg: FlightConfig, profile: dict, deck: np.ndarray):
        self.cfg, self.prof, self.ac = cfg, profile, ap.PSAircraft()
        t3, p3 = deck[:, 0], deck[:, 1]
        self.ei_nox_leg = en.ei_nox_gasturb(p3, t3, en.HUMIDITY_AUTHORS)                 # g/kg per leg, authors' humidity
        eng = mm.MEEMEngine(ei_mass_mg_kg=tuple(cfg.eedb["ei_nvpm_mass_mg_kg"]),
                            ei_num_per_kg=tuple(cfg.eedb["ei_nvpm_num_per_kg"]))
        h_ft = np.asarray(profile["fl"], float) * 100.0
        m = mm.meem_ei(h_ft, np.asarray(profile["mach"], float), eng, "cruise", float(h_ft.max()))   # EF = 1.1
        self.ei_num_leg, self.ei_mass_leg = m["ei_num_per_kg"], m["ei_mass_mg_kg"]

    def _eastbound(self, factor: float) -> dict:
        p = dict(self.prof)
        gs_east = np.asarray(p["tas_kt"], float) + factor * np.asarray(p["headwind_kt"], float)
        p["duration_s"] = np.asarray(p["duration_s"], float) * np.asarray(p["gs_kt"], float) / gs_east
        return p

    def emissions(self, k: Knobs | None = None) -> dict:
        k = k or Knobs()
        cfg = self.cfg
        ac = replace(self.ac, psi1=self.ac.psi1 * k.psi1_scale)
        m0 = k.start_mass_kg if k.start_mass_kg is not None else self.prof["mass_toc_kg"]
        ei_nox = self.ei_nox_leg * np.exp(100.0 * (en.HUMIDITY_AUTHORS - k.humidity) / 53.2) * k.nox_scale
        f_ef = (k.enrichment / mm.ENRICHMENT) ** mm.EXP_PHI * k.nvpm_method_scale * k.nvpm_meas_scale
        ei_num, ei_mass = self.ei_num_leg * f_ef, self.ei_mass_leg * f_ef

        legs = {}
        for name, prof in (("west", self.prof), ("east", self._eastbound(k.east_wind_factor))):
            perf = ap.cruise_fuel_along_profile(prof, m0, ac)
            fuel = np.asarray(perf["fuel_flow_kg_s"], float) * np.asarray(prof["duration_s"], float)   # kg per leg
            legs[name] = dict(fuel=fuel.sum(), nox=float((ei_nox * fuel).sum() / 1000.0),
                              num=float((ei_num * fuel).sum()), mass=float((ei_mass * fuel).sum() * 1e-6),
                              time_h=float(np.asarray(prof["duration_s"]).sum() / 3600.0))
        n = cfg.flights_per_year / 2.0                              # one round trip a day: half each direction
        tot = lambda key: n * (legs["west"][key] + legs["east"][key])
        fuel_year = tot("fuel")
        bulk = cruise_emissions_bulk(fuel_year, fsc=cfg.fsc)
        return {
            "fuel_cruise_kg_per_flight": fuel_year / cfg.flights_per_year,
            "annual_fuel_kg": fuel_year,
            "annual_CO2_kg": bulk["CO2"], "annual_H2O_kg": bulk["H2O"], "annual_SO2_kg": bulk["SO2"],
            "cruise_EI_NOx_g_per_kg": tot("nox") * 1000.0 / fuel_year,
            "annual_NOx_kg": tot("nox") * cfg.nox_factor,
            "cruise_EI_nvPM_num_per_kg": tot("num") / fuel_year,
            "annual_nvPM_number": tot("num") * cfg.nvpm_factor,
            "annual_nvPM_mass_kg": tot("mass") * cfg.nvpm_factor,
            "fuel_westbound_kg_per_flight": legs["west"]["fuel"], "fuel_eastbound_kg_per_flight": legs["east"]["fuel"],
            "cruise_time_westbound_h": legs["west"]["time_h"], "cruise_time_eastbound_h": legs["east"]["time_h"],
        }


# ---------------------------------------------------------------------------------------------------------------
# The downstream chain
# ---------------------------------------------------------------------------------------------------------------
def run_chain(cfg: FlightConfig, data_dir: Path, emis: dict) -> dict:
    """basic.run_scenario() with the advanced emissions in place of run_emissions()."""
    results = run_emissions(cfg)                       # keeps the route geometry (distance for cost per ASK, ...)
    results.update(emis)
    results.update(run_composition(cfg, data_dir, results["annual_NOx_kg"]))
    results.update(run_climate(results["annual_CO2_kg"], results["annual_NOx_kg"]))
    results.update(run_contrails(cfg, data_dir, results["annual_CO2_kg"]))
    results.update(run_impact(cfg, results))
    results.update(run_fuel_cost(cfg, results))
    return results


_LINEAR = ("ctm_scale_factor", "dO3_burden_simulated_Gg", "dO3_burden_airline_Gg", "dO3_burden_airline_Tg",
           "dO3_column_mean_mDU", "dO3_column_max_mDU", "dO3_surface_popweighted_pptv", "dPM25_surface_popweighted_ng_m3")


class FastChain:
    """
    The chain for many samples. The GEOS-Chem step is exactly linear in the annual NOx (perturbed - baseline, times
    a scale factor), so it is run once at the central NOx and rescaled; climate, health and money are the real functions.
    """

    def __init__(self, cfg: FlightConfig, data_dir: Path, central: dict):
        self.cfg = cfg
        self.base = run_chain(cfg, data_dir, central)
        self.nox0 = central["annual_NOx_kg"]

    def __call__(self, emis: dict) -> dict:
        r = dict(self.base)
        r.update(emis)
        k = emis["annual_NOx_kg"] / self.nox0
        for key in _LINEAR:
            r[key] = self.base[key] * k
        r.update(run_climate(r["annual_CO2_kg"], r["annual_NOx_kg"]))
        r.update(run_impact(self.cfg, r))
        return r


# ---------------------------------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------------------------------
COMPARE = [
    ("Cruise fuel per flight (kg)", "fuel_cruise_kg_per_flight"),
    ("Annual cruise fuel (kg)", "annual_fuel_kg"),
    ("Annual CO2 (kg)", "annual_CO2_kg"),
    ("Cruise EI NOx (g/kg)", "cruise_EI_NOx_g_per_kg"),
    ("Annual NOx as NO2 (kg)", "annual_NOx_kg"),
    ("Cruise EI nvPM number (#/kg)", "cruise_EI_nvPM_num_per_kg"),
    ("Annual nvPM number (#)", "annual_nvPM_number"),
    ("Change in global ozone burden (Tg)", "dO3_burden_airline_Tg"),
    ("Pop-weighted surface O3 change (pptv)", "dO3_surface_popweighted_pptv"),
    ("Pop-weighted surface PM2.5 change (ng/m3)", "dPM25_surface_popweighted_ng_m3"),
    ("Ozone mortalities per year", "mortalities_ozone_per_year"),
    ("PM2.5 mortalities per year", "mortalities_PM25_per_year"),
    ("Climate impact CO2 (tCO2e)", "climate_CO2eq_CO2_t"),
    ("Climate impact NOx (tCO2e)", "climate_CO2eq_NOx_GWP100_t"),
    ("Climate impact contrails (tCO2e)", "contrail_CO2eq_GWP100_t"),
    ("Climate impact total incl. contrails (tCO2e)", "climate_CO2eq_total_incl_contrails_t"),
    ("Cost CO2 (USD)", "cost_CO2_USD"),
    ("Cost NOx (USD)", "cost_NOx_USD"),
    ("Cost contrails (USD)", "cost_contrails_USD"),
    ("Cost ozone deaths (USD)", "cost_ozone_USD"),
    ("Cost PM2.5 deaths (USD)", "cost_PM2.5_USD"),
    ("Cost climate (USD)", "cost_climate_USD"),
    ("Cost air quality (USD)", "cost_air_quality_USD"),
    ("Cost total (USD)", "cost_total_USD"),
    ("Cost total (GBP)", "cost_total_GBP"),
    ("Climate share of cost (%)", "climate_share_pct"),
    ("Cost per ASK (USD)", "cost_per_ASK_USD"),
]


def write_comparison(basic: dict, adv: dict, path: Path) -> None:
    w = max(len(a) for a, _ in COMPARE)
    with open(path, "w") as f:
        f.write(f"{'quantity':<{w}}  {'basic':>14}  {'advanced':>14}  {'change %':>9}\n")
        for label, key in COMPARE:
            b, a = float(basic[key]), float(adv[key])
            pct = 100.0 * (a / b - 1.0) if b else float("nan")
            f.write(f"{label:<{w}}  {b:>14.5g}  {a:>14.5g}  {pct:>+9.1f}\n")
        f.write("\nAdvanced = Poll-Schumann fuel on the SimBrief route (half westbound, half eastbound with mirrored winds), "
                "pyCycle P3/T3 + GasTurb NOx, MEEM nvPM.\nContrail forcing, GEOS-Chem response, health and valuation are the "
                "same inputs and functions as the basic method.\n")


OUTPUTS = {                      # what the Monte Carlo reports
    "Annual cruise fuel (kg)": "annual_fuel_kg",
    "Annual NOx (kg)": "annual_NOx_kg",
    "Annual nvPM number (#)": "annual_nvPM_number",
    "Mortalities per year": "mortalities_total_per_year",
    "Climate impact incl. contrails (tCO2e)": "climate_CO2eq_total_incl_contrails_t",
    "Cost climate (USD)": "cost_climate_USD",
    "Cost air quality (USD)": "cost_air_quality_USD",
    "Cost total (USD)": "cost_total_USD",
}


def monte_carlo(model: AdvancedEmissions, chain: FastChain, n: int = 2000, seed: int = 2026) -> dict:
    s = sample_knobs(n, seed)
    out = {k: np.empty(n) for k in OUTPUTS.values()}
    for i in range(n):
        r = chain(model.emissions(Knobs(**{k: float(v[i]) for k, v in s.items()})))
        for k in out:
            out[k][i] = r[k]
    return dict(inputs=s, outputs=out)


def one_at_a_time(model: AdvancedEmissions, chain: FastChain, key: str = "cost_total_USD") -> list[dict]:
    """Total cost with ONE input at its 5th / 95th percentile and the others central (+ the start-mass scenario)."""
    lo, hi = input_quantiles(0.05), input_quantiles(0.95)
    rows = []
    for name in INPUT_LABELS:
        rows.append(dict(label=INPUT_LABELS[name], low=chain(model.emissions(Knobs(**{name: lo[name]})))[key],
                         high=chain(model.emissions(Knobs(**{name: hi[name]})))[key]))
    rows.append(dict(label="(scenario) start mass 82-90.9 t",
                     low=chain(model.emissions(Knobs(start_mass_kg=82000.0)))[key],
                     high=chain(model.emissions(Knobs()))[key]))
    return rows


def write_uncertainty(mc: dict, oat: list, central: dict, basic: dict, path: Path) -> dict:
    inp, out = mc["inputs"], mc["outputs"]
    names = list(inp)
    X = np.column_stack([(inp[k] - inp[k].mean()) / inp[k].std() for k in names])
    w = max(len(a) for a in OUTPUTS)
    shares = {}
    with open(path, "w") as f:
        f.write("MONTE CARLO over the advanced-method inputs (%d samples, independent inputs)\n\n" % len(next(iter(out.values()))))
        f.write("Input distributions (assumptions; see chain_advanced.py):\n")
        f.write("  psi1 scale                 uniform 0.95-1.05\n  eastbound wind factor      uniform 0-3 (x mirrored plan winds)\n"
                f"  NOx correlation error      lognormal, sigma {LOG_SIGMA_NOX}\n  NOx humidity               uniform 0-0.03\n"
                "  MEEM enrichment factor     uniform 1.0-1.2\n"
                f"  MEEM vs full method        lognormal, sigma {LOG_SIGMA_NVPM_METHOD}\n"
                f"  EEDB nvPM measurement      lognormal, sigma {LOG_SIGMA_NVPM_MEAS}\n\n")
        f.write(f"{'output':<{w}}  {'central':>11}  {'basic':>11}  {'mean':>11}  {'P5':>11}  {'median':>11}  {'P95':>11}  {'CV %':>6}\n")
        for label, key in OUTPUTS.items():
            y = out[key]
            c, b = float(central[key]), float(basic[key])
            f.write(f"{label:<{w}}  {c:>11.4g}  {b:>11.4g}  {y.mean():>11.4g}  {np.percentile(y, 5):>11.4g}  "
                    f"{np.median(y):>11.4g}  {np.percentile(y, 95):>11.4g}  {100 * y.std() / y.mean():>6.1f}\n")
        f.write("\nShare of the variance of each output explained by each input (squared standardised regression\n"
                "coefficient of log output on the inputs; the last column is the total R^2, near 1 = additive-log model holds):\n")
        f.write(f"{'output':<{w}}  " + "  ".join(f"{n[:11]:>11}" for n in names) + f"  {'R^2':>6}\n")
        for label, key in OUTPUTS.items():
            y = np.log(out[key])
            coef, *_ = np.linalg.lstsq(np.column_stack([X, np.ones(len(y))]), (y - y.mean()) / y.std(), rcond=None)
            src2 = coef[:-1] ** 2
            r2 = float(src2.sum())
            shares[key] = dict(zip(names, src2))
            f.write(f"{label:<{w}}  " + "  ".join(f"{s:>11.3f}" for s in src2) + f"  {r2:>6.3f}\n")
        f.write("\nOne input at a time (others central), total cost USD at the input's 5th and 95th percentile:\n")
        for r in oat:
            f.write(f"  {r['label']:<52} {r['low']:>12,.0f}  {r['high']:>12,.0f}\n")
        f.write("\nThe nvPM inputs (enrichment, method, measurement) change only the nvPM inventory: nvPM is not an input of "
                "the cost.\nSystematic choices not sampled here: the stand-in engine, the GEOS-Chem linear scaling, the "
                "health coefficients, VSL and SCC.\n")
    return shares


def plot_total_cost(oat: list, central: float, basic: float, path: Path) -> None:
    """Range bars: total environmental cost with each input at its 5th/95th percentile (others central)."""
    import matplotlib.pyplot as plt
    rows = sorted(oat, key=lambda r: abs(r["high"] - r["low"]))
    ink, mute, bar = "#1f2933", "#6b7785", "#3b6fd4"
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, r in enumerate(rows):
        lo, hi = sorted((r["low"] / 1e6, r["high"] / 1e6))
        ax.barh(i, max(hi - lo, 0.03), left=lo, height=0.38, color=bar)
        ax.text(hi + 0.12, i, f"{lo:.1f} - {hi:.1f}" if hi - lo > 0.05 else f"{lo:.1f}", va="center", fontsize=9, color=ink)
    ax.axvline(central / 1e6, color=ink, lw=1.2, ls=(0, (4, 3)))
    ax.axvline(basic / 1e6, color=mute, lw=1.2)
    ymax = len(rows) + 0.2
    ax.text(central / 1e6 + 0.1, len(rows) - 0.25, f"advanced central {central / 1e6:.1f}", ha="left", va="bottom", fontsize=9, color=ink)
    ax.text(basic / 1e6 - 0.1, len(rows) - 0.25, f"basic {basic / 1e6:.1f}", ha="right", va="bottom", fontsize=9, color=mute)
    lo_all = min(min(r["low"], r["high"]) for r in rows) / 1e6
    hi_all = max(max(r["low"], r["high"]) for r in rows) / 1e6
    ax.set_xlim(lo_all - 1.0, hi_all + 3.0)
    ax.set_ylim(-0.6, ymax)
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows], fontsize=9, color=ink)
    ax.set_xlabel("Total environmental cost, USD million per year", color=ink)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.tick_params(colors=mute)
    ax.set_title("Cost sensitivity to the advanced-method inputs, ATLANTIC LHR-BOS", loc="left", fontsize=11, color=ink, pad=12)
    fig.text(0.01, 0.01, "One input at its 5th and 95th percentile, others central. The nvPM inputs do not change the cost.",
             fontsize=8, color=mute)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_all(cfg: FlightConfig, profile: dict, deck: np.ndarray, data_dir: Path, out_dir: Path, n_mc: int = 2000) -> dict:
    from main import run_scenario
    basic = run_scenario(cfg, data_dir)
    model = AdvancedEmissions(cfg, profile, deck)
    central_emis = model.emissions()
    adv = run_chain(cfg, data_dir, central_emis)
    write_comparison(basic, adv, out_dir / "chain_comparison.dat")
    chain = FastChain(cfg, data_dir, central_emis)
    mc = monte_carlo(model, chain, n_mc)
    oat = one_at_a_time(model, chain)
    write_uncertainty(mc, oat, adv, basic, out_dir / "uncertainty.dat")
    plot_total_cost(oat, adv["cost_total_USD"], basic["cost_total_USD"], out_dir / "uncertainty_total_cost.png")
    return dict(basic=basic, advanced=adv)
