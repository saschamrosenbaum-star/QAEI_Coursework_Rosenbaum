"""
main_advanced.py   --   ADVANCED method, step 1: Poll-Schumann cruise fuel burn along the SimBrief route
=========================================================================================================
Run:   python3 main_advanced.py [data_dir]        -> writes advanced/Results_Advanced/

  fuel_comparison.dat      per-flight cruise fuel: basic method vs advanced (Poll-Schumann + SimBrief) vs the OFP
  fuel_sensitivity.dat/png one-at-a-time sensitivity of the advanced fuel burn (for the report's discussion)

Plan:  1. fuel burn (this file)   2. NOx with pycycle   3. nvPM with MEEM   4. feed the new fuel / emissions into the
SAME downstream chain as the basic method (composition, contrails, health, money) and compare basic vs advanced.
The basic code is imported from ../basic (FlightConfig, cruise_fuel, ...), not copied.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "basic"))          # reuse the basic modules

from main import FlightConfig, run_emissions            # noqa: E402  (basic/main.py)
from cruise_mission import cruise_mission               # noqa: E402
from cruise_fuel import cruise_fuel                     # noqa: E402

import aircraft_performance as ap                       # noqa: E402
import route_profile as rp                              # noqa: E402
import engine_nox as en                                 # noqa: E402
import meem_nvpm as mm                                  # noqa: E402

NM = 1852.0
KT = 0.514444
OFP_TRIP_FUEL_KG = 17825.0           # SimBrief trip fuel, brakes-off to brakes-on (includes climb and descent)
TOW_KG = 93500.0                     # SimBrief take-off weight


def load_profile() -> dict:
    """Cruise profile from the extracted SimBrief flight log (see route_profile.py)."""
    return rp.cruise_profile_from_simbrief(rp.load_simbrief_csv(HERE / "data" / "simbrief_LHR_BOS.csv"), TOW_KG)


def evaluate(profile: dict, mass_kg: float, ac: ap.PSAircraft, mach_shift: float = 0.0, T_shift: float = 0.0,
             fl_shift: float = 0.0, fl_fixed: float | None = None, n_sub: int = 10) -> dict:
    """
    Cruise fuel for a (possibly perturbed) version of the profile. The ground distance of every leg is kept: if the
    perturbation changes the true airspeed, the leg time changes by the ratio of the ground speeds (GS = TAS - headwind),
    so the flights being compared cover the same route. Temperature keeps the OFP deviation from the ISA when the level moves.
    """
    fl = np.full_like(profile["fl"], fl_fixed) if fl_fixed is not None else profile["fl"] + fl_shift
    p = rp.fl_to_pressure(fl)
    T = ap.isa_temperature(p) + (profile["T_K"] - ap.isa_temperature(profile["p_pa"])) + T_shift
    mach = profile["mach"] + mach_shift
    hw = profile["headwind_kt"] * KT
    a0, a1 = (np.sqrt(ap.GAMMA * ap.R_AIR * t) for t in (profile["T_K"], T))
    gs0, gs1 = profile["mach"] * a0 - hw, mach * a1 - hw
    prof = dict(duration_s=profile["duration_s"] * gs0 / gs1, p_pa=p, mach=mach, T_K=T)
    return ap.cruise_fuel_along_profile(prof, mass_kg, ac, n_sub=n_sub)


def run_fuel_burn(cfg: FlightConfig) -> dict:
    """Cruise fuel per flight: basic method vs Poll-Schumann along the SimBrief route vs the OFP."""
    distance_km, _ = cruise_mission(cfg.origin, cfg.destination, cfg.mach, cfg.cruise_T_K)
    basic = cruise_fuel(cfg.L_over_D, distance_km, cfg.mass_initial_kg, cfg.m_OEW_kg)

    prof = load_profile()
    adv = ap.cruise_fuel_along_profile(prof, prof["mass_toc_kg"], ap.PSAircraft())
    ofp = prof["ofp_cruise_fuel_kg"]
    return {
        "basic_cruise_fuel_kg": basic,
        "basic_distance_km": distance_km,
        "advanced_cruise_fuel_kg": adv["fuel_kg"],
        "advanced_ground_distance_km": prof["leg_nm"].sum() * NM / 1000.0,
        "advanced_air_distance_km": adv["air_distance_m"] / 1000.0,
        "advanced_cruise_time_h": adv["time_s"] / 3600.0,
        "advanced_mean_L_over_D": float(np.average(adv["L_D"], weights=prof["duration_s"])),
        "advanced_mean_fuel_flow_kg_s": adv["fuel_kg"] / adv["time_s"],
        "ofp_cruise_fuel_kg": ofp,
        "ofp_trip_fuel_kg_incl_climb_descent": OFP_TRIP_FUEL_KG,
        "advanced_cruise_fuel_at_basic_start_mass_kg": ap.cruise_fuel_along_profile(
            prof, cfg.mass_initial_kg, ap.PSAircraft())["fuel_kg"],      # same route, the basic method's 82 t start mass
        "advanced_vs_basic_pct": 100.0 * (adv["fuel_kg"] / basic - 1.0),
        "advanced_vs_ofp_pct": 100.0 * (adv["fuel_kg"] / ofp - 1.0),
        # annual totals: ONLY a westbound plan exists, so every flight is assumed westbound (an upper bound: the
        # eastbound half has tailwinds and burns less)
        "basic_annual_cruise_fuel_kg": basic * cfg.flights_per_year,
        "advanced_annual_cruise_fuel_kg_all_westbound": adv["fuel_kg"] * cfg.flights_per_year,
        "mass_toc_kg": prof["mass_toc_kg"],
    }


def run_sensitivity() -> list[dict]:
    """
    One-at-a-time sensitivity of the advanced cruise fuel (baseline = SimBrief profile, A321neo constants, Part 2).
    Each case is (label, fuel_low, fuel_high) -- both ends for a two-sided perturbation, one for a one-sided case.
    Also reports the psi1 needed to reproduce the OFP's cruise fuel (a calibration, not a result).
    """
    prof = load_profile()
    ac, m0 = ap.PSAircraft(), prof["mass_toc_kg"]
    base = evaluate(prof, m0, ac)["fuel_kg"]
    pct = lambda f: 100.0 * (f / base - 1.0)
    cases = []

    def two(label, lo, hi):
        cases.append(dict(label=label, low=pct(lo), high=pct(hi)))

    def one(label, f):
        cases.append(dict(label=label, low=pct(f), high=pct(f)))

    two("Mass at top of climb  ∓5 t", evaluate(prof, m0 - 5000, ac)["fuel_kg"], evaluate(prof, m0 + 5000, ac)["fuel_kg"])
    two("Mach  ∓0.02", evaluate(prof, m0, ac, mach_shift=-0.02)["fuel_kg"], evaluate(prof, m0, ac, mach_shift=0.02)["fuel_kg"])
    two("Cruise level  ∓2,000 ft", evaluate(prof, m0, ac, fl_shift=-20)["fuel_kg"], evaluate(prof, m0, ac, fl_shift=20)["fuel_kg"])
    two("Temperature  ∓5 K", evaluate(prof, m0, ac, T_shift=-5)["fuel_kg"], evaluate(prof, m0, ac, T_shift=5)["fuel_kg"])
    two("ψ1 (efficiency constant)  ±5%", evaluate(prof, m0, replace(ac, psi1=ac.psi1 * 1.05))["fuel_kg"],
        evaluate(prof, m0, replace(ac, psi1=ac.psi1 * 0.95))["fuel_kg"])
    two("ψ2 (best lift-coefficient constant)  ±5%", evaluate(prof, m0, replace(ac, psi2=ac.psi2 * 1.05))["fuel_kg"],
        evaluate(prof, m0, replace(ac, psi2=ac.psi2 * 0.95))["fuel_kg"])
    two("ψ4 (optimum Mach number)  ±0.02", evaluate(prof, m0, replace(ac, psi4=ac.psi4 + 0.02))["fuel_kg"],
        evaluate(prof, m0, replace(ac, psi4=ac.psi4 - 0.02))["fuel_kg"])
    one("No step climbs (FL330 throughout)", evaluate(prof, m0, ac, fl_fixed=330)["fuel_kg"])
    one("1 integration step per leg (not 10)", evaluate(prof, m0, ac, n_sub=1)["fuel_kg"])

    # psi1 that reproduces the OFP cruise fuel (fuel is ~ 1/psi1): bisection
    target, lo, hi = prof["ofp_cruise_fuel_kg"], 0.5 * ac.psi1, 2.0 * ac.psi1
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        f = evaluate(prof, m0, replace(ac, psi1=mid))["fuel_kg"]
        lo, hi = (mid, hi) if f > target else (lo, mid)
    return dict(baseline_kg=base, cases=cases, psi1_calibrated=mid, psi1_table=ac.psi1)


def plot_tornado(res: dict, path: Path) -> None:
    """Horizontal range bars: change in cruise fuel (%) for each perturbation, with the OFP value as a reference line."""
    cases = sorted((c for c in res["cases"] if "integration" not in c["label"]),      # numerical check, not an input
                   key=lambda c: max(abs(c["low"]), abs(c["high"])))
    ofp_pct = 100.0 * (res["ofp_kg"] / res["baseline_kg"] - 1.0)
    ink, mute, bar = "#1f2933", "#6b7785", "#3b6fd4"
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, c in enumerate(cases):
        lo, hi = min(c["low"], c["high"]), max(c["low"], c["high"])
        w = max(hi - lo, 0.12)                                         # keep one-sided cases visible
        ax.barh(i, w, left=lo if hi - lo > 0.12 else lo - 0.06, height=0.38, color=bar)
        ax.text(hi + 0.35 if abs(hi) >= abs(lo) else lo - 0.35, i, f"{c['low']:+.1f}%" if c["low"] == c["high"] else
                f"{c['low']:+.1f} / {c['high']:+.1f}%", va="center", ha="left" if abs(hi) >= abs(lo) else "right",
                fontsize=9, color=ink)
    ax.axvline(0, color=mute, lw=1)
    ax.axvline(ofp_pct, color=ink, lw=1.2, ls=(0, (4, 3)))
    ax.set_ylim(-0.6, len(cases) - 0.4)
    ax.text(ofp_pct + 0.25, (len(cases) - 1) / 2, f"SimBrief planned fuel ({ofp_pct:+.1f}%)", ha="left", va="center", fontsize=9, color=ink, rotation=90)
    ax.set_yticks(range(len(cases)), [c["label"] for c in cases], fontsize=9, color=ink)
    ax.set_xlabel("Change in cruise fuel vs baseline (%)", color=ink)
    ax.set_xlim(min(-12, ofp_pct - 3), 12)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.tick_params(colors=mute)
    ax.set_title(f"Sensitivity of Poll-Schumann cruise fuel, LHR-BOS (baseline {res['baseline_kg']:,.0f} kg)",
                 loc="left", fontsize=11, color=ink, pad=12)
    fig.text(0.01, 0.01, "One input changed at a time. Baseline: SimBrief 09 Dec 2026 westbound, A321neo constants from Part 2.",
             fontsize=8, color=mute)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_nox(cfg: FlightConfig, force: bool = False) -> dict:
    """
    Cruise NOx from pyCycle (P3, T3) + the GasTurb correlation, applied to the Poll-Schumann fuel burn.
    The pyCycle part is slow, so the engine deck (T3, P3 and fuel flow per leg) is cached in data/engine_deck.csv;
    delete that file (or pass force=True) to re-run it.
    """
    prof = load_profile()
    perf = ap.cruise_fuel_along_profile(prof, prof["mass_toc_kg"], ap.PSAircraft())
    cache = HERE / "data" / "engine_deck.csv"
    val = {}
    if cache.exists() and not force:
        arr = np.loadtxt(cache, delimiter=",", skiprows=1)
        deck = dict(t3_K=arr[:, 0], p3_kPa=arr[:, 1], wfuel_kg_s=arr[:, 2], fn_N=arr[:, 3])
    else:
        prob = en.build_engine(en.EngineDesign())
        deck = en.build_engine_deck(prob, prof, perf, n_engines=cfg.n_engines)
        val = en.validate_takeoff(prob, cfg.eedb["fuel_flow_kg_s"][3], cfg.eedb["ei_nox_g_kg"][3])
        np.savetxt(cache, np.c_[deck["t3_K"], deck["p3_kPa"], deck["wfuel_kg_s"], deck["fn_N"]], delimiter=",",
                   header="t3_K,p3_kPa,wfuel_kg_s_per_engine,thrust_N_per_engine", comments="")
    res = en.cruise_nox(prof, perf, deck, n_engines=cfg.n_engines)
    res_h0 = en.cruise_nox(prof, perf, deck, n_engines=cfg.n_engines, humidity=0.0)
    out = dict(
        cruise_fuel_kg_per_flight=res["fuel_ps_kg"],
        pycycle_cycle_fuel_kg_per_flight=res["fuel_cycle_kg"],
        ei_nox_mean_g_per_kg=res["ei_mean_g_kg"],
        nox_kg_per_flight=res["nox_kg"],
        nox_kg_per_flight_humidity0=res_h0["nox_kg"],
        nox_t_per_year_all_westbound=res["nox_kg"] * cfg.flights_per_year / 1000.0,
        t3_K_min=float(deck["t3_K"].min()), t3_K_max=float(deck["t3_K"].max()),
        p3_kPa_min=float(deck["p3_kPa"].min()), p3_kPa_max=float(deck["p3_kPa"].max()))
    out.update({"takeoff_check_" + k: v for k, v in val.items()})
    return out


def run_nvpm(cfg: FlightConfig, pi00: float | None = None) -> dict:
    """
    Cruise nvPM from MEEM (Ahrens et al. 2023) applied to the Poll-Schumann fuel burn along the SimBrief route.

    Headline = MEEM exactly as published (its own Step 1 for P3 and T3). Cross-check = the same Steps 2-4 started from
    the pyCycle P3 and T3 (needs data/engine_deck.csv from run_nox). Also reports the basic method's BFFM2 EI and
    the effect of the two inputs the paper treats as uncertain: the enrichment factor (Table 6 range 1.0-1.2) and the
    engine pressure ratio pi00.
    """
    prof = load_profile()
    perf = ap.cruise_fuel_along_profile(prof, prof["mass_toc_kg"], ap.PSAircraft())
    eng = mm.MEEMEngine(ei_mass_mg_kg=tuple(cfg.eedb["ei_nvpm_mass_mg_kg"]), ei_num_per_kg=tuple(cfg.eedb["ei_nvpm_num_per_kg"]))
    if pi00 is not None:
        eng.pi00 = pi00
    c = mm.cruise_nvpm(prof, perf, eng)
    out = dict(
        pi00_used=eng.pi00,
        cruise_fuel_kg_per_flight=c["fuel_kg"],
        p3_kPa_min=float(c["p3_Pa"].min() / 1e3), p3_kPa_max=float(c["p3_Pa"].max() / 1e3),
        t3_K_min=float(c["t3_K"].min()), t3_K_max=float(c["t3_K"].max()),
        ground_ref_thrust_fraction_min=float(c["f_gr_over_f00"].min()),
        ground_ref_thrust_fraction_max=float(c["f_gr_over_f00"].max()),
        ei_nvpm_mass_mean_mg_per_kg=c["ei_mass_mean_mg_kg"],
        ei_nvpm_num_mean_per_kg=c["ei_num_mean_per_kg"],
        nvpm_mass_kg_per_flight=c["nvpm_mass_kg"],
        nvpm_number_per_flight=c["nvpm_number"],
        nvpm_number_per_year_all_westbound=c["nvpm_number"] * cfg.flights_per_year,
    )
    for ef in (1.0, 1.2):                                  # Table 6: enrichment factors seen across engines
        s = mm.cruise_nvpm(prof, perf, eng, enrichment=ef)
        out[f"sens_enrichment_{ef}_number_per_flight"] = s["nvpm_number"]
    for p in (0.9 * eng.pi00, 1.1 * eng.pi00):              # the pi00 placeholder is the weakest input
        s = mm.cruise_nvpm(prof, perf, replace(eng, pi00=p))
        out[f"sens_pi00_{p:.1f}_number_per_flight"] = s["nvpm_number"]
    cache = HERE / "data" / "engine_deck.csv"
    if cache.exists():
        arr = np.loadtxt(cache, delimiter=",", skiprows=1)
        d = mm.cruise_nvpm(prof, perf, eng, p3_Pa=arr[:, 1] * 1e3, t3_K=arr[:, 0])
        out.update(pycycle_t3p3_ei_num_mean_per_kg=d["ei_num_mean_per_kg"],
                   pycycle_t3p3_number_per_flight=d["nvpm_number"],
                   pycycle_t3p3_mass_kg_per_flight=d["nvpm_mass_kg"],
                   pycycle_t3p3_ground_ref_thrust_fraction_mean=float(d["f_gr_over_f00"].mean()))
    b = run_emissions(cfg)                                  # basic method: BFFM2 interpolation, no altitude correction
    out["basic_ei_nvpm_num_per_kg"] = b["cruise_EI_nvPM_num_per_kg"]
    out["basic_nvpm_number_per_flight"] = b["annual_nvPM_number"] / cfg.flights_per_year
    out["meem_vs_basic_ei_pct"] = 100.0 * (out["ei_nvpm_num_mean_per_kg"] / out["basic_ei_nvpm_num_per_kg"] - 1.0)
    out["meem_vs_basic_total_pct"] = 100.0 * (out["nvpm_number_per_flight"] / out["basic_nvpm_number_per_flight"] - 1.0)
    return out


def write_results(d: dict, path: Path) -> None:
    with open(path, "w") as f:
        for k, v in d.items():
            f.write(f"{k}: {v}\n")


def run_chain_and_uncertainty(cfg: FlightConfig, data_dir: Path, out_dir: Path, n_mc: int = 2000) -> None:
    """Advanced emissions through composition, climate, health and money; basic-vs-advanced table and Monte Carlo."""
    import chain_advanced as ca
    deck = np.loadtxt(HERE / "data" / "engine_deck.csv", delimiter=",", skiprows=1)   # written by run_nox
    ca.run_all(cfg, load_profile(), deck, data_dir, out_dir, n_mc)


def main(data_dir: Path) -> None:
    out_dir = HERE / "Results_Advanced"
    out_dir.mkdir(exist_ok=True)
    cfg = FlightConfig()
    write_results(run_fuel_burn(cfg), out_dir / "fuel_comparison.dat")

    sens = run_sensitivity()
    sens["ofp_kg"] = load_profile()["ofp_cruise_fuel_kg"]
    with open(out_dir / "fuel_sensitivity.dat", "w") as f:
        f.write(f"baseline_cruise_fuel_kg: {sens['baseline_kg']:.1f}\n")
        for c in sens["cases"]:
            f.write(f"{c['label']}: {c['low']:+.2f}% / {c['high']:+.2f}%\n")
        f.write(f"psi1 in Table 2: {sens['psi1_table']:.4f}\n")
        f.write(f"psi1 that reproduces the OFP cruise fuel: {sens['psi1_calibrated']:.4f} "
                f"({100 * (sens['psi1_calibrated'] / sens['psi1_table'] - 1):+.1f}%)\n")
    plot_tornado(sens, out_dir / "fuel_sensitivity.png")
    write_results(run_nox(cfg), out_dir / "nox_cruise.dat")
    write_results(run_nvpm(cfg), out_dir / "nvpm_cruise.dat")
    run_chain_and_uncertainty(cfg, data_dir, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path, nargs="?", default=HERE.parent, help="folder with GC_Output etc.")
    main(parser.parse_args().data_dir)
