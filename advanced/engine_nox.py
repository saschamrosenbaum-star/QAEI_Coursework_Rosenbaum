"""
engine_nox.py
-------------
Advanced method, step 2: cruise NOx from an engine cycle model (pyCycle) instead of the basic method's fixed
emission index.

Chain (per cruise leg of the SimBrief profile):
    Poll-Schumann (aircraft_performance.py)  ->  thrust and fuel flow the aircraft needs
    pyCycle turbofan                         ->  burner-inlet pressure P3 and temperature T3 at that thrust, altitude, Mach
    GasTurb P3-T3 correlation                ->  NOx emission index EI_NOx [g/kg fuel]
    NOx mass = EI_NOx x fuel burned (fuel from the Poll-Schumann model, so the NOx is tied to the fuel total)

Sources
-------
* pyCycle: Hendricks & Gray (2019), Aerospace 6(8), 87. The engine here is the pyCycle high-bypass-turbofan example
  (pycycle_hbtf.py), re-tuned (ENGINE_DESIGN) to a geared-turbofan-class engine. It is NOT a model of the PW1100G
  itself: no manufacturer cycle data is used. The thrust and fuel flow at sea-level take-off are checked against the
  EEDB values in `validate_takeoff`.
* NOx correlation: GasTurb 13 (Kurzke, 2018) as implemented in Bussemaker et al. (2021), in
  OpenTurbofanArchitecting (open_turb_arch/evaluation/analysis/disciplines.py, class NOx).
"""
from __future__ import annotations

import contextlib
import io
import os
from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------------------------------------------
# 1. NOx emission index (GasTurb 13 P3-T3 correlation)
# ---------------------------------------------------------------------------------------------------------------
P_REF_KPA = 2964.5      # reference burner-inlet pressure [kPa]
T_REF_K = 826.26        # reference burner-inlet temperature [K]
HUMIDITY_AUTHORS = 0.03 


def ei_nox_gasturb(p3_kpa, t3_k, humidity: float = HUMIDITY_AUTHORS):
    """
    NOx emission index [g NOx / kg fuel] from the burner-inlet total pressure P3 [kPa] and temperature T3 [K]:

        EI = 32 * (P3 / 2964.5)^0.4 * exp( (T3 - 826.26)/194.39 + (6.29 - 100*h)/53.2 )

    `humidity` h is the specific humidity. 
    """
    p3, t3 = np.asarray(p3_kpa, dtype=float), np.asarray(t3_k, dtype=float)
    return 32.0 * (p3 / P_REF_KPA) ** 0.4 * np.exp((t3 - T_REF_K) / 194.39 + (6.29 - 100.0 * humidity) / 53.2)


# ---------------------------------------------------------------------------------------------------------------
# 2. pyCycle engine
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class EngineDesign:
    """Design point of the stand-in engine. All values are assumptions chosen for a geared-turbofan-class engine
    """
    alt_ft: float = 35000.0      # design altitude (top of climb)
    mach: float = 0.78           # design Mach number
    fn_lbf: float = 5500.0       # net thrust per engine at the design point (24.5 kN)
    bpr: float = 9.0             # design bypass ratio (the real PW1100G is about 12.5; see notes)
    fan_pr: float = 1.5
    lpc_pr: float = 2.0
    hpc_pr: float = 12.0
    fan_eff: float = 0.8948      # component efficiencies: pyCycle example values
    lpc_eff: float = 0.9243
    hpc_eff: float = 0.8707
    hpt_eff: float = 0.8888
    lpt_eff: float = 0.8996
    t4_max_degR: float = 2900.0  # max turbine-entry temperature at the design point [degR] (1611 K)
    t4_takeoff_degR: float = 3250.0  # turbine-entry temperature used for the sea-level take-off check [degR] (1806 K)


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def build_engine(des: EngineDesign | None = None):
    """
    Set up and solve the pyCycle design point (+ the two off-design points of the example model). Returns the
    OpenMDAO problem.
    """
    import openmdao.api as om
    from pycycle_hbtf import MPhbtf

    des = des or EngineDesign()
    prob = om.Problem()
    prob.model = MPhbtf()
    prob.setup()
    s = prob.set_val
    s("DESIGN.splitter.BPR", des.bpr)
    s("DESIGN.fan.PR", des.fan_pr);  s("DESIGN.fan.eff", des.fan_eff)
    s("DESIGN.lpc.PR", des.lpc_pr);  s("DESIGN.lpc.eff", des.lpc_eff)
    s("DESIGN.hpc.PR", des.hpc_pr);  s("DESIGN.hpc.eff", des.hpc_eff)
    s("DESIGN.hpt.eff", des.hpt_eff); s("DESIGN.lpt.eff", des.lpt_eff)
    s("DESIGN.fc.alt", des.alt_ft, units="ft"); s("DESIGN.fc.MN", des.mach)
    s("DESIGN.T4_MAX", des.t4_max_degR, units="degR"); s("DESIGN.Fn_DES", des.fn_lbf, units="lbf")
    s("OD_full_pwr.T4_MAX", des.t4_max_degR, units="degR")   # cruise points; validate_takeoff raises it to take-off
    s("OD_part_pwr.PC", 1.0)
    # initial guesses for the balances (the pyCycle example's values)
    prob["DESIGN.balance.FAR"] = 0.025
    prob["DESIGN.balance.W"] = 100.0
    prob["DESIGN.balance.lpt_PR"] = 4.0
    prob["DESIGN.balance.hpt_PR"] = 3.0
    prob["DESIGN.fc.balance.Pt"] = 5.2
    prob["DESIGN.fc.balance.Tt"] = 440.0
    for pt in ("OD_full_pwr", "OD_part_pwr"):
        prob[pt + ".balance.FAR"] = 0.02467
        prob[pt + ".balance.W"] = 300
        prob[pt + ".balance.BPR"] = des.bpr
        prob[pt + ".balance.lp_Nmech"] = 5000
        prob[pt + ".balance.hp_Nmech"] = 15000
        prob[pt + ".hpt.PR"] = 3.0
        prob[pt + ".lpt.PR"] = 4.0
        for comp in ("fan", "lpc", "hpc"):
            prob[pt + f".{comp}.map.RlineMap"] = 2.0
    prob.set_solver_print(level=-1)
    with _quiet():
        prob.run_model()
    return prob


def _get(prob, name, units=None) -> float:
    return float(np.ravel(prob.get_val(name, units=units))[0])


def _read_point(prob, pt: str) -> dict:
    return dict(fn_N=_get(prob, pt + ".perf.Fn", "N"),
                wfuel_kg_s=_get(prob, pt + ".burner.Wfuel", "kg/s"),
                t3_K=_get(prob, pt + ".burner.Fl_I:tot:T", "K"),
                p3_kPa=_get(prob, pt + ".burner.Fl_I:tot:P", "kPa"),
                t4_K=_get(prob, pt + ".burner.Fl_O:tot:T", "K"),
                opr=_get(prob, pt + ".perf.OPR"),
                bpr=_get(prob, pt + ".splitter.BPR"))


def _reset_guesses(prob, bpr: float = 9.0) -> None:
    """pyCycle's off-design solver warm-starts from the previous point and can silently diverge; start every point
    from the same initial guesses instead."""
    for pt in ("OD_full_pwr", "OD_part_pwr"):
        prob[pt + ".balance.FAR"] = 0.02467
        prob[pt + ".balance.W"] = 300
        prob[pt + ".balance.BPR"] = bpr
        prob[pt + ".balance.lp_Nmech"] = 5000
        prob[pt + ".balance.hp_Nmech"] = 15000
        prob[pt + ".hpt.PR"] = 3.0
        prob[pt + ".lpt.PR"] = 4.0
        for comp in ("fan", "lpc", "hpc"):
            prob[pt + f".{comp}.map.RlineMap"] = 2.0


def engine_point(prob, mach: float, alt_ft: float, fn_n: float, d_temp_K: float = 0.0) -> dict:
    """
    Off-design engine state at a flight condition for a required NET thrust per engine [N].
    The pyCycle part-power model is controlled by a thrust fraction PC = Fn / Fn_max(at that condition), so the point
    is solved twice: first at PC = 1 to find Fn_max, then at the PC that gives `fn_n`.
    Returns thrust, fuel flow, T3, P3, T4, OPR, BPR (SI units, K and kPa).
    """
    _reset_guesses(prob)
    for pt in ("OD_full_pwr", "OD_part_pwr"):
        prob[pt + ".fc.MN"] = mach
        prob[pt + ".fc.alt"] = alt_ft
        prob.set_val(pt + ".fc.dTs", d_temp_K * 1.8, units="degR")
    prob["OD_part_pwr.PC"] = 1.0
    with _quiet():
        prob.run_model()
    fn_max = _get(prob, "OD_part_pwr.perf.Fn", "N")
    if fn_n > fn_max:
        raise ValueError(f"required thrust {fn_n:.0f} N exceeds the engine's maximum {fn_max:.0f} N here")
    prob["OD_part_pwr.PC"] = fn_n / fn_max
    with _quiet():
        prob.run_model()
    out = _read_point(prob, "OD_part_pwr")
    out["fn_max_N"] = fn_max
    # pyCycle does not raise when its solver diverges; reject non-physical or non-converged points
    if not (out["p3_kPa"] > 0 and 300 < out["t3_K"] < 1100 and abs(out["fn_N"] / fn_n - 1) < 5e-3):
        raise RuntimeError(f"pyCycle did not converge at M{mach} {alt_ft:.0f} ft, Fn {fn_n:.0f} N: {out}")
    return out


def validate_takeoff(prob, eedb_fuel_kg_s: float = 1.023, eedb_ei: float = 28.88,
                     des_t4_takeoff_degR: float = EngineDesign.t4_takeoff_degR) -> dict:
    """
    Sea-level static check against the EEDB take-off data in the basic method's `cfg.eedb`
    (fuel flow 1.023 kg/s and EI_NOx 28.88 g/kg per engine, 100% thrust). Returns the model values and their ratios.
    """
    _reset_guesses(prob)
    prob.set_val("OD_full_pwr.T4_MAX", des_t4_takeoff_degR, units="degR")
    for pt in ("OD_full_pwr", "OD_part_pwr"):
        prob[pt + ".fc.MN"] = 0.001
        prob[pt + ".fc.alt"] = 0.0
    prob["OD_part_pwr.PC"] = 1.0
    with _quiet():
        prob.run_model()
    r = _read_point(prob, "OD_part_pwr")
    r["ei_nox_gasturb"] = float(ei_nox_gasturb(r["p3_kPa"], r["t3_K"]))
    r["fuel_ratio_to_eedb"] = r["wfuel_kg_s"] / eedb_fuel_kg_s
    r["ei_ratio_to_eedb"] = r["ei_nox_gasturb"] / eedb_ei
    return r


# ---------------------------------------------------------------------------------------------------------------
# 3. Cruise NOx along the SimBrief profile
# ---------------------------------------------------------------------------------------------------------------
def build_engine_deck(prob, profile: dict, perf: dict, n_engines: int = 2, n_thrust: int = 3) -> dict:
    """
    Run the pyCycle engine at the conditions of the profile. Legs with the same flight level and Mach are grouped; for
    each group the engine is run at `n_thrust` thrust values spanning the thrust that the Poll-Schumann model asks of
    that group, and T3, P3 and fuel flow are interpolated in thrust inside it.

    profile : the cruise profile (route_profile.cruise_profile_from_simbrief)
    perf    : the output of aircraft_performance.cruise_fuel_along_profile for that profile (needs thrust_N)
    Returns a dict with per-leg arrays t3_K, p3_kPa, wfuel_kg_s (pyCycle's own fuel flow, per engine) and fn_N.
    """
    fl, mach = np.asarray(profile["fl"], float), np.asarray(profile["mach"], float)
    thrust = np.asarray(perf["thrust_N"], float) / n_engines          # per engine
    # ISA deviation of every leg, from the OFP temperature
    import aircraft_performance as ap
    d_t = np.asarray(profile["T_K"], float) - ap.isa_temperature(np.asarray(profile["p_pa"], float))
    n = len(fl)
    t3, p3, wf = np.zeros(n), np.zeros(n), np.zeros(n)
    keys = sorted({(float(a), round(float(b), 3)) for a, b in zip(fl, mach)})
    for f, m in keys:
        idx = np.where((fl == f) & (np.round(mach, 3) == m))[0]
        lo, hi = thrust[idx].min(), thrust[idx].max()
        grid = np.linspace(lo, hi, n_thrust) if hi - lo > 50.0 else np.array([0.5 * (lo + hi)])
        dt_mean = float(d_t[idx].mean())
        pts = [engine_point(prob, m, f * 100.0, fn, dt_mean) for fn in grid]
        for i in idx:
            if len(grid) == 1:
                t3[i], p3[i], wf[i] = pts[0]["t3_K"], pts[0]["p3_kPa"], pts[0]["wfuel_kg_s"]
            else:
                t3[i] = np.interp(thrust[i], grid, [p["t3_K"] for p in pts])
                p3[i] = np.interp(thrust[i], grid, [p["p3_kPa"] for p in pts])
                wf[i] = np.interp(thrust[i], grid, [p["wfuel_kg_s"] for p in pts])
    return dict(t3_K=t3, p3_kPa=p3, wfuel_kg_s=wf, fn_N=thrust)


def cruise_nox(profile: dict, perf: dict, deck: dict, n_engines: int = 2, humidity: float = HUMIDITY_AUTHORS,
               ei_scale: float = 1.0) -> dict:
    """
    NOx emitted over the cruise legs.
        EI_leg   = ei_scale * GasTurb(P3, T3)                 [g/kg fuel]
        NOx_leg  = EI_leg * fuel_leg / 1000                   [kg]    with fuel_leg from the Poll-Schumann model
    `ei_scale` is a calibration factor (default 1, i.e. none). Returns the per-leg arrays and the totals; the
    pyCycle engine's own fuel flow is used for a consistency check against the aircraft model, not for the NOx.
    """
    dur = np.asarray(profile["duration_s"], float)
    fuel_ps = np.asarray(perf["fuel_flow_kg_s"], float) * dur           # [kg] per leg, whole aircraft
    ei = ei_scale * ei_nox_gasturb(deck["p3_kPa"], deck["t3_K"], humidity)
    nox_kg = ei * fuel_ps / 1000.0
    fuel_cycle = deck["wfuel_kg_s"] * n_engines * dur
    return dict(ei_g_kg=ei, nox_kg_leg=nox_kg, fuel_ps_kg_leg=fuel_ps,
                nox_kg=float(nox_kg.sum()), fuel_ps_kg=float(fuel_ps.sum()), fuel_cycle_kg=float(fuel_cycle.sum()),
                ei_mean_g_kg=float(nox_kg.sum() / fuel_ps.sum() * 1000.0))
