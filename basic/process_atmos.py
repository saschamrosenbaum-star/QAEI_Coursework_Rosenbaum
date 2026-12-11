"""
process_atmos.py
----------------
Turn model output (volume mixing ratios, air mass, population) into real-world
quantities: burden, column density and population-weighted exposure.
"""

from __future__ import annotations

import numpy as np

M_AIR = 28.97          # g/mol, molar mass of dry air
M_O3 = 48.0            # g/mol
M_AIR_KG = 0.02897     # kg/mol, dry air (use with kg air mass)
N_A = 6.022e23         # molecules / mol
MOLEC_CM2_PER_DU = 2.687e16     # 1 DU in molecules cm-2  (= 4.4615e-4 mol m-2)


def calc_burden_from_mass(species_mass) -> float:
    """
    Total mass (kg) of ANY species when the model already reports its mass per cell:
    a plain sum over every cell and level.

        burden = sum_cells m_x(cell)

    species_mass : kg of the species in each cell, any shape (e.g. `mean_global_O3` in the npz files;
                   works equally for another species' mass array).
    Returns kg (float64 accumulation; the input is float32). Report in Gg (1e6 kg).
    The airline's change = burden(perturbed) - burden(baseline) (scale the difference).
    """
    return float(np.sum(species_mass, dtype=np.float64))


def calc_burden(vv, air_mass, molar_mass: float, molar_mass_air: float = M_AIR) -> float:
    """
    Same total, from a volume mixing ratio (netCDF output, e.g. SpeciesConcVV_O3 and Met_AD).

        burden = sum_i [ chi_x(i) * m_a(i) ] * (M_x / M_a)

    vv         : mixing ratio, mol/mol, every cell
    air_mass   : kg of air in each cell, same shape
    molar_mass : species molar mass, SAME UNITS as molar_mass_air (g/mol; O3 = 48.0)
    Returns kg. Equivalent to calc_burden_from_mass(vv * air_mass * molar_mass / molar_mass_air).
    """
    species_mass = np.asarray(vv, dtype=np.float64) * np.asarray(air_mass, dtype=np.float64) \
        * (molar_mass / molar_mass_air)
    return calc_burden_from_mass(species_mass)


def calc_column(vv, air_mass, area, molar_mass_air: float = M_AIR_KG):
    """
    Column density (molecules cm-2) of a species in every horizontal cell, from a mixing ratio.

        column = sum_over_levels[ chi * m_a ] * N_A / M_a / (A * 1e4)

    vv       : mixing ratio (mol/mol), LEVEL AXIS FIRST (e.g. [lev, face, y, x])
    air_mass : kg of air per cell, same shape;   area : cell area in m2 (horizontal shape)
    molar_mass_air : kg/mol (0.02897).
    Returns an array with the level axis summed out. Divide by MOLEC_CM2_PER_DU for DU
    (a change is usually quoted in mDU).
    """
    air_mass = np.asarray(air_mass, dtype=np.float64)
    mol_air = np.sum(np.asarray(vv, dtype=np.float64) * air_mass, axis=0) / molar_mass_air
    return mol_air * N_A / (np.asarray(area, dtype=np.float64) * 1e4)


def calc_column_from_mass(species_mass, area, molar_mass: float = M_O3 / 1000.0):
    """
    Column density (molecules cm-2) from the species mass per cell (kg), level axis first.
    molar_mass in kg/mol (default O3 = 0.048). Same result as calc_column for consistent inputs.
    """
    mass_per_cell = np.sum(np.asarray(species_mass, dtype=np.float64), axis=0)
    return mass_per_cell / molar_mass * N_A / (np.asarray(area, dtype=np.float64) * 1e4)


def load_population(path) -> np.ndarray:
    """Population per cell (people) on the C48 grid, shape [face, y, x] (variable `pop`)."""
    import xarray as xr
    with xr.open_dataset(path) as ds:
        return np.squeeze(ds["pop"].values).astype(np.float64)


def calc_exposure(concentration, population) -> float:
    """
    Population-weighted mean of a surface field.

        exposure = sum_ij P_ij * dchi_ij / sum_ij P_ij

    concentration : the CHANGE in surface concentration (perturbed - baseline), same shape as population
    population    : people per cell on the SAME grid (Population_2015_c48.nc, pre-gridded GPWv4)
    Returns a scalar in the same units as `concentration`.
    """
    c = np.asarray(concentration, dtype=np.float64)
    p = np.asarray(population, dtype=np.float64)
    if c.shape != p.shape:
        raise ValueError(f"shape mismatch: concentration {c.shape} vs population {p.shape}")
    return float(np.sum(p * c) / np.sum(p))


def calc_exposure_O3(delta_o3_vv, population) -> float:
    """
    Population-weighted mean surface-ozone change in pptv (input in mol/mol; 1 mol/mol = 1e12 pptv).
    """
    return calc_exposure(delta_o3_vv, population) * 1e12


def calc_exposure_PM(delta_pm_ug_m3, population) -> float:
    """
    Population-weighted mean surface PM2.5 change in ng m-3 (input in ug m-3; 1 ug m-3 = 1000 ng m-3).
    """
    return calc_exposure(delta_pm_ug_m3, population) * 1e3
