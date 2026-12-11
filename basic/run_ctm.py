"""
run_ctm.py
----------
Atmospheric response to the airline's NOx: a "perturbed" and a "baseline" state.

BASIC method: no model is run. GC_Output holds pre-calculated annual-mean GEOS-Chem
results from a simulation that emitted 28.1 Gg NOx/yr (as NO2) on the airline's route,
plus a baseline run without it. The airline's own (much smaller) NOx is applied by
scaling the perturbation linearly:

    scale = NOx_airline / 28.1 Gg           e.g. 4 x 365.25 x 935 kg / 28.1e6 kg = 0.0487
    field_perturbed = baseline + scale * (case - baseline)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

REF_NOX_KG = 28.1e6      # 28.1 Gg of NOx (as NO2) in the pre-calculated simulation
DAYS_PER_YEAR = 365.25   # convention used in the tutorial


def calc_scale_factor(nox_kg_per_year: float, ref_nox_kg: float = REF_NOX_KG) -> float:
    """Ratio of the airline's annual NOx (kg, NO2 basis) to the simulated 28.1 Gg."""
    return nox_kg_per_year / ref_nox_kg


