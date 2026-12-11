# QAEI coursework: environmental impact of a legacy airline (ATLANTIC, LHR–BOS)

Code for the QAEI coursework. It estimates the climate, air-quality (health) and monetary impact of one airline route: an A321neo flying London Heathrow to Boston, 730 flights a year. The same chain is run twice, once with **basic** methods and once with an **advanced** method for the emissions, and for two fuels (conventional jet fuel and a sulphur-free SAF).

## What the code does

```
flight emissions  ->  atmospheric response  ->  climate + contrails  ->  health  ->  money
(fuel, CO2, NOx,      (ozone and PM2.5 from    (CO2e, GWP100)           (deaths)    (USD, GBP,
 nvPM)                 supplied GEOS-Chem                                            per seat-km)
                       runs, scaled by NOx)
```

- **Basic method** (`basic/`): cruise fuel burn and emissions from a simple mission and emission indices from the engine certification data. The atmospheric response comes from the supplied GEOS-Chem output, scaled linearly with the airline's NOx. Contrails come from the supplied pyContrails energy-forcing data. Health impacts use concentration–response functions, and impacts are valued with a value of a statistical life and a social cost of carbon. It also runs the SAF scenario (no sulphur, 50% fewer particles, 5% less NOx, twice the fuel price) and writes the cost–benefit comparison and maps.
- **Advanced method** (`advanced/`): replaces the emissions step with a more detailed one, then pushes the result through the same chain.
  - Fuel burn: a Poll–Schumann performance model flown along a SimBrief flight plan (`route_profile.py`, `aircraft_performance.py`).
  - NOx: a pyCycle engine model gives combustor conditions, from which an empirical correlation gives the NOx emission index (`engine_nox.py`, `pycycle_hbtf.py`).
  - nvPM: the MEEM method scales the certified particle emissions to cruise (`meem_nvpm.py`).
  - Chain and uncertainty (`chain_advanced.py`): basic-versus-advanced comparison and a Monte Carlo over the advanced-method inputs.

## Layout

```
basic/       main.py plus modules for emissions, climate, contrails, health, monetisation, maps
advanced/    main_advanced.py plus the advanced emissions modules and chain_advanced.py
             data/engine_deck.csv   cached pyCycle engine results (so pyCycle is not needed to re-run)
             Results_Advanced/      outputs of the advanced run
basic/Results_Basic/                outputs of the basic run
```

## Input data

The scripts take one data directory, which must contain what the coursework supplied:

- `GC_Output/` (GEOS-Chem results)
- `ATLANTIC.nc` (emissions file)
- the contrail files `ATLANTIC_01.npz` … `ATLANTIC_12.npz` (in the directory or one folder below it)

## Running

Python 3 with `numpy`, `scipy`, `pandas`, `xarray`, `netCDF4`, `matplotlib` and `cartopy`.

```bash
# basic method (also the SAF scenario, cost-benefit and the three maps)
python3 basic/main.py path/to/data

# advanced method (fuel, NOx, nvPM, comparison with basic, uncertainty)
python3 advanced/main_advanced.py path/to/data
```

Outputs go to `basic/Results_Basic/` and `advanced/Results_Advanced/`:

- `numerical.dat`: the requested results (fuel, emissions, ozone, deaths, CO2e, contrails, monetary value)
- `numerical_SAF.dat` and `SAF_cost_benefit.dat`: the SAF scenario and its cost–benefit
- `Fuelburn.png`, `Ozone.png`, `PM.png`: maps
- `chain_comparison.dat`, `uncertainty.dat`, `uncertainty_total_cost.png` and others: advanced results

The advanced run reads the cached `advanced/data/engine_deck.csv`. Rebuilding it needs the engine model in `pycycle_hbtf.py`, which in turn needs `openmdao` and pyCycle installed **from its git repository** (`pip install git+https://github.com/OpenMDAO/pyCycle.git`); the package of the same name on PyPI is a different one.
