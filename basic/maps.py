"""
maps.py
-------
The three maps (cartopy):  Fuelburn.png, Ozone.png, PM.png.

  Fuelburn.png : annual cruise fuel burned in each 1 x 1 deg cell, kg km-2        (grid_mission.grid_emissions)
  Ozone.png    : change in surface ozone, pptv, scaled to the airline             (GC_Output, cubed-sphere C48)
  PM.png       : change in surface PM2.5, ng m-3, scaled to the airline

GEOS-Chem output lives on the C48 cubed-sphere grid (6 faces x 48 x 48). Mapped to a regular
1 x 1 deg lat-lon grid by nearest neighbour (each map cell takes the value of the nearest cubed-sphere cell centre)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
import numpy as np
import xarray as xr
import cartopy.crs as ccrs

from grid_mission import calc_waypoints, grid_emissions


def cs_to_latlon(field, lat, lon, dlat: float = 1.0, chunk: int = 4000):
    """
    Regrid a cubed-sphere field [6, 48, 48] to a regular lat-lon grid (nearest neighbour, display only).

    lat, lon : cell-centre coordinates [6, 48, 48] in degrees (lon may be 0..360).
    Returns (lat_edges, lon_edges, grid[n_lat, n_lon]) with edges -90..90 and -180..180.
    """
    lat_c = np.arange(-90 + dlat / 2, 90, dlat)
    lon_c = np.arange(-180 + dlat / 2, 180, dlat)
    LAT, LON = np.meshgrid(np.radians(lat_c), np.radians(lon_c), indexing="ij")
    tgt = np.stack([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1).reshape(-1, 3)
    la, lo = np.radians(np.ravel(lat)), np.radians(np.ravel(lon))
    src = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    idx = np.empty(len(tgt), dtype=int)
    for i in range(0, len(tgt), chunk):                      # largest dot product = nearest point on the sphere
        idx[i:i + chunk] = np.argmax(tgt[i:i + chunk] @ src.T, axis=1)
    grid = np.ravel(field)[idx].reshape(LAT.shape)
    return np.arange(-90, 90 + dlat, dlat), np.arange(-180, 180 + dlat, dlat), grid


def plot_map(lat_edges, lon_edges, field, outfile, cbar_label, title, cmap="viridis", norm=None,
             coastlines: bool = True, extent=None):
    """Global map of `field` [n_lat, n_lon] on the given cell edges, saved to `outfile` (dpi 200)."""
    fig = plt.figure(figsize=(11, 5.5))
    ax = plt.axes(projection=ccrs.Robinson())
    if extent is None:
        ax.set_global()
    else:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    mesh = ax.pcolormesh(lon_edges, lat_edges, field, transform=ccrs.PlateCarree(), cmap=cmap, norm=norm,
                         shading="flat", rasterized=True)
    if coastlines:
        ax.coastlines(linewidth=0.5)
    ax.gridlines(draw_labels=False, linewidth=0.3, color="grey", alpha=0.5)
    cb = fig.colorbar(mesh, ax=ax, orientation="horizontal", pad=0.04, shrink=0.7)
    cb.set_label(cbar_label)
    ax.set_title(title)
    fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fuelburn_map(origin, destination, annual_fuel_kg: float, outfile, n_waypoints: int = 2000,
                 coastlines: bool = True):
    """Fuelburn.png: annual cruise fuel (kg) spread along the great circle, per 1 x 1 deg cell, in kg km-2."""
    wp = calc_waypoints(origin, destination, n_waypoints)            # (N, 2) = [lat, lon]
    _, kg_per_km2 = grid_emissions(wp[:, 0], wp[:, 1], annual_fuel_kg)
    lat_e, lon_e = np.arange(-90.0, 91.0), np.arange(-180.0, 181.0)
    data = np.ma.masked_less_equal(kg_per_km2, 0)
    plot_map(lat_e, lon_e, data, outfile, "Annual cruise fuel burn (kg km$^{-2}$)",
             "Fuel burned per 1°x1° cell", cmap="YlOrRd", norm=LogNorm(vmin=data.min(), vmax=data.max()),
             coastlines=coastlines)
    return kg_per_km2


def surface_change_maps(data_dir, scale: float, case_file: str, base_file: str, out_dir,
                        coastlines: bool = True):
    """Ozone.png (pptv) and PM.png (ng m-3): scaled change (case - baseline) in the surface fields."""
    gc = Path(data_dir) / "GC_Output"
    with xr.open_dataset(gc / "c48_grid.nc4") as g:
        lat, lon = g["lat"].values, g["lon"].values
    with np.load(gc / case_file) as case, np.load(gc / base_file) as base:
        d_o3 = scale * (case["mean_sfc_O3"].astype(np.float64) - base["mean_sfc_O3"]) * 1e12   # mol/mol -> pptv
        d_pm = scale * (case["mean_sfc_PM"].astype(np.float64) - base["mean_sfc_PM"]) * 1e3    # ug m-3 -> ng m-3
    out_dir = Path(out_dir)
    for d, name, label, title in [
            (d_o3, "Ozone.png", "Change in surface ozone (pptv)", "Surface ozone change due to the airline"),
            (d_pm, "PM.png", "Change in surface PM$_{2.5}$ (ng m$^{-3}$)", "Surface PM$_{2.5}$ change due to the airline")]:
        lat_e, lon_e, grid = cs_to_latlon(d, lat, lon)
        vmax = float(np.max(np.abs(grid)))
        plot_map(lat_e, lon_e, grid, out_dir / name, label, title, cmap="RdBu_r",
                 norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax), coastlines=coastlines)
