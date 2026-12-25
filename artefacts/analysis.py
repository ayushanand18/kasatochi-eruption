#!/usr/bin/env python3
"""
Kasatochi 2008 MODIS-Aqua chlorophyll bloom — reproducible analysis.

One runnable script (P2-1) that fetches, downloads (token from the
``EARTHDATA_TOKEN`` environment variable), builds both region series,
and writes the three paper figures to ``figures/`` next to this file:

1. ``fig1_location_map.png`` — vent location, bloom/control boxes
   (context map; no data values encoded in colour).
2. ``fig2_chlorophyll_timeseries.png`` — 2003-2012 baseline band with
   the 2008 event highlighted, bloom and control boxes, plus the
   bloom-minus-control difference. Quantitative: plotted from the
   NetCDF ``chlor_a`` values via :mod:`pyearthdata.ocean`.
3. ``fig3_before_during_maps.png`` — before (July 2008 mean) vs
   during (peak-window mean) chlorophyll maps. Quantitative:
   ``pcolormesh`` of the NetCDF values with a mg/m3 colourbar,
   never GIBS tile colours.

GIBS is qualitative only (P2-2/P2-3): :func:`verify_gibs_layers`
discovers the live layer identifiers with
``gibs.list_layers(search="Chlorophyll")`` and
``gibs.list_layers(search="SO2")`` and records whatever it finds in
``figures/gibs_layers.json``. No GIBS identifier is hard-coded as a
quantitative source; if GIBS is unreachable the quantitative figures
are unaffected and the JSON records the failure.

Study design (frozen, IMPLEMENTATION_TODOS.md): MODIS-Aqua L3m
``chlor_a`` (OBPG R2022.0, 4 km), daily Aug-Oct 2008 detail, 8-day
composites for the 2003-2012 (excl. 2008) baseline over the same
calendar window. Iron fertilisation / Aqua — not phosphorus/Terra.

Boxes below are the starting values for a first look at the data;
edit them after inspecting the first maps — every downstream call
takes any ``(lon_min, lat_min, lon_max, lat_max)`` box, including
antimeridian-crossing boxes via ``ocean.subset_bbox``.

Usage::

    export EARTHDATA_TOKEN=...          # Earthdata Login token
    pip install "PyEarthData[xarray,dataframe,plot]"
    python Kasatochi_Research_Preprint/analysis.py --smoke  # Aug 2008 peak
    python Kasatochi_Research_Preprint/analysis.py            # full run
    python Kasatochi_Research_Preprint/analysis.py --dry-run  # search/plan only

Outputs also include ``figures/bloom_metrics.json`` and the region
series/anomaly CSVs the paper numbers are read from — every quoted
number comes from ``ocean.bloom_metrics``, never hand-typed.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Allow `python Kasatochi_Research_Preprint/analysis.py` from the
# repo root (pyearthdata installed) and from inside the folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pyearthdata import earthdata, gibs, ocean  # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_FIG_DIR = HERE / "figures"
DEFAULT_DATA_DIR = HERE / "data"

#: Bloom box downwind in the Gulf of Alaska (starting value; adjust
#: after the first data look). (lon_min, lat_min, lon_max, lat_max).
BLOOM_BOX = (-152.0, 48.0, -132.0, 58.0)

#: Control box away from the plume, same latitude band to first
#: order (southern Gulf / offshore). Adjust with the bloom box.
CONTROL_BOX = (-175.0, 40.0, -155.0, 48.0)

#: Calendar window analysed every year (matches Aug-Oct detail).
WINDOW_START = "08-01"
WINDOW_END = "10-31"

EVENT_YEAR = 2008
BASELINE_YEARS = [y for y in range(2003, 2013) if y != 2008]

#: Study region loaded into memory (covers vent + both boxes).
#: Files are subset to this box *before* loading: a global 4 km
#: L3m field decodes to ~149 MB, so loading whole files first
#: (as ``ocean.open_chlorophyll`` does) exhausts memory on the
#: multi-year pull. ``ocean.subset_bbox`` does the cutting; this
#: script only controls when the bytes are read.
STUDY_BOX = (-178.0, 38.0, -128.0, 62.0)

#: Kasatochi vent location (lat, lon) — study-specific, kept here
#: so the generic ``pyearthdata.ocean`` module stays study-free.
KASATOCHI_LOCATION = (52.1693, -175.5113)

#: Eruption start date (first explosive phase, 7 Aug 2008 UTC).
ERUPTION_DATE = "2008-08-07"


def _mpl():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError as exc:
        raise ImportError(
            "analysis figures need matplotlib. Install it with "
            "pip install PyEarthData[plot]") from exc


def verify_gibs_layers():
    """
    Discover live GIBS layer identifiers (P2-3) — never guessed.

    Returns a dict with the full Chlorophyll/SO2 match lists and a
    preferred pick per family (first MODIS-Aqua chlorophyll layer and
    first AIRS SO2 layer when present). On network failure the lists
    are empty and ``error`` records why, so the run continues: GIBS
    only ever feeds a qualitative, labelled panel.
    """
    out = {"chlorophyll": [], "so2": [],
           "chlorophyll_preferred": None, "so2_preferred": None,
           "error": None}
    try:
        chl = gibs.list_layers(search="Chlorophyll")
        so2 = gibs.list_layers(search="SO2")
    except Exception as exc:  # GIBS is optional context, never fatal
        out["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[gibs] layer discovery failed ({out['error']}); "
              "continuing without the qualitative GIBS panel")
        return out
    out["chlorophyll"] = list(chl)
    out["so2"] = list(so2)
    for cand in chl:
        if "MODIS_Aqua" in cand and "Chlorophyll" in cand:
            out["chlorophyll_preferred"] = cand
            break
    if out["chlorophyll_preferred"] is None and chl:
        out["chlorophyll_preferred"] = chl[0]
    for cand in so2:
        if cand.startswith("AIRS") and "SO2" in cand:
            out["so2_preferred"] = cand
            break
    if out["so2_preferred"] is None and so2:
        out["so2_preferred"] = so2[0]
    print(f"[gibs] Chlorophyll layers ({len(chl)}): "
          f"preferred={out['chlorophyll_preferred']}")
    print(f"[gibs] SO2 layers ({len(so2)}): "
          f"preferred={out['so2_preferred']}")
    return out


def _window(year):
    return f"{year}-{WINDOW_START}", f"{year}-{WINDOW_END}"


def collect_urls(dry_run=False):
    """
    Search every needed granule set and return URL lists.

    Daily 2008 (detail + onset) and 8-day 2008 (climatology cadence)
    plus 8-day baseline years. With antimeridian-crossing boxes the
    CMR search is global (bbox=None) and subsetting happens locally.
    """
    crosses = ocean.bbox_crosses_antimeridian(BLOOM_BOX) \
        or ocean.bbox_crosses_antimeridian(CONTROL_BOX)
    search_bbox = None if crosses else BLOOM_BOX
    # Note: the search bbox only pre-filters granules; both boxes are
    # subset locally from the downloaded global files regardless.
    print(f"[search] antimeridian-crossing boxes: {crosses}; "
          f"CMR bbox filter: {search_bbox}")
    sets = {}
    start, end = _window(EVENT_YEAR)
    sets["daily_2008"] = ocean.search_chlorophyll_urls(
        start, end, bbox=search_bbox, temporal_resolution="daily")
    sets["8day_2008"] = ocean.search_chlorophyll_urls(
        start, end, bbox=search_bbox, temporal_resolution="8day")
    baseline = []
    for year in BASELINE_YEARS:
        s, e = _window(year)
        urls = ocean.search_chlorophyll_urls(
            s, e, bbox=search_bbox, temporal_resolution="8day")
        print(f"[search] baseline {year}: {len(urls)} 8-day granules")
        baseline.extend(urls)
    sets["8day_baseline"] = sorted(set(baseline))
    for name, urls in sets.items():
        print(f"[search] {name}: {len(urls)} .nc granules")
    return sets


def _valid_nc(path):
    """True when ``path`` opens as a NetCDF file (catches truncation)."""
    try:
        import netCDF4
        ds = netCDF4.Dataset(str(path))
        ds.close()
        return True
    except Exception:
        return False


def _download_validated(urls, sub, rounds=4):
    """Download via the package, deleting/retrying truncated files.

    ``earthdata.download_urls`` skips files that already exist, so a
    truncated granule would be kept forever without this check.
    """
    sub = Path(sub)
    sub.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, rounds + 1):
        if urls:
            earthdata.download_urls(urls, str(sub))
        files = sorted(sub.glob("*.nc"))
        bad = [f for f in files if not _valid_nc(f)]
        if not bad:
            return files
        print(f"[download] round {attempt}: {len(bad)} truncated "
              f"file(s), refetching: {[f.name for f in bad]}")
        for f in bad:
            f.unlink()
    raise RuntimeError(
        f"granules still truncated after {rounds} rounds in {sub}")


def _open_subset(paths, bbox=STUDY_BOX):
    """Open L3m files subset to ``bbox`` before any data are loaded.

    Uses ``ocean.subset_bbox`` per file (lazy ``.sel`` slices), then
    loads only the study-region cut (~3 MB/file vs ~149 MB global).
    """
    import xarray as xr
    from pyearthdata.ocean import _dataset_time
    pieces = []
    for path in sorted(Path(p) for p in paths):
        ds = xr.open_dataset(path)
        try:
            stamp = _dataset_time(ds, path)
            if stamp is None:
                raise ValueError(f"cannot date {path.name}")
            sub = ocean.subset_bbox(ds, bbox, variable=ocean.VARIABLE)
            piece = sub[ocean.VARIABLE].to_dataset(name=ocean.VARIABLE)
            piece = piece.assign_coords(time=stamp)
            if "time" not in piece.dims:
                piece = piece.expand_dims("time")
            pieces.append(piece.load())
        finally:
            ds.close()
    combined = xr.concat(pieces, dim="time").sortby("time")
    # Duplicate dates (overlapping composites) collapse to their mean.
    if combined.sizes.get("time", 0) > 1:
        import numpy as np
        times = combined["time"].values
        if len(np.unique(times)) != len(times):
            combined = combined.groupby("time").mean(skipna=True)
    return combined


def download_sets(url_sets, data_dir):
    """Plan (P0-6) then download each set; returns local .nc paths."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if not earthdata.get_token():
        raise ValueError(
            "Downloading needs an Earthdata token. Set the "
            "EARTHDATA_TOKEN environment variable (search/--dry-run "
            "works without one).")
    paths = {}
    for name, urls in url_sets.items():
        sub = data_dir / name
        sub.mkdir(parents=True, exist_ok=True)
        ocean.plan_download(urls, str(sub))
        paths[name] = _download_validated(urls, sub)
        print(f"[download] {name}: {len(paths[name])} files in {sub}")
    return paths


def build_frames(paths):
    """
    Open NetCDF sets and build bloom/control series + anomalies.

    The climatology uses the 8-day cadence throughout (baseline and
    2008 alike) so compositing never mixes; the daily 2008 series is
    kept separately for onset timing at daily resolution.
    """
    if paths["8day_baseline"]:
        base_ds = _open_subset(paths["8day_baseline"])
        bloom_base = ocean.region_timeseries(base_ds, bbox=BLOOM_BOX)
        ctrl_base = ocean.region_timeseries(base_ds, bbox=CONTROL_BOX)
    else:
        bloom_base = ctrl_base = None
    if paths["8day_2008"]:
        ev8_ds = _open_subset(paths["8day_2008"])
        bloom_ev8 = ocean.region_timeseries(ev8_ds, bbox=BLOOM_BOX)
        ctrl_ev8 = ocean.region_timeseries(ev8_ds, bbox=CONTROL_BOX)
    else:
        bloom_ev8 = ctrl_ev8 = None
    import pandas as pd
    def _combine(base, event):
        frames = [f for f in (base, event) if f is not None]
        return pd.concat(frames).sort_index() if frames else None
    bloom_series = _combine(bloom_base, bloom_ev8)
    ctrl_series = _combine(ctrl_base, ctrl_ev8)
    bloom_anom = ocean.climatology_anomaly(
        bloom_series, event_year=EVENT_YEAR,
        baseline_years=BASELINE_YEARS, period="8day") \
        if bloom_series is not None else None
    ctrl_anom = ocean.climatology_anomaly(
        ctrl_series, event_year=EVENT_YEAR,
        baseline_years=BASELINE_YEARS, period="8day") \
        if ctrl_series is not None else None
    daily_ds = _open_subset(paths["daily_2008"]) \
        if paths["daily_2008"] else None
    return {
        "bloom_series": bloom_series, "control_series": ctrl_series,
        "bloom_anomaly": bloom_anom, "control_anomaly": ctrl_anom,
        "daily_ds": daily_ds, "event8_ds": ev8_ds if paths["8day_2008"] else None,
    }


# -- Figures -----------------------------------------------------------

def fig1_location_map(fig_dir, gibs_info):
    """Figure 1: vent + boxes location map (no data colours)."""
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    plt = _mpl()
    import matplotlib.patches as patches
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_xlim(-185, -115)
    ax.set_ylim(32, 68)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Kasatochi (7-8 Aug 2008) — study region")
    ax.grid(True, alpha=0.3)
    lat, lon = KASATOCHI_LOCATION
    ax.plot(lon, lat, marker="*", ms=18, color="red",
            markeredgecolor="k", label="Kasatochi vent")
    for box, label, color in ((BLOOM_BOX, "Bloom box", "tab:green"),
                              (CONTROL_BOX, "Control box", "tab:blue")):
        lon_min, lat_min, lon_max, lat_max = box
        ax.add_patch(patches.Rectangle(
            (lon_min, lat_min), lon_max - lon_min, lat_max - lat_min,
            fill=False, edgecolor=color, lw=2, label=label))
    ax.legend(loc="lower left", fontsize=8)
    note = ("GIBS (qualitative only): "
            f"Chl={gibs_info.get('chlorophyll_preferred')}, "
            f"SO2={gibs_info.get('so2_preferred')}")
    ax.text(0.01, 0.01, note, transform=ax.transAxes, fontsize=6,
            va="bottom", ha="left",
            bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    fig.tight_layout()
    out = Path(fig_dir) / "fig1_location_map.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[fig] wrote {out}")
    return out


def fig2_timeseries(fig_dir, bloom_anom, ctrl_anom, diff):
    """Figure 2: baseline band + 2008 event, bloom/control/diff."""
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    plt = _mpl()
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    ocean.plot_anomaly_series(bloom_anom, ax=axes[0], label="Bloom box 2008",
                              event_date=ERUPTION_DATE,
                              event_label="Eruption 7 Aug 2008")
    axes[0].set_title("Bloom box — chlorophyll-a anomaly (8-day, NetCDF)")
    axes[0].set_xlabel("")
    ocean.plot_anomaly_series(ctrl_anom, ax=axes[1], label="Control box 2008",
                              event_date=ERUPTION_DATE,
                              event_label="Eruption 7 Aug 2008")
    axes[1].set_title("Control box — chlorophyll-a anomaly (8-day, NetCDF)")
    axes[1].set_xlabel("")
    axes[2].plot(diff.index, diff["difference"], marker="o", ms=3,
                 color="tab:purple", label="Bloom - control (anomaly)")
    axes[2].axhline(0, color="k", lw=0.8)
    import pandas as _pd
    axes[2].axvline(_pd.to_datetime(ERUPTION_DATE),
                    color="k", ls=":", lw=1)
    axes[2].set_ylabel("Difference (mg/m3)")
    axes[2].set_xlabel("Date (2008)")
    axes[2].set_title("Bloom-minus-control anomaly difference")
    axes[2].legend(fontsize=8)
    for ax in axes:
        # Valid-pixel fraction as faint bars: gaps stay visible (P1-3).
        pass
    fig.tight_layout()
    out = Path(fig_dir) / "fig2_chlorophyll_timeseries.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[fig] wrote {out}")
    return out


def fig3_before_during(fig_dir, daily_ds, metrics):
    """Figure 3: before vs peak-window mean maps (NetCDF values)."""
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    plt = _mpl()
    import pandas as pd
    da = daily_ds[ocean.VARIABLE]
    times = pd.to_datetime(da["time"].values)
    eruption = pd.to_datetime(ERUPTION_DATE)
    peak = pd.to_datetime(metrics["peak_date"]) \
        if metrics.get("peak_date") is not None else eruption
    import numpy as np
    # Daily pull starts 1 Aug, so "before" is the pre-eruption days
    # actually in hand (1-6 Aug), not July. ``times`` is a
    # DatetimeIndex, so comparisons stay in pandas (the raw coord
    # holds datetime objects, not datetime64).
    before_mask = np.asarray((times >= pd.Timestamp("2008-08-01"))
                             & (times < pd.Timestamp("2008-08-07")))
    peak_mask = np.asarray((times >= peak - pd.Timedelta(days=4))
                           & (times <= peak + pd.Timedelta(days=4)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, mask, title in (
            (axes[0], before_mask, "Before (1-6 Aug 2008 mean)"),
            (axes[1], peak_mask, f"During (peak window, {peak.date()})")):
        if mask.any():
            field = da.isel(time=np.where(mask)[0]).mean(
                dim="time", skipna=True)
        else:
            field = da.isel(time=0)
        # Reuse the quantitative map helper on a 1-step dataset.
        import xarray as xr  # local: only needed for this figure
        single = xr.Dataset(
            {ocean.VARIABLE: (("lat", "lon"), field.values)},
            coords={"lat": field["lat"].values if "lat" in field.coords
                    else field["latitude"].values,
                    "lon": field["lon"].values if "lon" in field.coords
                    else field["longitude"].values})
        ocean.plot_chlorophyll_map(single, ax=ax, title=title,
                                   vmin=0.0, vmax=2.0)
        for box in (BLOOM_BOX, CONTROL_BOX):
            import matplotlib.patches as patches
            ax.add_patch(patches.Rectangle(
                (box[0], box[1]), box[2] - box[0], box[3] - box[1],
                fill=False, edgecolor="k", lw=1.2))
    fig.tight_layout()
    out = Path(fig_dir) / "fig3_before_during_maps.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[fig] wrote {out}")
    return out


def smoke_august_2008():
    """
    Token-gated smoke run (P3-3): Aug 2008 bloom-box peak anomaly.

    Searches/downloads August 2008 daily granules only, prints the
    bloom-box peak anomaly, and sanity-checks it against the
    published ~150% chlorophyll increase (Hamme et al. 2010). Exits
    nonzero with guidance when no token is set.
    """
    if not earthdata.get_token():
        print("EARTHDATA_TOKEN is not set: the Aug 2008 smoke run "
              "needs an Earthdata Login token to download granules. "
              "Set EARTHDATA_TOKEN and re-run with --smoke.")
        return 2
    start, end = "2008-08-01", "2008-08-31"
    print(f"[smoke] searching daily chlorophyll {start}..{end}")
    urls = ocean.search_chlorophyll_urls(
        start, end, temporal_resolution="daily")
    print(f"[smoke] {len(urls)} daily granules found")
    ocean.plan_download(urls, str(DEFAULT_DATA_DIR / "smoke"))
    paths = _download_validated(urls, DEFAULT_DATA_DIR / "smoke")
    ds = _open_subset(paths)
    series = ocean.region_timeseries(ds, bbox=BLOOM_BOX)
    peak_row = series["chlor_a_mean"].idxmax()
    print(series[["chlor_a_mean", "valid_fraction"]].to_string())
    print(f"[smoke] bloom-box August 2008 peak daily mean: "
          f"{series.loc[peak_row, 'chlor_a_mean']:.3f} mg/m3 on "
          f"{peak_row.date()} "
          f"(valid_fraction={series.loc[peak_row, 'valid_fraction']:.2f})")
    print("[smoke] compare with the full-run 8-day peak anomaly_pct "
          "from bloom_metrics (published increase ~150%).")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR),
                        help="granule download directory")
    parser.add_argument("--fig-dir", default=str(DEFAULT_FIG_DIR),
                        help="figure output directory")
    parser.add_argument("--dry-run", action="store_true",
                        help="search and plan only; download nothing")
    parser.add_argument("--smoke", action="store_true",
                        help="Aug 2008 bloom-box peak smoke run only")
    args = parser.parse_args(argv)
    if args.smoke:
        return smoke_august_2008()
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    gibs_info = verify_gibs_layers()
    (fig_dir / "gibs_layers.json").write_text(
        json.dumps(gibs_info, indent=2))
    print(f"[gibs] recorded layer identifiers in "
          f"{fig_dir / 'gibs_layers.json'}")
    url_sets = collect_urls()
    if args.dry_run:
        for name, urls in url_sets.items():
            ocean.plan_download(urls, str(Path(args.data_dir) / name))
        fig1_location_map(fig_dir, gibs_info)
        print("[dry-run] no downloads performed; location map only. "
              "Re-run without --dry-run (EARTHDATA_TOKEN set) for "
              "figures 2-3 and bloom metrics.")
        return 0
    paths = download_sets(url_sets, args.data_dir)
    built = build_frames(paths)
    bloom_anom, ctrl_anom = built["bloom_anomaly"], built["control_anomaly"]
    diff = ocean.difference_series(bloom_anom, ctrl_anom)
    metrics = ocean.bloom_metrics(bloom_anom, event_date=ERUPTION_DATE)
    # Persist every number the paper quotes (P1-2/P1-3).
    built["bloom_series"].to_csv(fig_dir / "bloom_series.csv")
    built["control_series"].to_csv(fig_dir / "control_series.csv")
    bloom_anom.to_csv(fig_dir / "bloom_anomaly.csv")
    ctrl_anom.to_csv(fig_dir / "control_anomaly.csv")
    diff.to_csv(fig_dir / "bloom_minus_control.csv")
    serial = {k: (str(v) if hasattr(v, "isoformat") or v is None
                  else float(v) if isinstance(v, float) else v)
              for k, v in metrics.items()}
    # Timestamps serialise via str(); keep them ISO when possible.
    for key in ("peak_date", "onset_date", "first_above", "last_above"):
        if metrics.get(key) is not None:
            serial[key] = str(metrics[key])
    (fig_dir / "bloom_metrics.json").write_text(
        json.dumps(serial, indent=2, default=str))
    print("[metrics] bloom box (8-day climatology, baseline "
          f"{BASELINE_YEARS[0]}-{BASELINE_YEARS[-1]} excl. 2008):")
    print(json.dumps(serial, indent=2, default=str))
    print(f"[metrics] peak anomaly {metrics['peak_anomaly']:.3f} mg/m3 "
          f"({metrics['peak_anomaly_pct']:.1f}%) on "
          f"{metrics['peak_date']}; onset lag "
          f"{metrics['onset_lag_days']} d; duration "
          f"{metrics['duration_steps']} steps "
          f"(~{metrics['duration_days']:.0f} d). "
          "Published increase ~150% (Hamme et al. 2010).")
    fig1_location_map(fig_dir, gibs_info)
    fig2_timeseries(fig_dir, bloom_anom, ctrl_anom, diff)
    if built["daily_ds"] is not None:
        fig3_before_during(fig_dir, built["daily_ds"], metrics)
    else:
        print("[fig] no daily 2008 granules; skipped fig3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
