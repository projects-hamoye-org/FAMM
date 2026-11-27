#!/usr/bin/env python3
"""
FAMM weekly detection, as described in the paper (Sec. 2.2, 2.3, 3.9).

For each FAO GAUL first-level region of Ghana, builds the deployment
Sentinel-2 composite (rolling 7/14/30-day medians, two-stage focal fill,
clipped to the region) in Earth Engine, pulls it tile by tile straight into
memory with computePixels, and scores 256 px windows at a 128 px stride,
resized to 224, with MobileNetV3-Large. Windows more than half invalid are
skipped; residual invalid pixels are zero-filled. Detections are attributed
to a region and district with geoBoundaries ADM1/ADM2, flagged for forest
reserves and river distance, and written to data/detections/ (one gzipped
CSV per run, about six months kept) for the dashboard.

Authenticates as whatever Google credentials are active (the service account
via WIF in GitHub Actions, or your own gcloud login locally). Nothing is
exported to Drive or Cloud Storage and no tile is kept on disk.

Usage:
    python pipeline/weekly_detect.py                       # all GAUL regions
    python pipeline/weekly_detect.py --regions "Western,Central"
"""

import argparse
import concurrent.futures as cf
import csv
import datetime
import gzip
import json
import math
import sys
import time
from pathlib import Path

import ee
import geopandas as gpd
import google.auth
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyproj import Transformer
from shapely.geometry import Point, box, shape
from shapely.ops import transform as shp_transform
from shapely.prepared import prep
from torchvision import models

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT         = "famm-472015"
CHECKPOINT_PATH = "models/mobilenetv3_best.pth"
ADM1_PATH       = "deployment/geoBoundaries-GHA-ADM1.geojson"
ADM2_PATH       = "deployment/geoBoundaries-GHA-ADM2.geojson"
DETECTIONS_DIR  = Path("data/detections")   # one gzipped CSV per run, read by the dashboard
RUNS_LOG        = DETECTIONS_DIR / "runs.csv"
RIVERS_PATH     = Path("data/context/rivers.geojson")
RETENTION_DAYS  = 183                       # keep about six months of history

# ── Imagery settings (match deployment/ee_export.py) ─────────────────────────
COUNTRY = "Ghana"
GAUL    = "FAO/GAUL/2015/level1"
BANDS   = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
CRS     = "EPSG:32630"
SCALE   = 10

# ── Context layers, looked up in Earth Engine ────────────────────────────────
# Forest reserves use the paper's filter (Sec. 2.2, 4ForestReserves.js). Only
# the yes/no flag and reserve name are stored: WDPA's terms restrict
# redistributing its polygons.
WDPA   = "WCMC/WDPA/current/polygons"
RIVERS = "WWF/HydroSHEDS/v1/FreeFlowingRivers"
RIVER_SEARCH_M = 20000
RIVER_MAX_ORDER = 6        # HydroSHEDS RIV_ORD: 1 = largest; keep the main network

# ── Model settings (match deployment/deployment_inference.py) ────────────────
CROP_SIZE          = 256   # native window, 2.56 km
NETWORK_INPUT_SIZE = 224   # resized before the stem, as in training
STRIDE             = 128   # 50% overlap
THRESHOLD          = 0.3
MAX_INVALID_FRAC   = 0.5   # skip windows with more than half their pixels missing

# ── Tiling ────────────────────────────────────────────────────────────────────
# Tiles step by TILE px but each request reaches CROP_SIZE - STRIDE px further
# right and down, so overlapping windows run seamlessly across tile edges.
# 1024 px x 11 uint16 bands ≈ 23 MB, under the computePixels response limit.
TILE      = 7 * STRIDE
FETCH     = TILE + CROP_SIZE - STRIDE
TILE_M    = TILE * SCALE
WORKERS   = 8
MAX_IN_FLIGHT = 2 * WORKERS   # tiles requested or waiting to be scored at any time
RETRIES   = 5
MAX_FAILED_FRACTION = 0.05


# ── Earth Engine ──────────────────────────────────────────────────────────────
def init_ee():
    creds, _ = google.auth.default(scopes=[
        "https://www.googleapis.com/auth/earthengine",
        "https://www.googleapis.com/auth/cloud-platform",
    ])
    # High-volume endpoint is the one Google recommends for many parallel
    # automated computePixels requests.
    ee.Initialize(credentials=creds, project=PROJECT,
                  opt_url="https://earthengine-highvolume.googleapis.com")


def gaul_regions():
    return (ee.FeatureCollection(GAUL)
            .filter(ee.Filter.eq("ADM0_NAME", COUNTRY)))


def mask_s2(image, roi):
    """Cloud + NDVI mask, as in deployment/ee_export.py."""
    image_date = image.date()
    cloud_col = (
        ee.ImageCollection("COPERNICUS/S2_CLOUD_PROBABILITY")
        .filterBounds(roi)
        .filterDate(image_date.advance(-3, "day"), image_date.advance(3, "day"))
        .sort("system:time_start")
    )
    cloud_mask = ee.Image(ee.Algorithms.If(
        cloud_col.size().gt(0),
        ee.Image(cloud_col.first()).select("probability").lt(60),
        ee.Image(1),
    ))
    scaled = image.divide(10000)
    ndvi_mask = scaled.normalizedDifference(["B8", "B4"]).gte(0.25)
    return scaled.updateMask(cloud_mask.Or(ndvi_mask)).copyProperties(
        image, ["system:time_start"]
    )


def build_composite(tile_roi, region_geom, today):
    """ee_export.py's composite for one tile, clipped to its GAUL region.

    Returns the 10 bands as uint16 reflectance x 10000 plus a 'valid' band,
    with masked pixels set to 0 so the array is dense; 'valid' says which
    pixels are real. Pixels outside the region are invalid, as in the
    region-clipped exports the paper describes.
    """
    end = ee.Date(str(today))

    def collection(days):
        start = ee.Date(str(today - datetime.timedelta(days=days)))
        return (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(tile_roi)
            .filterDate(start, end)
            .map(lambda img: mask_s2(img, tile_roi))
            .select(BANDS)
        )

    composite = (collection(7).median()
                 .unmask(collection(14).median())
                 .unmask(collection(30).median()))

    # 3x3 mean then 5x5 median, as the paper states. Radii are in pixels: the
    # earlier 'meters' units gave a 1-pixel kernel that filled nothing.
    composite = composite.unmask(composite.focal_mean(1, "square", "pixels"))
    composite = composite.unmask(composite.focal_median(2, "square", "pixels"))
    composite = composite.clip(region_geom)

    valid = composite.mask().reduce(ee.Reducer.min()).gt(0).rename("valid")
    return (composite.multiply(10000).round()
            .addBands(valid)
            .toUint16()
            .unmask(0))


def fetch_tile(region, x0, y_top, today):
    fetch_m = FETCH * SCALE
    tile_roi = ee.Geometry.Rectangle([x0, y_top - fetch_m, x0 + fetch_m, y_top],
                                     CRS, False)
    region_geom = gaul_regions().filter(ee.Filter.eq("ADM1_NAME", region)).geometry()
    request = {
        "expression": build_composite(tile_roi, region_geom, today),
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": FETCH, "height": FETCH},
            "affineTransform": {"scaleX": SCALE, "shearX": 0, "translateX": x0,
                                "shearY": 0, "scaleY": -SCALE, "translateY": y_top},
            "crsCode": CRS,
        },
    }
    for attempt in range(RETRIES):
        try:
            return ee.data.computePixels(request)
        except Exception:
            if attempt == RETRIES - 1:
                raise
            time.sleep(5 * 2 ** attempt)


# ── Model ─────────────────────────────────────────────────────────────────────
def load_model():
    if not Path(CHECKPOINT_PATH).exists():
        sys.exit(f"❌ Model checkpoint not found: {CHECKPOINT_PATH}")
    model = models.mobilenet_v3_large(weights=None)
    model.features[0][0] = nn.Conv2d(len(BANDS), 16, kernel_size=3, stride=2,
                                     padding=1, bias=False)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


# ── Geography ─────────────────────────────────────────────────────────────────
def region_outlines(region_filter):
    """GAUL region outlines in CRS, for choosing which tiles to request.

    Simplified and buffered by 1 km so no sliver of a region is missed; the
    exact clip happens in Earth Engine.
    """
    fc = gaul_regions().map(lambda f: f.setGeometry(f.geometry().simplify(100)))
    info = fc.getInfo()["features"]
    names = sorted(f["properties"]["ADM1_NAME"] for f in info)
    unknown = set(region_filter) - set(names)
    if unknown:
        sys.exit(f"❌ Unknown region(s): {sorted(unknown)}\n   Valid names: {names}")
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform
    return {
        f["properties"]["ADM1_NAME"]: shp_transform(to_utm, shape(f["geometry"])).buffer(1000)
        for f in info
        if not region_filter or f["properties"]["ADM1_NAME"] in region_filter
    }


def tile_origins(outline):
    """Top-left corners of grid tiles that touch the outline."""
    minx, miny, maxx, maxy = outline.bounds
    x_start = math.floor(minx / TILE_M) * TILE_M
    y_start = math.ceil(maxy / TILE_M) * TILE_M
    prepared = prep(outline)
    origins = []
    y = y_start
    while y > miny:
        x = x_start
        while x < maxx:
            if prepared.intersects(box(x, y - TILE_M, x + TILE_M, y)):
                origins.append((x, y))
            x += TILE_M
        y -= TILE_M
    return origins


def locate(lon, lat, regions, districts):
    point = Point(lon, lat)
    region = regions[regions.contains(point)]
    district = districts[districts.contains(point)]
    return (district.iloc[0]["shapeName"] if not district.empty else "Unknown",
            region.iloc[0]["shapeName"] if not region.empty else "Unknown")


# ── Scoring ───────────────────────────────────────────────────────────────────
def score_tile(model, arr, gaul_region, x0, y_top, to_lonlat, regions,
               districts, today, stats):
    # Missing pixels arrive as 0 with valid = 0, so the zero-fill described in
    # the paper is already applied; the skip decision uses the real mask.
    image = np.stack([arr[b] for b in BANDS]).astype(np.float32) / 10000.0
    invalid = arr["valid"] == 0

    windows, offsets = [], []
    for r in range(0, TILE, STRIDE):
        for c in range(0, TILE, STRIDE):
            if invalid[r:r + CROP_SIZE, c:c + CROP_SIZE].mean() > MAX_INVALID_FRAC:
                stats["skipped_invalid"] += 1
                continue
            windows.append(image[:, r:r + CROP_SIZE, c:c + CROP_SIZE])
            offsets.append((r, c))

    if not windows:
        return []
    stats["windows_scored"] += len(windows)

    batch = F.interpolate(torch.from_numpy(np.stack(windows)),
                          size=(NETWORK_INPUT_SIZE, NETWORK_INPUT_SIZE),
                          mode="bilinear", align_corners=False)
    with torch.no_grad():
        probs = F.softmax(model(batch), dim=1)[:, 1]

    rows = []
    area_ha = (CROP_SIZE * SCALE) ** 2 / 10000.0
    for (r, c), conf in zip(offsets, probs.tolist()):
        if conf < THRESHOLD:
            continue
        cx = x0 + (c + CROP_SIZE / 2) * SCALE
        cy = y_top - (r + CROP_SIZE / 2) * SCALE
        lon, lat = to_lonlat.transform(cx, cy)
        district, region = locate(lon, lat, regions, districts)
        rows.append({
            "date":        str(today),
            "lon":         round(lon, 6),
            "lat":         round(lat, 6),
            "confidence":  round(conf, 4),
            # Table 2 tiers
            "alert_level": "HIGH" if conf > 0.8 else "MEDIUM" if conf > 0.5 else "LOW",
            "region":      region,
            "district":    district,
            "gaul_region": gaul_region,
            "area_ha":     round(area_ha, 2),
            "window_id":   (f"{gaul_region.replace(' ', '')}"
                            f"_E{int(x0 + c * SCALE)}_N{int(y_top - r * SCALE)}"),
        })
    return rows


# ── Context: forest reserves and rivers ──────────────────────────────────────
def forest_reserves():
    return (ee.FeatureCollection(WDPA)
            .filter(ee.Filter.eq("ISO3", "GHA"))
            .filter(ee.Filter.eq("REALM", "Terrestrial"))
            .filter(ee.Filter.inList("STATUS", ["Designated", "Inscribed"]))
            .filter(ee.Filter.stringContains("DESIG_ENG", "Forest")))


def rivers():
    ghana = gaul_regions().geometry().bounds()
    return (ee.FeatureCollection(RIVERS)
            .filterBounds(ghana)
            .filter(ee.Filter.lte("RIV_ORD", RIVER_MAX_ORDER)))


def enrich(rows, chunk=2000):
    """Add forest-reserve membership/name and distance to the nearest river.

    A failure here leaves the fields empty; it never blocks the detections.
    """
    for row in rows:
        row.update(in_forest_reserve="", reserve_name="", river_distance_m="")
    if not rows:
        return
    try:
        reserves = forest_reserves()
        ids = reserves.aggregate_array("WDPAID").getInfo()
        names = reserves.aggregate_array("NAME").getInfo()
        reserve_names = {int(i): n for i, n in zip(ids, names)}
        layers = (reserves.reduceToImage(["WDPAID"], ee.Reducer.first()).rename("wdpaid")
                  .addBands(rivers().distance(RIVER_SEARCH_M, 10).rename("river_m")))
        for start in range(0, len(rows), chunk):
            part = rows[start:start + chunk]
            points = ee.FeatureCollection([
                ee.Feature(ee.Geometry.Point([r["lon"], r["lat"]]), {"i": start + k})
                for k, r in enumerate(part)])
            result = layers.reduceRegions(points, ee.Reducer.first(), scale=30).getInfo()
            for f in result["features"]:
                p = f["properties"]
                row = rows[p["i"]]
                wdpaid = p.get("wdpaid")
                row["in_forest_reserve"] = int(wdpaid is not None)
                row["reserve_name"] = reserve_names.get(int(wdpaid), "") if wdpaid is not None else ""
                if p.get("river_m") is not None:
                    row["river_distance_m"] = int(round(p["river_m"]))
    except Exception as e:
        print(f"⚠️  Context lookup failed, fields left empty: {str(e)[:200]}")


def export_rivers_once():
    """Save the main river network for the dashboard map, if not already saved."""
    if RIVERS_PATH.exists():
        return
    try:
        lines = rivers().map(lambda f: ee.Feature(f.geometry().simplify(100),
                                                  {"order": f.get("RIV_ORD")}))
        # Earth Engine returns at most 5,000 features per request, so page through.
        total, page, features = lines.size().getInfo(), 2000, []
        for offset in range(0, total, page):
            features += ee.FeatureCollection(lines.toList(page, offset)).getInfo()["features"]
        RIVERS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RIVERS_PATH.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
        print(f"✅ River network saved to {RIVERS_PATH} ({len(features)} segments)")
    except Exception as e:
        print(f"⚠️  Could not export rivers: {str(e)[:200]}")


# ── Output ────────────────────────────────────────────────────────────────────
FIELDS = ["date", "lon", "lat", "confidence", "alert_level", "region", "district",
          "gaul_region", "in_forest_reserve", "reserve_name", "river_distance_m",
          "area_ha", "window_id"]
RUN_FIELDS = ["date", "regions", "tiles", "tiles_failed", "windows_scored",
              "windows_skipped", "detections", "minutes"]


def write_outputs(rows, run, today):
    DETECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = DETECTIONS_DIR / f"{today}.csv.gz"
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    cutoff = today - datetime.timedelta(days=RETENTION_DAYS)
    for old in DETECTIONS_DIR.glob("*.csv.gz"):
        if datetime.date.fromisoformat(old.name[:10]) < cutoff:
            old.unlink()
            print(f"  Removed {old.name} (older than {RETENTION_DAYS} days)")

    log = []
    if RUNS_LOG.exists():
        with open(RUNS_LOG, newline="") as f:
            log = [r for r in csv.DictReader(f)
                   if datetime.date.fromisoformat(r["date"]) >= cutoff and r["date"] != str(today)]
    log.append(run)
    with open(RUNS_LOG, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        writer.writeheader()
        writer.writerows(log)
    print(f"✅ Saved {len(rows)} detections to {path}")


# ── Tile loop ─────────────────────────────────────────────────────────────────
def process_tiles(jobs, today, score, fetch=fetch_tile):
    """Fetch tiles in parallel and score each as it arrives.

    Only MAX_IN_FLIGHT tiles are requested or held at once, and each is
    dropped once scored, so memory stays flat however many tiles there are.
    """
    features, failed = [], []
    pending = iter(jobs)
    in_flight = {}
    done = 0
    start = time.time()
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        def submit_next():
            job = next(pending, None)
            if job is not None:
                in_flight[pool.submit(fetch, *job, today)] = job

        for _ in range(MAX_IN_FLIGHT):
            submit_next()
        while in_flight:
            finished, _ = cf.wait(in_flight, return_when=cf.FIRST_COMPLETED)
            for future in finished:
                name, x0, y_top = in_flight.pop(future)
                submit_next()
                done += 1
                try:
                    arr = future.result()
                except Exception as e:
                    failed.append((name, x0, y_top))
                    print(f"⚠️  {name} tile E{x0} N{y_top} failed: {str(e)[:200]}")
                    continue
                features.extend(score(arr, name, x0, y_top))
                del arr
                if done % 50 == 0 or done == len(jobs):
                    elapsed = time.time() - start
                    eta = elapsed / done * (len(jobs) - done)
                    print(f"  {done}/{len(jobs)} tiles, {len(features)} detections, "
                          f"{elapsed / 60:.1f} min elapsed, ~{eta / 60:.0f} min left",
                          flush=True)
    return features, failed


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", default="",
                        help="Comma-separated GAUL ADM1 names; blank = all of Ghana")
    args = parser.parse_args()
    region_filter = [r.strip() for r in args.regions.split(",") if r.strip()]

    today = datetime.date.today()
    init_ee()
    outlines = region_outlines(region_filter)
    jobs = [(name, x, y) for name, outline in outlines.items()
            for x, y in tile_origins(outline)]

    regions   = gpd.read_file(ADM1_PATH).to_crs("EPSG:4326")
    districts = gpd.read_file(ADM2_PATH).to_crs("EPSG:4326")
    to_lonlat = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    model = load_model()

    print("=" * 60)
    print(f"FAMM weekly detection: {today}")
    for name, outline in outlines.items():
        print(f"  {name}: {sum(1 for j in jobs if j[0] == name)} tiles")
    print(f"Total: {len(jobs)} tiles of {FETCH} x {FETCH} px, {WORKERS} in parallel")
    print("=" * 60)

    stats = {"windows_scored": 0, "skipped_invalid": 0}
    start = time.time()
    features, failed = process_tiles(
        jobs, today,
        lambda arr, name, x0, y_top: score_tile(model, arr, name, x0, y_top, to_lonlat,
                                                regions, districts, today, stats))
    minutes = (time.time() - start) / 60
    print("=" * 60)
    print(f"Tiles fetched     : {len(jobs) - len(failed)} / {len(jobs)}")
    print(f"Windows scored    : {stats['windows_scored']}")
    print(f"Windows skipped (>{MAX_INVALID_FRAC:.0%} invalid): {stats['skipped_invalid']}")
    print(f"Detections ≥ {THRESHOLD}  : {len(features)}")
    print(f"Run time          : {minutes:.1f} min")

    if len(failed) > MAX_FAILED_FRACTION * len(jobs):
        sys.exit(f"❌ {len(failed)} tiles failed (over {MAX_FAILED_FRACTION:.0%}); "
                 "not publishing a partial map.")

    enrich(features)
    tiers = {t: sum(f["alert_level"] == t for f in features) for t in ("HIGH", "MEDIUM", "LOW")}
    print(f"Alert levels      : HIGH {tiers['HIGH']}, MEDIUM {tiers['MEDIUM']}, LOW {tiers['LOW']}")
    print(f"In forest reserves: {sum(f['in_forest_reserve'] == 1 for f in features)}")
    print(f"River distance set: {sum(f['river_distance_m'] != '' for f in features)} / {len(features)}")
    export_rivers_once()
    write_outputs(features, {
        "date": str(today),
        "regions": ";".join(outlines),
        "tiles": len(jobs),
        "tiles_failed": len(failed),
        "windows_scored": stats["windows_scored"],
        "windows_skipped": stats["skipped_invalid"],
        "detections": len(features),
        "minutes": round(minutes, 1),
    }, today)


if __name__ == "__main__":
    main()
