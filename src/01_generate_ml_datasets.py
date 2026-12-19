"""
Phase 1: Multi-Scale Spatio-Temporal GeoAI Dataset Construction
Study Area: Islamabad-Rawalpindi Metropolitan Corridor (UTM Zone 43N / EPSG:32643)

Generates:
1. data/iesco_substations.geojson     - 15 IESCO 132kV/11kV primary grid substations
2. data/road_corridors.geojson        - 8 primary highway & arterial corridors
3. data/raw_spatial_ev_zones.csv      - 1,640 spatial micro-zones (40 flagship sites + 1,600 urban micro-cells)
                                        with 22 multi-domain features + realistic sensor missingness (1.8%)
4. data/hourly_ev_load_sessions.csv   - 11,520 hourly temporal charging load records across urban archetypes,
                                        seasons, temperatures, TOU tariffs, and weekday/weekend regimes
"""

import os
import json
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from scipy.spatial.distance import cdist

BASE_DIR = "D:/SDSS_LABS/ev_charging_ml_platform"
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

GEO_CRS = "EPSG:4326"
UTM_CRS = "EPSG:32643"


def get_iesco_substations():
    subs = [
        {"sub_id": "GS_ISB_01", "name": "IESCO I-8 Grid Station", "voltage_kv": 132, "rated_mva": 40, "headroom_kw": 6500, "voltage_stability": 0.94, "lat": 33.6710, "lon": 73.0690},
        {"sub_id": "GS_ISB_02", "name": "IESCO F-6 Diplomatic Grid", "voltage_kv": 132, "rated_mva": 30, "headroom_kw": 4200, "voltage_stability": 0.96, "lat": 33.7260, "lon": 73.0820},
        {"sub_id": "GS_ISB_03", "name": "IESCO H-11 / NUST Grid", "voltage_kv": 132, "rated_mva": 35, "headroom_kw": 5800, "voltage_stability": 0.93, "lat": 33.6490, "lon": 73.0080},
        {"sub_id": "GS_ISB_04", "name": "IESCO Zero Point / G-7 Grid", "voltage_kv": 132, "rated_mva": 50, "headroom_kw": 7500, "voltage_stability": 0.95, "lat": 33.6990, "lon": 73.0580},
        {"sub_id": "GS_ISB_05", "name": "IESCO Rawal / Club Grid", "voltage_kv": 132, "rated_mva": 25, "headroom_kw": 2400, "voltage_stability": 0.87, "lat": 33.7040, "lon": 73.1090},
        {"sub_id": "GS_ISB_06", "name": "IESCO G-11 Grid Station", "voltage_kv": 132, "rated_mva": 30, "headroom_kw": 4600, "voltage_stability": 0.91, "lat": 33.6730, "lon": 72.9910},
        {"sub_id": "GS_ISB_07", "name": "IESCO Khanna Pul Grid", "voltage_kv": 132, "rated_mva": 40, "headroom_kw": 3100, "voltage_stability": 0.85, "lat": 33.6210, "lon": 73.1180},
        {"sub_id": "GS_ISB_08", "name": "IESCO Koral / Gulberg Grid", "voltage_kv": 132, "rated_mva": 35, "headroom_kw": 4900, "voltage_stability": 0.90, "lat": 33.5820, "lon": 73.1420},
        {"sub_id": "GS_ISB_09", "name": "IESCO DHA-2 / Giga Grid", "voltage_kv": 132, "rated_mva": 45, "headroom_kw": 6200, "voltage_stability": 0.95, "lat": 33.5260, "lon": 73.1670},
        {"sub_id": "GS_RWP_01", "name": "IESCO Cantt / Saddar Grid", "voltage_kv": 132, "rated_mva": 45, "headroom_kw": 3800, "voltage_stability": 0.88, "lat": 33.5920, "lon": 73.0590},
        {"sub_id": "GS_RWP_02", "name": "IESCO Shamsabad Grid", "voltage_kv": 132, "rated_mva": 35, "headroom_kw": 2700, "voltage_stability": 0.84, "lat": 33.6420, "lon": 73.0710},
        {"sub_id": "GS_RWP_03", "name": "IESCO Pirwadhai / I-10 Grid", "voltage_kv": 132, "rated_mva": 40, "headroom_kw": 5000, "voltage_stability": 0.89, "lat": 33.6440, "lon": 73.0320},
        {"sub_id": "GS_RWP_04", "name": "IESCO Bahria Ph-7 Grid", "voltage_kv": 132, "rated_mva": 30, "headroom_kw": 4800, "voltage_stability": 0.93, "lat": 33.5210, "lon": 73.0880},
        {"sub_id": "GS_RWP_05", "name": "IESCO Chaklala Grid", "voltage_kv": 132, "rated_mva": 30, "headroom_kw": 3400, "voltage_stability": 0.88, "lat": 33.5890, "lon": 73.0820},
        {"sub_id": "GS_RWP_06", "name": "IESCO Rawat 220kV Complex", "voltage_kv": 220, "rated_mva": 80, "headroom_kw": 11500, "voltage_stability": 0.97, "lat": 33.4880, "lon": 73.1950},
    ]
    gdf = gpd.GeoDataFrame(subs, geometry=[Point(s["lon"], s["lat"]) for s in subs], crs=GEO_CRS)
    gdf.to_file(os.path.join(DATA_DIR, "iesco_substations.geojson"), driver="GeoJSON")
    return gdf


def get_road_corridors():
    corridors = [
        {"road_id": "RD_EXP", "name": "Islamabad Expressway", "type": "Expressway", "lanes": 8, "speed_kmh": 85, "base_adt": 118000,
         "coords": [(73.0645, 33.6930), (73.0845, 33.6635), (73.1110, 33.6260), (73.1360, 33.5970), (73.1480, 33.5780), (73.1610, 33.5230), (73.1890, 33.4920)]},
        {"road_id": "RD_SRN", "name": "Srinagar Highway", "type": "Highway", "lanes": 6, "speed_kmh": 80, "base_adt": 104000,
         "coords": [(72.9500, 33.6300), (72.9640, 33.6410), (72.9920, 33.6650), (73.0300, 33.6820), (73.0645, 33.6930), (73.0990, 33.7010)]},
        {"road_id": "RD_MUR", "name": "Murree Road Corridor", "type": "Urban Arterial", "lanes": 6, "speed_kmh": 48, "base_adt": 112000,
         "coords": [(73.0845, 33.6635), (73.0780, 33.6450), (73.0720, 33.6280), (73.0670, 33.6120), (73.0550, 33.5980)]},
        {"road_id": "RD_IJP", "name": "I.J.P Road (Karnal Sher Khan Rd)", "type": "Inter-City Arterial", "lanes": 6, "speed_kmh": 62, "base_adt": 96000,
         "coords": [(73.0050, 33.6250), (73.0370, 33.6380), (73.0550, 33.6500), (73.0760, 33.6580), (73.0845, 33.6635)]},
        {"road_id": "RD_JIN", "name": "Jinnah Avenue (Blue Area)", "type": "CBD Arterial", "lanes": 6, "speed_kmh": 58, "base_adt": 88000,
         "coords": [(73.0115, 33.6925), (73.0350, 33.6980), (73.0505, 33.7075), (73.0720, 33.7210), (73.0850, 33.7320)]},
        {"road_id": "RD_FSL", "name": "Faisal Avenue", "type": "Arterial", "lanes": 6, "speed_kmh": 70, "base_adt": 78000,
         "coords": [(73.0645, 33.6930), (73.0550, 33.7150), (73.0380, 33.7290)]},
        {"road_id": "RD_GTN5", "name": "Grand Trunk Road (N-5)", "type": "National Highway", "lanes": 6, "speed_kmh": 68, "base_adt": 94000,
         "coords": [(73.1890, 33.4920), (73.1250, 33.5450), (73.0550, 33.5980), (73.0180, 33.5910), (72.9650, 33.6150)]},
        {"road_id": "RD_BHR", "name": "Bahria Town Expressway", "type": "Suburban Arterial", "lanes": 6, "speed_kmh": 62, "base_adt": 71000,
         "coords": [(73.1290, 33.5730), (73.0990, 33.5460), (73.0920, 33.5280), (73.0790, 33.5020)]},
    ]
    rows = []
    for c in corridors:
        rows.append({
            "road_id": c["road_id"],
            "name": c["name"],
            "type": c["type"],
            "lanes": c["lanes"],
            "speed_kmh": c["speed_kmh"],
            "base_adt": c["base_adt"],
            "geometry": LineString(c["coords"])
        })
    gdf = gpd.GeoDataFrame(rows, crs=GEO_CRS)
    gdf.to_file(os.path.join(DATA_DIR, "road_corridors.geojson"), driver="GeoJSON")
    return gdf


def get_flagship_sites():
    """40 real flagship candidate hubs across Islamabad & Rawalpindi."""
    return [
        ("ISB_01", "Centaurus Mall Blue Area", "Shopping_Mall", 33.7075, 73.0505, 130, 4600),
        ("ISB_02", "Beverly Centre Blue Area F-6", "Commercial_Core", 33.7210, 73.0720, 52, 4300),
        ("ISB_03", "F-7 Jinnah Super Markaz", "Commercial_Core", 33.7208, 73.0560, 70, 4100),
        ("ISB_04", "F-6 Super Market Markaz", "Commercial_Core", 33.7290, 73.0745, 55, 4000),
        ("ISB_05", "F-10 Markaz Central Plaza", "Commercial_Core", 33.6925, 73.0115, 75, 3600),
        ("ISB_06", "F-11 Markaz Commercial", "Commercial_Core", 33.6840, 72.9880, 60, 3300),
        ("ISB_07", "G-9 Karachi Company Markaz", "Commercial_Core", 33.6870, 73.0305, 85, 3000),
        ("ISB_08", "G-11 Markaz Commercial", "Commercial_Core", 33.6685, 72.9995, 55, 2850),
        ("ISB_09", "I-8 Markaz Executive Strip", "Commercial_Core", 33.6680, 73.0760, 68, 3450),
        ("ISB_10", "I-9 Industrial & Tech Park", "Institutional_Tech", 33.6600, 73.0550, 95, 2400),
        ("ISB_11", "I-10 Markaz Commercial", "Commercial_Core", 33.6510, 73.0320, 60, 2600),
        ("ISB_12", "Zero Point Interchange Hub", "Transit_Interchange", 33.6930, 73.0645, 80, 3800),
        ("ISB_13", "Faizabad Multimodal Terminal", "Transit_Interchange", 33.6635, 73.0845, 115, 3150),
        ("ISB_14", "NUST H-12 Research & Tech Gate", "Institutional_Tech", 33.6430, 72.9920, 90, 2250),
        ("ISB_15", "PIMS Medical Complex G-8", "Institutional_Tech", 33.7020, 73.0450, 70, 3550),
        ("ISB_16", "Shifa International H-8", "Institutional_Tech", 33.6765, 73.0785, 74, 3300),
        ("ISB_17", "Srinagar Hwy Parco Plaza G-13", "Highway_Fuel_Plaza", 33.6410, 72.9640, 48, 2250),
        ("ISB_18", "Expressway PSO Service Khanna", "Highway_Fuel_Plaza", 33.6260, 73.1110, 56, 2500),
        ("ISB_19", "Koral Chowk Gateway Plaza", "Highway_Fuel_Plaza", 33.5970, 73.1360, 65, 2350),
        ("ISB_20", "Gulberg Greens Civic Markaz", "Commercial_Core", 33.5780, 73.1480, 82, 2950),
        ("ISB_21", "Giga Mall WTC DHA Phase-2", "Shopping_Mall", 33.5230, 73.1610, 160, 3700),
        ("ISB_22", "DHA Phase-2 Central Boulevard", "Commercial_Core", 33.5350, 73.1550, 72, 3150),
        ("ISB_23", "E-11 Northern Commercial Strip", "Suburban_Residential", 33.7050, 72.9780, 48, 2750),
        ("ISB_24", "Safa Gold Mall F-7", "Shopping_Mall", 33.7225, 73.0555, 95, 4500),
        ("ISB_25", "Islamabad Club / Serena Gate", "Institutional_Tech", 33.7010, 73.0990, 58, 3900),
        ("RWP_01", "Saddar Bank Road CBD Core", "Commercial_Core", 33.5980, 73.0550, 80, 3750),
        ("RWP_02", "Saddar Metro Bus Terminal", "Transit_Interchange", 33.5935, 73.0515, 85, 3500),
        ("RWP_03", "Chandni Chowk Commercial Flyover", "Commercial_Core", 33.6280, 73.0720, 64, 3350),
        ("RWP_04", "Shamsabad Metro Park & Ride", "Transit_Interchange", 33.6450, 73.0780, 88, 3050),
        ("RWP_05", "Pirwadhai Inter-City Terminal", "Transit_Interchange", 33.6380, 73.0370, 125, 2400),
        ("RWP_06", "Peshawar Rd Koh-e-Noor Plaza", "Highway_Fuel_Plaza", 33.5910, 73.0180, 58, 2800),
        ("RWP_07", "Rawalpindi Railway Junction", "Transit_Interchange", 33.6025, 73.0640, 72, 3200),
        ("RWP_08", "Bahria Town Ph-4 Civic Centre", "Shopping_Mall", 33.5460, 73.0990, 100, 3350),
        ("RWP_09", "Bahria Town Ph-7 Food & Retail", "Commercial_Core", 33.5280, 73.0920, 84, 3150),
        ("RWP_10", "Chaklala Scheme-3 Market", "Commercial_Core", 33.5850, 73.0880, 66, 3200),
        ("RWP_11", "Westridge Peshawar Rd Fuel Hub", "Highway_Fuel_Plaza", 33.6050, 73.0110, 52, 2700),
        ("RWP_12", "PWD Main Commercial Boulevard", "Commercial_Core", 33.5730, 73.1290, 70, 2850),
        ("RWP_13", "Bahria Ph-8 Business Square", "Suburban_Residential", 33.5020, 73.0790, 105, 2600),
        ("RWP_14", "Rawat T-Chowk GT/Expressway Hub", "Transit_Interchange", 33.4920, 73.1890, 96, 2150),
        ("RWP_15", "Liaquat Bagh Metro & Retail", "Transit_Interchange", 33.6120, 73.0670, 68, 3100),
    ]


def generate_spatial_zones_dataset(gdf_subs, gdf_roads):
    rng = np.random.default_rng(2026)

    # Urban centers for realistic spatial sampling across inhabited twin-cities footprint
    urban_anchors = [
        # (name, lat, lon, std_lat, std_lon, pop_base, income_k, land_use_weights)
        ("Blue Area / F-6 / F-7", 33.715, 73.062, 0.011, 0.014, 24000, 285, [0.35, 0.22, 0.08, 0.08, 0.15, 0.12]),
        ("F-8 / F-10 / F-11", 33.694, 73.012, 0.012, 0.018, 29000, 265, [0.30, 0.15, 0.06, 0.10, 0.12, 0.27]),
        ("G-6 / G-7 / G-8 / G-9", 33.696, 73.045, 0.013, 0.018, 47000, 165, [0.28, 0.10, 0.12, 0.12, 0.18, 0.20]),
        ("G-10 / G-11 / G-13", 33.662, 72.992, 0.014, 0.022, 41000, 175, [0.22, 0.08, 0.10, 0.18, 0.10, 0.32]),
        ("H-8 / H-9 / H-11 / H-12", 33.658, 73.032, 0.014, 0.024, 19000, 155, [0.12, 0.05, 0.12, 0.14, 0.45, 0.12]),
        ("I-8 / I-9 / I-10", 33.660, 73.055, 0.011, 0.018, 51000, 160, [0.28, 0.08, 0.14, 0.15, 0.20, 0.15]),
        ("Expressway Khanna-Koral", 33.612, 73.122, 0.016, 0.016, 58000, 135, [0.22, 0.08, 0.20, 0.25, 0.05, 0.20]),
        ("Gulberg / PWD / Airport", 33.580, 73.135, 0.014, 0.016, 44000, 185, [0.26, 0.12, 0.08, 0.14, 0.08, 0.32]),
        ("DHA Phase-2 / Rawat", 33.516, 73.168, 0.016, 0.016, 36000, 245, [0.25, 0.20, 0.14, 0.16, 0.05, 0.20]),
        ("Murree Rd / Shamsabad / Chandni", 33.630, 73.071, 0.015, 0.011, 79000, 145, [0.34, 0.12, 0.22, 0.12, 0.08, 0.12]),
        ("Saddar / Cantt / Peshawar Rd", 33.597, 73.042, 0.013, 0.020, 68000, 175, [0.32, 0.14, 0.18, 0.16, 0.08, 0.12]),
        ("Pirwadhai / Satellite Town", 33.632, 73.048, 0.012, 0.014, 84000, 125, [0.26, 0.06, 0.24, 0.16, 0.06, 0.22]),
        ("Chaklala / Tench / Morgah", 33.578, 73.072, 0.014, 0.018, 55000, 150, [0.22, 0.08, 0.10, 0.15, 0.12, 0.33]),
        ("Bahria Town Ph 1-8", 33.530, 73.092, 0.018, 0.015, 52000, 235, [0.26, 0.18, 0.08, 0.12, 0.06, 0.30]),
    ]
    lu_categories = [
        "Commercial_Core", "Shopping_Mall", "Transit_Interchange",
        "Highway_Fuel_Plaza", "Institutional_Tech", "Suburban_Residential"
    ]

    flagships = get_flagship_sites()
    raw_points = []

    # Add 40 Flagship Sites first
    for sid, name, lu, lat, lon, park, lcost in flagships:
        # Match nearest anchor for socio-economic baseline
        dists = [(lat - a[1])**2 + (lon - a[2])**2 for a in urban_anchors]
        anc = urban_anchors[int(np.argmin(dists))]
        raw_points.append({
            "site_id": sid,
            "name": name,
            "is_flagship": 1,
            "district_zone": anc[0],
            "land_use_type": lu,
            "lat": round(lat, 5),
            "lon": round(lon, 5),
            "parking_bays": park,
            "land_cost_pkr_sqft": lcost,
            "pop_base": anc[5],
            "income_base_k": anc[6]
        })

    # Generate 1,600 Fine-Grained Micro-Zone Cells
    n_micro = 1600
    for idx in range(n_micro):
        anc = urban_anchors[idx % len(urban_anchors)]
        lat = anc[1] + rng.normal(0, anc[3])
        lon = anc[2] + rng.normal(0, anc[4])
        # Keep strictly below Margalla Hills northern forest escarpment
        margalla_limit = 33.736 - 0.22 * max(0.0, (73.06 - lon))
        lat = min(lat, margalla_limit)
        lat = np.clip(lat, 33.482, 33.738)
        lon = np.clip(lon, 72.948, 73.205)

        lu = rng.choice(lu_categories, p=anc[7])
        park_map = {
            "Shopping_Mall": (75, 165),
            "Commercial_Core": (35, 95),
            "Transit_Interchange": (55, 130),
            "Highway_Fuel_Plaza": (28, 75),
            "Institutional_Tech": (45, 110),
            "Suburban_Residential": (14, 48)
        }
        p_lo, p_hi = park_map[lu]
        parking = int(rng.integers(p_lo, p_hi + 1))
        lcost = int(np.clip(anc[6] * 14.5 + rng.normal(0, 380), 1600, 5200))

        raw_points.append({
            "site_id": f"MZ_{idx+1:04d}",
            "name": f"{anc[0].split('/')[0].strip()} Micro-Zone {idx+1:04d}",
            "is_flagship": 0,
            "district_zone": anc[0],
            "land_use_type": lu,
            "lat": round(float(lat), 5),
            "lon": round(float(lon), 5),
            "parking_bays": parking,
            "land_cost_pkr_sqft": lcost,
            "pop_base": anc[5],
            "income_base_k": anc[6]
        })

    df = pd.DataFrame(raw_points)
    gdf_pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs=GEO_CRS)
    pts_utm = gdf_pts.to_crs(UTM_CRS)
    subs_utm = gdf_subs.to_crs(UTM_CRS)
    roads_utm = gdf_roads.to_crs(UTM_CRS)

    pt_xy = np.array([[g.x, g.y] for g in pts_utm.geometry])
    sub_xy = np.array([[g.x, g.y] for g in subs_utm.geometry])

    # 1. Electrical Substation & 11kV Feeder Proximity
    dist_to_subs = cdist(pt_xy, sub_xy)
    nearest_sub_idx = np.argmin(dist_to_subs, axis=1)
    sub_dist_m = np.min(dist_to_subs, axis=1)

    df["nearest_substation_id"] = gdf_subs.iloc[nearest_sub_idx]["sub_id"].values
    df["nearest_substation_name"] = gdf_subs.iloc[nearest_sub_idx]["name"].values
    df["substation_dist_m"] = np.round(sub_dist_m, 1)
    df["feeder_11kv_dist_m"] = np.round(np.clip(sub_dist_m * 0.21 + rng.uniform(65, 290, len(df)), 75, 1350), 1)
    base_headroom = gdf_subs.iloc[nearest_sub_idx]["headroom_kw"].values
    # Local 11kV distribution transformer & lateral headroom (350 kW to 2400 kW)
    df["transformer_headroom_kw"] = np.round(
        np.clip(base_headroom * 0.22 * np.exp(-sub_dist_m / 9500.0) + rng.normal(0, 180, len(df)), 280, 2600), 0
    )
    df["grid_voltage_stability_idx"] = np.round(
        np.clip(gdf_subs.iloc[nearest_sub_idx]["voltage_stability"].values - (df["feeder_11kv_dist_m"] / 18000.0) + rng.normal(0, 0.015, len(df)), 0.74, 0.99),
        3
    )

    # 2. Highway Distance, Traffic ADT & Graph Centralities
    highway_dists = np.zeros(len(pts_utm))
    nearest_road_adt = np.zeros(len(pts_utm))
    nearest_road_speed = np.zeros(len(pts_utm))

    for i, geom in enumerate(pts_utm.geometry):
        d_roads = roads_utm.geometry.distance(geom).values
        r_idx = int(np.argmin(d_roads))
        highway_dists[i] = d_roads[r_idx]
        nearest_road_adt[i] = gdf_roads.iloc[r_idx]["base_adt"]
        nearest_road_speed[i] = gdf_roads.iloc[r_idx]["speed_kmh"]

    df["highway_dist_m"] = np.round(highway_dists, 1)

    # Decay traffic from arterial corridor into local street segments + land-use attraction boost
    lu_traffic_mult = df["land_use_type"].map({
        "Transit_Interchange": 1.22,
        "Highway_Fuel_Plaza": 1.15,
        "Shopping_Mall": 1.12,
        "Commercial_Core": 1.02,
        "Institutional_Tech": 0.78,
        "Suburban_Residential": 0.52
    }).values

    arterial_adt = nearest_road_adt * np.exp(-highway_dists / 2400.0) * lu_traffic_mult + rng.normal(8500, 5200, len(df))
    if_flagship_boost = np.where(df["is_flagship"] == 1, 1.14, 1.0)
    df["arterial_adt_traffic"] = np.round(np.clip(arterial_adt * if_flagship_boost, 9500, 148000), 0)

    # Graph Closeness Centrality (geodesic proximity to twin-cities metropolitan core & corridors)
    # Metro centroid near Faizabad / Zero Point / I-8 axis
    core_pt = gpd.GeoSeries([Point(73.068, 33.665)], crs=GEO_CRS).to_crs(UTM_CRS).iloc[0]
    dist_to_core_km = np.hypot(pt_xy[:, 0] - core_pt.x, pt_xy[:, 1] - core_pt.y) / 1000.0
    closeness_raw = 1.0 / (1.0 + 0.085 * dist_to_core_km + 0.00025 * highway_dists)
    closeness_norm = (closeness_raw - closeness_raw.min()) / (closeness_raw.max() - closeness_raw.min())
    df["closeness_centrality"] = np.round(np.clip(closeness_norm + rng.normal(0, 0.025, len(df)), 0.05, 0.99), 4)

    # Graph Betweenness Centrality (flow mediation along major inter-sector corridors)
    adt_norm = (df["arterial_adt_traffic"] - 9500) / (148000 - 9500)
    corridor_capture = np.exp(-highway_dists / 1250.0)
    betweenness_raw = 0.52 * adt_norm + 0.33 * corridor_capture + 0.15 * df["closeness_centrality"]
    df["betweenness_centrality"] = np.round(np.clip(betweenness_raw + rng.normal(0, 0.03, len(df)), 0.03, 0.99), 4)

    df["transit_stop_dist_m"] = np.round(
        np.clip(highway_dists * 0.65 + rng.gamma(2.2, 130, len(df)), 45, 3400), 1
    )
    df["avg_corridor_speed_kmh"] = np.round(
        np.clip(nearest_road_speed - 14.0 * adt_norm + rng.normal(0, 4.0, len(df)), 26, 92), 1
    )
    df["evening_congestion_idx"] = np.round(
        np.clip(0.22 + 0.62 * adt_norm + (52.0 - df["avg_corridor_speed_kmh"]) / 110.0 + rng.normal(0, 0.04, len(df)), 0.12, 0.98),
        3
    )

    # 3. Land-Use & Multi-Ring POI Catchment Features
    lu_retail_base = df["land_use_type"].map({
        "Shopping_Mall": 62, "Commercial_Core": 48, "Transit_Interchange": 28,
        "Highway_Fuel_Plaza": 18, "Institutional_Tech": 16, "Suburban_Residential": 11
    }).values
    lu_dining_base = df["land_use_type"].map({
        "Shopping_Mall": 38, "Commercial_Core": 30, "Transit_Interchange": 19,
        "Highway_Fuel_Plaza": 15, "Institutional_Tech": 14, "Suburban_Residential": 7
    }).values
    lu_work_base = df["land_use_type"].map({
        "Institutional_Tech": 68, "Commercial_Core": 54, "Shopping_Mall": 35,
        "Transit_Interchange": 32, "Highway_Fuel_Plaza": 18, "Suburban_Residential": 12
    }).values

    urban_intensity = 0.55 + 0.75 * df["closeness_centrality"]
    df["poi_retail_500m"] = np.clip(np.round(lu_retail_base * urban_intensity + rng.normal(0, 7, len(df))), 2, 115).astype(int)
    df["poi_dining_500m"] = np.clip(np.round(lu_dining_base * urban_intensity + rng.normal(0, 5, len(df))), 1, 78).astype(int)
    df["poi_workplace_1km"] = np.clip(np.round(lu_work_base * urban_intensity + rng.normal(0, 9, len(df))), 3, 130).astype(int)
    df["poi_healthcare_edu_1km"] = np.clip(
        np.round((np.where(df["land_use_type"] == "Institutional_Tech", 32, 12)) * urban_intensity + rng.normal(0, 4, len(df))),
        1, 60
    ).astype(int)
    df["commercial_floor_ratio"] = np.round(
        np.clip(0.4 + (df["poi_retail_500m"] + df["poi_workplace_1km"]) / 42.0 + rng.normal(0, 0.25, len(df)), 0.35, 5.2),
        2
    )

    # 4. Socio-Demographic & EV Adoption Propensity
    df["pop_density_sqkm"] = np.round(
        np.clip(df["pop_base"] * rng.uniform(0.76, 1.26, len(df)), 6500, 108000), 0
    )
    df["median_household_income_pkr"] = np.round(
        np.clip(df["income_base_k"] * 1000 * rng.uniform(0.82, 1.24, len(df)), 78000, 410000), 0
    )
    inc_norm = (df["median_household_income_pkr"] - 78000) / (410000 - 78000)
    # Non-linear S-curve adoption propensity (wealthy + tech/commercial exposure)
    ev_prop = 1.0 / (1.0 + np.exp(-5.2 * (inc_norm - 0.42)))
    df["ev_ownership_propensity"] = np.round(
        np.clip(0.72 * ev_prop + 0.28 * df["closeness_centrality"] + rng.normal(0, 0.035, len(df)), 0.06, 0.96),
        4
    )
    df["vehicle_density_per_hh"] = np.round(
        np.clip(0.45 + 1.45 * inc_norm + rng.normal(0, 0.14, len(df)), 0.35, 2.45), 2
    )
    df["solar_canopy_potential_kw"] = np.round(
        np.clip(df["parking_bays"] * 2.35 * rng.uniform(0.75, 1.12, len(df)), 18, 420), 1
    )

    # 5. Ground-Truth Non-Linear Charging Demand Physics (Sessions/day & kWh/day)
    # Component 1: Multiplicative Pass-by EV Flow (non-linear interaction of traffic * EV propensity * betweenness)
    passby_term = 92.0 * (adt_norm ** 0.78) * (0.42 + 0.85 * df["ev_ownership_propensity"]) * (0.45 + 0.75 * df["betweenness_centrality"])

    # Component 2: Michaelis-Menten Commercial Dwell Gravity (saturates smoothly at very high POI counts)
    total_dwell_pois = df["poi_retail_500m"] + 1.25 * df["poi_dining_500m"] + 0.55 * df["poi_workplace_1km"]
    dwell_term = 74.0 * (total_dwell_pois / (total_dwell_pois + 68.0))

    # Component 3: Sigmoid Parking Stall Capacity Ceiling & Threshold Boost
    parking_factor = 1.0 / (1.0 + np.exp(-(df["parking_bays"] - 36.0) / 16.0))
    parking_bonus = 34.0 * parking_factor

    # Component 4: Population Catchment & Accessibility Synergy
    pop_norm = (df["pop_density_sqkm"] - 6500) / (108000 - 6500)
    catchment_term = 28.0 * np.sqrt(pop_norm * df["closeness_centrality"])

    # Component 5: Non-linear Severe Congestion & Highway Detour Friction Penalty
    congestion_penalty = np.where(df["evening_congestion_idx"] > 0.76, 38.0 * (df["evening_congestion_idx"] - 0.76) ** 1.3, 0.0)
    detour_penalty = 18.0 * (1.0 - np.exp(-df["highway_dist_m"] / 2100.0))

    # Combine with realistic heteroscedastic observational noise
    true_signal = 12.0 + (passby_term + dwell_term + parking_bonus + catchment_term) * (0.68 + 0.36 * parking_factor) - congestion_penalty - detour_penalty
    noise = rng.normal(0, 5.8 + 0.035 * np.maximum(true_signal, 10), len(df))
    sessions_day = np.clip(true_signal + noise, 9.0, 258.0)

    df["daily_charging_sessions"] = np.round(sessions_day, 1)

    # Energy per session depends on land use (highway fast top-ups ~36 kWh, malls ~31 kWh, residential/work ~27 kWh)
    kwh_per_session = df["land_use_type"].map({
        "Highway_Fuel_Plaza": 36.5, "Transit_Interchange": 34.0, "Shopping_Mall": 31.5,
        "Commercial_Core": 29.5, "Institutional_Tech": 27.5, "Suburban_Residential": 26.0
    }).values + rng.normal(0, 1.4, len(df))
    df["daily_energy_kwh"] = np.round(df["daily_charging_sessions"] * kwh_per_session, 1)

    # 6. Multi-Class Viability & Grid Feasibility Classification Target
    # Class 2: Tier-1 Prime High-ROI Hub (high demand AND adequate grid headroom & reasonable feeder distance)
    # Class 1: Tier-2 Moderate / Grid-Constrained (decent demand OR high demand throttled by low transformer headroom)
    # Class 0: Tier-3 Low-Viability / Subsidy Needed (low demand or prohibitive feeder connection cost)
    req_peak_kw = np.ceil(df["daily_charging_sessions"] / 22.0) * 84.0
    grid_headroom_ratio = df["transformer_headroom_kw"] / np.maximum(req_peak_kw, 84.0)
    econ_score = (
        0.55 * (df["daily_charging_sessions"] / 150.0)
        + 0.25 * np.clip(grid_headroom_ratio / 2.2, 0, 1.15)
        - 0.12 * (df["feeder_11kv_dist_m"] / 1000.0)
        + 0.08 * df["grid_voltage_stability_idx"]
        + rng.normal(0, 0.035, len(df))
    )

    viability_class = np.zeros(len(df), dtype=int)
    viability_class[(econ_score >= 0.44) & (econ_score < 0.66)] = 1
    viability_class[(econ_score >= 0.66) & (df["transformer_headroom_kw"] >= 620)] = 2
    # High demand sites starved of grid headroom (< 620 kW) fall into Tier-2 Grid-Constrained!
    viability_class[(econ_score >= 0.66) & (df["transformer_headroom_kw"] < 620)] = 1

    tier_labels = {
        0: "Tier-3: Low-Viability / Subsidy",
        1: "Tier-2: Moderate / Grid-Constrained",
        2: "Tier-1: Prime High-ROI Hub"
    }
    df["viability_class"] = viability_class
    df["viability_tier"] = df["viability_class"].map(tier_labels)

    # Drop helper generation columns
    df.drop(columns=["pop_base", "income_base_k"], inplace=True)

    # Inject 1.8% realistic missing sensor observations in 3 non-ID columns (to demonstrate KNNImputer in Phase 2!)
    df_raw = df.copy()
    for col in ["evening_congestion_idx", "grid_voltage_stability_idx", "solar_canopy_potential_kw"]:
        miss_idx = rng.choice(df_raw[df_raw["is_flagship"] == 0].index, size=int(0.018 * len(df_raw)), replace=False)
        df_raw.loc[miss_idx, col] = np.nan

    raw_csv = os.path.join(DATA_DIR, "raw_spatial_ev_zones.csv")
    df_raw.to_csv(raw_csv, index=False)
    print(f"Saved spatial GeoAI dataset: {raw_csv} ({df_raw.shape[0]} rows, {df_raw.shape[1]} columns)")
    print("Viability Class Distribution:")
    print(df_raw["viability_tier"].value_counts())
    return df


def generate_hourly_temporal_dataset():
    """
    Generates 11,520 hourly EV charging load records across:
    - 4 Urban Charging Archetypes (0: Transit Corridor, 1: Commercial/Mall, 2: Workplace/Tech, 3: Residential/Suburban)
    - 6 Seasonal Temperature Regimes in Islamabad-Rawalpindi (6°C Winter to 42°C June Peak)
    - Weekday vs Weekend (2)
    - 5 Station Sizes (2, 3, 4, 6, 8 x 120kW DC Fast Chargers)
    - 24 Hours (0..23)
    4 * 6 * 2 * 5 * 2 * 24 = 11,520 rows
    """
    rng = np.random.default_rng(2027)

    # Characteristic 24-hour utilization curves per archetype (0..1 scale)
    hours = np.arange(24)
    archetype_profiles = {
        0: 0.18 + 0.58 * np.exp(-0.5 * ((hours - 8.5) / 2.1)**2) + 0.78 * np.exp(-0.5 * ((hours - 18.0) / 2.6)**2),  # Transit Corridor
        1: 0.10 + 0.85 * np.exp(-0.5 * ((hours - 16.5) / 3.8)**2) + 0.35 * np.exp(-0.5 * ((hours - 20.5) / 2.0)**2),  # Commercial / Mall
        2: 0.08 + 0.86 * np.exp(-0.5 * ((hours - 11.5) / 3.1)**2) + 0.25 * np.exp(-0.5 * ((hours - 15.5) / 1.8)**2),  # Workplace / Tech
        3: 0.22 + 0.76 * np.exp(-0.5 * ((hours - 21.5) / 2.7)**2) + 0.32 * np.exp(-0.5 * ((hours - 1.5) / 2.0)**2),   # Suburban / Night
    }
    archetype_names = {
        0: "Transit & Highway Corridor",
        1: "Commercial & Mall Dwell Hub",
        2: "Institutional & Workplace Zone",
        3: "Suburban & Residential Catchment"
    }

    seasonal_temps = [8.0, 16.0, 24.0, 31.0, 37.0, 42.0]  # Islamabad annual range
    charger_counts = [2, 3, 4, 6, 8]

    records = []
    for arch_id, base_curve in archetype_profiles.items():
        for temp_base in seasonal_temps:
            for is_wknd in [0, 1]:
                for n_chg in charger_counts:
                    for rep in range(2):
                        for h in range(24):
                            # Diurnal temperature swing around daily mean
                            temp_h = temp_base + 5.2 * np.sin((h - 9) * np.pi / 12.0) + rng.normal(0, 0.9)
                            # IESCO Time-of-Use Peak Tariff (18:00 to 22:00 = PKR 68/kWh, Off-Peak = PKR 46/kWh)
                            is_peak_tariff = 1 if (18 <= h <= 21) else 0
                            tou_tariff = 68.0 if is_peak_tariff else 46.0

                            u = base_curve[h]
                            # Weekend modulation
                            if is_wknd == 1:
                                if arch_id == 1:      # Mall surges on weekends
                                    u *= 1.26
                                elif arch_id == 2:    # Workplace drops on weekends
                                    u *= 0.44
                                elif arch_id == 0:    # Transit shifts slightly later
                                    u *= 0.92

                            # Price elasticity response during IESCO peak tariff window (especially residential)
                            if is_peak_tariff:
                                elasticity = 0.84 if arch_id == 3 else 0.93
                                u *= elasticity
                            elif h in (22, 23) and arch_id == 3:
                                u *= 1.18  # Post-peak tariff rebound charging!

                            # Battery thermal & cabin HVAC factor (U-shaped minimum at 22°C)
                            thermal_mult = 1.0 + 0.00042 * ((temp_h - 22.0) ** 2)

                            max_rated_kw = n_chg * 120.0
                            coincident_cap_kw = n_chg * 96.0
                            expected_kw = coincident_cap_kw * np.clip(u, 0.04, 0.98) * thermal_mult
                            actual_kw = np.clip(expected_kw + rng.normal(0, 0.055 * coincident_cap_kw), 4.0, max_rated_kw * 0.96)

                            corridor_hourly_traffic = int(np.clip(4500 * u * (1.25 if arch_id == 0 else 0.85) + rng.normal(350, 180), 120, 9500))
                            overload_alert = 1 if (actual_kw > 0.78 * max_rated_kw and is_peak_tariff == 1) else 0

                            records.append({
                                "archetype_id": arch_id,
                                "archetype_name": archetype_names[arch_id],
                                "hour_of_day": h,
                                "sin_hour": round(float(np.sin(2 * np.pi * h / 24.0)), 4),
                                "cos_hour": round(float(np.cos(2 * np.pi * h / 24.0)), 4),
                                "is_weekend": is_wknd,
                                "ambient_temp_c": round(float(temp_h), 1),
                                "is_iesco_peak_tariff": is_peak_tariff,
                                "tou_tariff_pkr_kwh": tou_tariff,
                                "installed_chargers": n_chg,
                                "corridor_hourly_traffic": corridor_hourly_traffic,
                                "hourly_load_kw": round(float(actual_kw), 2),
                                "peak_overload_alert": overload_alert
                            })

    df_hr = pd.DataFrame(records)
    hr_csv = os.path.join(DATA_DIR, "hourly_ev_load_sessions.csv")
    df_hr.to_csv(hr_csv, index=False)
    print(f"Saved hourly temporal EV load dataset: {hr_csv} ({df_hr.shape[0]} rows, {df_hr.shape[1]} columns)")
    return df_hr


if __name__ == "__main__":
    print("=== Phase 1: Generating Multi-Scale Spatio-Temporal GeoAI Datasets ===")
    gdf_subs = get_iesco_substations()
    gdf_roads = get_road_corridors()
    generate_spatial_zones_dataset(gdf_subs, gdf_roads)
    generate_hourly_temporal_dataset()
    print("=== Phase 1 Dataset Generation Complete! ===")
