# Epi-KD 21-Year Panel Dataset Audit Report

**Generated:** 2026-10-27T14:20:14Z  
**Time Span:** 2004-01-01 to 2024-12-01 (21 years, 252 months)  
**Total Districts:** 514  
**Total Modern Provinces (2024):** 38  
**Total Panel Rows:** 129,528 (complete balanced grid: 514 x 252)

---

## 1. Executive Summary & Verification Checklist

- [x] **Geography & BPS Crosswalk:** All 1,532 raw `(province, kab_kota)` pairs in 21-year dengue surveillance mapped with 100% precision to official 2025 BPS codes (`bps_kode_2025`).
- [x] **Kabupaten vs. Kota Disambiguation:** 0 collisions remaining (all 41 historical collisions resolved).
- [x] **Missing Surveillance Preservation:** Used `min_count=1` aggregation to preserve all 1,565 raw missing case NaNs and 2,557 death NaNs without converting to fake 0.0s.
- [x] **In-Source Duplicate Resolution:** Exactly 60 genuine same-month duplicate rows identified in original government spreadsheets and cleanly aggregated per Section 3 of `EpiKD.txt`.
- [x] **Papua 2023 Province Split & Modern 38 Provinces:** Verified 100% seamless continuity under stable `bps_kode_2025`; mapped modern 2024 provinces distinguishing all 6 Papua provinces while preserving `historical_province`.
- [x] **Partition Leakage-Free Elevation:** Unmeasured districts (23) preserved strictly as `NaN` in static geodata and panel to allow downstream training preprocessor to impute from training fold medians.
- [x] **Population Provenance:** Extracted origin-known annual population directly from `INA-2004.XLS` to `INA-2024.xlsx` surveillance workbooks; strictly forward-carried without future backward-filling leakage.
- [x] **Climate & Leakage-Free Covariates:** Raw monthly rainfall, min/max temperatures, NOAA ONI/Nino3.4, and daily-derived `dry_days` (<1.0 mm) joined with explicit availability indicators; no full-period climatological anomalies.
- [x] **Static Geography & Spatial Graph:** 514 centroid coordinates, elevation, and 514x514 row-normalized shared-border adjacency matrix `W` computed from `geoBoundaries-IDN-ADM2.geojson` with 32 isolated island districts correctly identified and flagged.

---

## 2. Key Audit Statistics

| Component | Metric | Value |
|---|---|---|
| Surveillance Records | Raw rows processed | 123,684 |
| Surveillance Records | Deduplicated monthly rows | 123,624 |
| Surveillance Records | Raw missing case NaNs preserved | 1,550 |
| Surveillance Records | Observed case months | 122,074 (94.25%) |
| Surveillance Records | Missing case months | 7,454 (5,904 grid months + 1,565 surveillance NaNs) |
| BPS Master | Official districts | 514 |
| Modern Provinces | Standard provinces (2024) | 38 (including 6 Papua provinces) |
| Elevation | Districts observed / unobserved | 491 observed / 23 unmeasured (preserved as NaN) |
| Population | Coverage (raw + forward-carried) | 88.22% |
| Climate | Districts observed | 491 / 514 (95.53% of district-months) |
| Climate | Dry-day definition | Days in month with daily precipitation < 1.0 mm |
| Spatial Graph | Total undirected shared-border edges | 996 |
| Spatial Graph | Average degree | 3.88 |
| Spatial Graph | Island districts (degree = 0) | 32 |

---

## 3. Output Datasets in `C:\Users\widag\Documents\Meta\EpiKD\data\`

1. **`epikd_monthly_panel_21y.csv`**: Primary unified balanced panel (129,528 rows).
2. **`epikd_district_crosswalk.csv`**: Complete mapping from all 1,532 raw (province, district) pairs to standard 2025 BPS codes.
3. **`epikd_population_annual.csv`**: Origin-known annual population by district-year (2004–2024).
4. **`epikd_geodata_static.csv`**: Coordinates, elevation (unmeasured as NaN), island flags, neighbor degrees, and modern 38 provinces.
5. **`epikd_adjacency_matrix.csv` / `.npz`**: 514x514 row-normalized shared-border adjacency matrix `W`.
6. **`epikd_audit_report.json`**: Machine-readable audit payload.
