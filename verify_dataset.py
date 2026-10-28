import json
from pathlib import Path
import pandas as pd
import numpy as np

data_dir = Path(r"C:\Users\widag\Documents\Meta\EpiKD\data")
dengue_raw_csv = Path(r"C:\Users\widag\Documents\EnSO Dashboard\Dengue\processed\dengue_monthly_21y.csv")

files = [
    "epikd_monthly_panel_21y.csv",
    "epikd_district_crosswalk.csv",
    "epikd_population_annual.csv",
    "epikd_geodata_static.csv",
    "epikd_adjacency_matrix.csv",
    "epikd_adjacency_matrix.npz",
    "epikd_adjacency_districts.json",
    "epikd_audit_report.json",
    "epikd_audit_report.md"
]

print("=== 1. FILE EXISTENCE & SIZES ===")
for f in files:
    p = data_dir / f
    sz = p.stat().st_size if p.exists() else -1
    print(f"{f:32s}: {sz:,} bytes")
    assert p.exists() and sz > 0, f"Missing or empty: {f}"

print("\n=== 2. PANEL VERIFICATION ===")
df = pd.read_csv(data_dir / "epikd_monthly_panel_21y.csv")
print(f"Rows: {len(df):,} (expected 129,528)")
assert len(df) == 129528
dups = df.duplicated(subset=["bps_kode_2025", "date"]).sum()
print(f"Duplicates on (bps_code, date): {dups}")
assert dups == 0

print(f"Unique districts: {df['bps_kode_2025'].nunique():,} (expected 514)")
assert df['bps_kode_2025'].nunique() == 514
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
assert df['date'].min() == "2004-01-01" and df['date'].max() == "2024-12-01"

print("\n=== 3. BUG 1 VERIFICATION (NaN Preservation & Zero Leakage) ===")
# Raw data check
raw_df = pd.read_csv(dengue_raw_csv)
raw_nan_cases = raw_df['cases'].isna().sum()
raw_nan_deaths = raw_df['deaths'].isna().sum()
print(f"Raw surveillance NaN cases: {raw_nan_cases:,} (expected 1,565)")
print(f"Raw surveillance NaN deaths: {raw_nan_deaths:,} (expected 2,557)")
assert raw_nan_cases == 1565
assert raw_nan_deaths == 2557

# Crosswalk mapping of raw df to check corresponding panel cells
cw = pd.read_csv(data_dir / "epikd_district_crosswalk.csv")
p_map = dict(zip(zip(cw['province'], cw['kab_kota']), cw['bps_kode_2025']))
raw_df['bps_code'] = [p_map[(p, k)] for p, k in zip(raw_df['province'], raw_df['kab_kota'])]
raw_df['date'] = raw_df['year'].astype(str) + '-' + raw_df['month'].astype(str).str.zfill(2) + '-01'

raw_non_sulut20 = raw_df[~((raw_df['year'] == 2020) & (raw_df['province'] == 'Sulawesi Utara'))]
raw_missing_case_keys = set(zip(
    raw_non_sulut20.loc[raw_non_sulut20['cases'].isna(), 'bps_code'],
    raw_non_sulut20.loc[raw_non_sulut20['cases'].isna(), 'date']
))
print(f"Unique missing case (district, date) keys (excluding repaired 2020 SULUT): {len(raw_missing_case_keys):,}")

panel_keys_missing = df[df[['bps_kode_2025', 'date']].apply(tuple, axis=1).isin(raw_missing_case_keys)]
print(f"Matched panel rows for raw NaN cases: {len(panel_keys_missing):,}")
assert panel_keys_missing['cases'].isna().all(), "Error: Some raw NaN cases were converted into non-NaN values!"
assert (panel_keys_missing['cases_observed'] == 0).all(), "Error: cases_observed is not 0 for raw NaN cases!"
assert panel_keys_missing['monthly_incidence_rate'].isna().all(), "Error: incidence rate is not NaN for raw NaN cases!"
assert int(((df['cases'].dropna() % 1) != 0).sum()) == 0, "Error: Fractional cases found in panel!"

print(f"Total non-null cases in panel: {df['cases'].notna().sum():,} (expected 122,074)")
print(f"Total cases_observed == 1: {df['cases_observed'].sum():,} (expected 122,074)")
print(f"Total cases_observed == 0: {(df['cases_observed'] == 0).sum():,} (expected 7,454 = 5,904 grid missing + 1,550 raw NaNs)")
assert df['cases'].notna().sum() == 122074
assert df['cases_observed'].sum() == 122074
assert (df['cases_observed'] == 0).sum() == 7454
assert (df.loc[df['cases_observed'] == 0, 'cases'].isna()).all()

print("\n=== 4. BUG 2 VERIFICATION (Elevation Partition Leakage Prevention) ===")
geo = pd.read_csv(data_dir / "epikd_geodata_static.csv")
print(f"Static geodata rows: {len(geo)} (expected 514)")
assert len(geo) == 514

elev_obs_districts = geo['elevation_observed'].sum()
elev_unobs_districts = (geo['elevation_observed'] == 0).sum()
elev_nan_districts = geo['mean_mdpl'].isna().sum()
print(f"Districts with elevation observed: {elev_obs_districts} (expected 491)")
print(f"Districts with elevation unobserved: {elev_unobs_districts} (expected 23)")
print(f"Districts with mean_mdpl == NaN: {elev_nan_districts} (expected 23)")
assert elev_obs_districts == 491
assert elev_unobs_districts == 23
assert elev_nan_districts == 23
assert (geo.loc[geo['elevation_observed'] == 0, 'mean_mdpl'].isna()).all()
assert (geo.loc[geo['elevation_observed'] == 1, 'mean_mdpl'].notna()).all()

# Check in panel as well
panel_elev_unobs = (df['elevation_observed'] == 0).sum()
panel_elev_nan = df['mean_mdpl'].isna().sum()
print(f"Panel rows with elevation_observed == 0: {panel_elev_unobs:,} (expected 23 * 252 = 5,796)")
print(f"Panel rows with mean_mdpl == NaN: {panel_elev_nan:,} (expected 5,796)")
assert panel_elev_unobs == 5796
assert panel_elev_nan == 5796
assert (df.loc[df['elevation_observed'] == 0, 'mean_mdpl'].isna()).all()
assert (df.loc[df['elevation_observed'] == 1, 'mean_mdpl'].notna()).all()

print("\n=== 5. BUG 3 VERIFICATION (Modern 38 Provinces & Papua Split) ===")
provinces_panel = df['province'].unique()
provinces_geo = geo['province'].unique()
print(f"Unique provinces in panel: {len(provinces_panel)} (expected 38)")
print(f"Unique provinces in static geodata: {len(provinces_geo)} (expected 38)")
assert len(provinces_panel) == 38
assert len(provinces_geo) == 38

papua_provinces = [p for p in provinces_panel if 'Papua' in p]
print(f"Papua provinces in panel: {sorted(papua_provinces)}")
assert sorted(papua_provinces) == [
    'Papua', 'Papua Barat', 'Papua Barat Daya', 'Papua Pegunungan', 'Papua Selatan', 'Papua Tengah'
]

papua_counts = df.groupby('province')['bps_kode_2025'].nunique()[papua_provinces]
expected_papua_counts = {
    'Papua': 9, 'Papua Barat': 7, 'Papua Barat Daya': 6,
    'Papua Pegunungan': 8, 'Papua Selatan': 4, 'Papua Tengah': 8
}
print(f"Papua district distribution in panel:\n{papua_counts}")
for prov, cnt in expected_papua_counts.items():
    assert papua_counts[prov] == cnt, f"Mismatch for {prov}: got {papua_counts[prov]}, expected {cnt}"

assert 'historical_province' in df.columns, "Missing historical_province column in panel!"
hist_prov_count = df['historical_province'].notna().sum()
print(f"Rows with historical_province recorded: {hist_prov_count:,} (expected 123,624)")
assert hist_prov_count == 123624

print("\n=== 6. CLIMATE & ADJACENCY MATRIX VERIFICATION ===")
print(f"Climate observed months: {df['rainfall_available'].sum():,} ({df['rainfall_available'].mean():.2%})")
unobserved_districts = df.groupby('bps_kode_2025')['rainfall_available'].mean()
missing_clim_count = (unobserved_districts == 0).sum()
observed_clim_districts = (unobserved_districts > 0).sum()
print(f"Districts with 0 climate records: {missing_clim_count} (expected 23, due to 14.27 being obsolete Batam)")
print(f"Districts with climate records: {observed_clim_districts} (expected 491)")
assert missing_clim_count == 23
assert observed_clim_districts == 491

npz = np.load(data_dir / "epikd_adjacency_matrix.npz")
W = npz['W']
print(f"W shape: {W.shape}")
assert W.shape == (514, 514)
row_sums = W.sum(axis=1)
islands = (row_sums == 0).sum()
non_islands = (np.isclose(row_sums, 1.0)).sum()
print(f"Islands (row sum = 0): {islands} (expected 32)")
print(f"Connected districts (row sum = 1): {non_islands} (expected 482)")
assert islands == 32
assert non_islands == 482
assert geo['is_island'].sum() == 32

print("\n=== 7. CROSSWALK VERIFICATION ===")
print(f"Crosswalk rows: {len(cw)} (expected 1,532)")
assert len(cw) == 1532
assert cw['bps_kode_2025'].isna().sum() == 0

print("\n=======================================================")
print("   ALL 3 AUDIT BUG FIXES AND ASSERTIONS PASSED 100%!")
print("=======================================================")
