"""Faz 3: temizlik + uydu özellikleri + regression_dataset.csv + Moran's I / LISA."""
import numpy as np, pandas as pd, geopandas as gpd, rasterio, json
from scipy.ndimage import generic_filter
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
R = str(ROOT) + '/'
d = pd.read_csv(R + 'data/raw/listings_osm_with_urls.csv', dtype={'ilan_no': str})
log = {'baslangic': len(d)}
# --- temizlik ---
d = d[(d.area_m2 >= 100) & (d.area_m2 <= 200_000) & d.fiyat.gt(0)]
log['alan_filtresi_sonrasi'] = len(d)
lu = np.log(d.unit_tl_m2); q1, q3 = lu.quantile([.25, .75]); iqr = q3 - q1
d = d[(lu >= q1 - 1.5 * iqr) & (lu <= q3 + 1.5 * iqr)].copy()
log['aykiri_deger_sonrasi'] = len(d)
# --- uydu özellikleri: 7x7 piksel (~100 m yarıçap) ortalaması ---
with rasterio.open(R + 'data/layers/alanya_features_30m.tif') as r:
    A = r.read(); names = list(r.descriptions)
    rows, cols = rasterio.transform.rowcol(r.transform, d.x.values, d.y.values)
rows, cols = np.array(rows), np.array(cols)
for i, n in enumerate(names):
    vals = []
    for rr, cc in zip(rows, cols):
        w = A[i, max(rr-3, 0):rr+4, max(cc-3, 0):cc+4]
        vals.append(np.nanmean(w) if np.isfinite(w).any() else np.nan)
    d[n] = np.round(vals, 4)
nan_rows = d[names].isna().any(axis=1)
log['uydu_kapsami_disinda'] = int(nan_rows.sum())
d = d[~nan_rows].copy()
# --- ilan özellikleri ---
d['log_area'] = np.log(d.area_m2).round(4)
d['hisseli'] = d.hisseli.astype(int)
d['emlak_ofisi'] = d.kimden.eq('Emlak ofisi').astype(int)
imar = pd.get_dummies(d.imar_durumu, prefix='imar').astype(int)
d = pd.concat([d, imar], axis=1)
osm = ['dist_center', 'dist_main_road', 'dist_any_road', 'dist_transit', 'dist_school', 'dist_university',
       'dist_hospital', 'dist_park', 'dist_river', 'dist_coast']
FEATURES = ['log_area', 'hisseli', 'emlak_ofisi'] + list(imar.columns) + names + osm
d = d.rename(columns={'fiyat': 'price_tl'})
d.insert(0, 'row_id', [f'L{i:03d}' for i in range(1, len(d) + 1)])   # anonim kimlik; ilan_no eşleşmesi özel ekte
out = d[['row_id', 'ilan_no', 'ilan_tarihi', 'latitude', 'longitude', 'x', 'y', 'mahalle', 'imar_durumu', 'area_m2', 'price_tl',
         'unit_tl_m2'] + FEATURES]
out.to_csv(R + 'data/raw/regression_dataset_with_ids.csv', index=False)          # gizli (ilan_no var)
pub = out.drop(columns=['ilan_no'])
pub.to_csv(R + 'data/processed/regression_dataset.csv', index=False)              # yayınlanabilir
g = gpd.GeoDataFrame(pub, geometry=gpd.points_from_xy(pub.x, pub.y), crs=32636)
g.to_file(R + 'data/processed/value_points.gpkg', layer='value_points', driver='GPKG')
import warnings; warnings.filterwarnings('ignore')
g.to_file(R + 'data/processed/value_points.shp', encoding='utf-8')
g.to_crs(4326).to_file(R + 'data/processed/value_points.geojson', driver='GeoJSON')
pub.drop(columns=FEATURES).to_csv(R + 'data/processed/value_points.csv', index=False)
json.dump({'features': FEATURES, 'cleaning': log | {'son': len(d)}}, open(R + 'data/processed/meta.json', 'w'), indent=1, ensure_ascii=False)
print(log, '→ son:', len(d), '| özellik sayısı:', len(FEATURES))
print(d.unit_tl_m2.describe().round(0).to_string())
