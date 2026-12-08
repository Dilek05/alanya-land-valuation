"""Faz 5: 30 m grid'de tahmin + fiyat endeksi (medyan=100). Ayrıca web uygulaması için mesafe rasterlarını üretir."""
import numpy as np, pandas as pd, geopandas as gpd, rasterio, joblib, json, warnings
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt, uniform_filter
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = str(ROOT) + '/'; L = R + 'data/layers/'
src = rasterio.open(L + 'alanya_features_30m.tif'); A = src.read(); T = src.transform; H, W = src.height, src.width
prof = src.profile.copy(); names = list(src.descriptions)
# 1) Uydu bantları: 7x7 nan-duyarlı ortalama (ilanlarla aynı yöntem)
def nanmean7(a):
    v = np.isfinite(a); s = uniform_filter(np.where(v, a, 0), 7); c = uniform_filter(v.astype(float), 7)
    with np.errstate(invalid='ignore'): return np.where(c > 0, s / c, np.nan)
RS = np.stack([nanmean7(A[i]) for i in range(len(names))])
# 2) OSM mesafe rasterları (metre)
layers = {'dist_center': 'center', 'dist_main_road': 'main_roads', 'dist_any_road': 'all_roads', 'dist_transit': 'transit',
          'dist_school': 'schools', 'dist_university': 'university', 'dist_hospital': 'hospitals', 'dist_park': 'parks',
          'dist_river': 'rivers', 'dist_coast': 'coast'}
D = []
for k, lay in layers.items():
    g = gpd.read_file(L + 'osm_layers.gpkg', layer=lay)
    m = rasterize(((geom, 1) for geom in g.geometry), out_shape=(H, W), transform=T, all_touched=True)
    D.append(distance_transform_edt(m == 0) * 30.0)
D = np.stack(D).astype('float32')
p = prof | {'count': len(layers), 'dtype': 'float32', 'compress': 'deflate', 'nodata': None}
with rasterio.open(L + 'osm_distances_30m.tif', 'w', **p) as o:
    o.write(D); [o.set_band_description(i + 1, k) for i, k in enumerate(layers)]
# 3) Alan maskesi: OSM ilçe sınırı ∩ uydu verisi olan pikseller
bnd = gpd.read_file(L + 'osm_layers.gpkg', layer='boundary')
mask = rasterize(((g, 1) for g in bnd.geometry), out_shape=(H, W), transform=T) == 1
mask &= np.isfinite(RS).all(0) & np.isfinite(A).all(0)
# 4) Varsayılan senaryo: medyan alan, müstakil tapu, emlak ofisi, imar "Belirtilmemis"
M = joblib.load(R + 'models/model_v1_20261208.joblib'); FEAT = M['features']
dset = pd.read_csv(R + 'data/processed/regression_dataset.csv')
default = {f: 0.0 for f in FEAT}
default.update({'log_area': float(np.log(dset.area_m2.median())), 'hisseli': 0, 'emlak_ofisi': 1, 'imar_Belirtilmemis': 1})
idx = np.where(mask.ravel())[0]; X = pd.DataFrame({f: np.full(idx.size, default.get(f, 0.0), 'float32') for f in FEAT})
for i, n in enumerate(names): X[n] = RS[i].ravel()[idx]
for i, k in enumerate(layers): X[k] = D[i].ravel()[idx]
pred = np.full(H * W, np.nan, 'float32')
for s in range(0, idx.size, 300_000):
    pred[idx[s:s + 300_000]] = np.exp(M['model'].predict(X.iloc[s:s + 300_000][FEAT]))
pred = pred.reshape(H, W); med = float(np.nanmedian(pred)); index = pred / med * 100
p1 = prof | {'count': 2, 'dtype': 'float32', 'compress': 'deflate', 'nodata': np.nan}
with rasterio.open(R + 'data/processed/value_grid_30m.tif', 'w', **p1) as o:
    o.write(np.stack([pred, index])); o.set_band_description(1, 'pred_tl_m2'); o.set_band_description(2, 'price_index_median100')
json.dump({'default_scenario': default, 'median_pred_tl_m2': med, 'cells': int(idx.size)},
          open(R + 'data/processed/value_grid_meta.json', 'w'), indent=1)
print('hücre:', idx.size, '| medyan tahmin TL/m²:', round(med), '| min/max:', round(np.nanmin(pred)), round(np.nanmax(pred)))
# 5) Haritalar
ext = [T.c, T.c + W * 30, T.f - H * 30, T.f]; coast = gpd.read_file(L + 'osm_layers.gpkg', layer='coast')
for arr, fn, title, cmap, norm in [
        (pred, '06_value_map_tl_m2.png', 'Tahmini arsa değeri (TL/m²) – Random Forest, 30 m', 'RdYlGn_r',
         matplotlib.colors.LogNorm(vmin=np.nanpercentile(pred, 2), vmax=np.nanpercentile(pred, 99))),
        (index, '07_price_index_map.png', 'Fiyat endeksi (Alanya medyanı = 100)', 'RdYlBu_r',
         matplotlib.colors.TwoSlopeNorm(vmin=np.nanpercentile(index, 2), vcenter=100, vmax=np.nanpercentile(index, 99)))]:
    f, ax = plt.subplots(figsize=(11, 7.5)); im = ax.imshow(arr, extent=ext, cmap=cmap, norm=norm)
    bnd.boundary.plot(ax=ax, color='k', lw=.5); coast.plot(ax=ax, color='deepskyblue', lw=1.2)
    plt.colorbar(im, ax=ax, shrink=.7); ax.set_title(title + '\nVarsayılan senaryo: medyan alan, müstakil tapu, imar belirtilmemiş')
    ax.set_axis_off(); plt.savefig(R + 'figures/' + fn, dpi=120, bbox_inches='tight'); plt.close()
