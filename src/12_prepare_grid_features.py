"""Web uygulamasının yeniden eğitimden sonra haritayı hızlıca yeniden çizebilmesi için
90 m'lik grid hücrelerinin özelliklerini önceden hesaplar (30 m katmanlardan, her 3. piksel)."""
import numpy as np, geopandas as gpd, rasterio, json, warnings
from rasterio.features import rasterize
from scipy.ndimage import uniform_filter
warnings.filterwarnings('ignore')
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
L = ROOT / 'data/layers'; A = ROOT / 'app/assets'
with rasterio.open(L / 'alanya_features_30m.tif') as s:
    F = s.read().astype('float32'); T = s.transform; H, W = s.height, s.width; names = list(s.descriptions)
with rasterio.open(L / 'osm_distances_30m.tif') as s:
    D = s.read().astype('float32'); dnames = list(s.descriptions)
def nanmean7(a):
    v = np.isfinite(a); sm = uniform_filter(np.where(v, a, 0), 7); c = uniform_filter(v.astype('float32'), 7)
    with np.errstate(invalid='ignore'): return np.where(c > 0, sm / c, np.nan)
RS = np.stack([nanmean7(F[i]) for i in range(len(names))])
bnd = gpd.read_file(L / 'osm_layers.gpkg', layer='boundary')
mask = rasterize(((g, 1) for g in bnd.geometry), out_shape=(H, W), transform=T) == 1
mask &= np.isfinite(RS).all(0) & np.isfinite(F).all(0)
rr, cc = np.meshgrid(np.arange(1, H, 3), np.arange(1, W, 3), indexing='ij')
sel = mask[rr, cc]; r, c = rr[sel], cc[sel]
x = T.c + (c + 0.5) * T.a; y = T.f + (r + 0.5) * T.e
np.savez_compressed(A / 'grid_90m.npz', r=(r // 3).astype('int32'), c=(c // 3).astype('int32'),
                    x=x.astype('float32'), y=y.astype('float32'),
                    rs=RS[:, r, c].T.astype('float32'), dist=D[:, r, c].T.astype('float32'),
                    rs_names=np.array(names), dist_names=np.array(dnames),
                    shape=np.array([len(range(1, H, 3)), len(range(1, W, 3))]),
                    transform=np.array([T.c, T.f, 90.0]))
# mahalle/köy noktaları → en yakın grid hücresi
pl = gpd.read_file(L / 'osm_layers.gpkg', layer='places'); pt = pl.geometry.representative_point()
from scipy.spatial import cKDTree
d, idx = cKDTree(np.c_[x, y]).query(np.c_[pt.x, pt.y])
ok = d < 300
json.dump({'name': pl.name[ok].tolist(), 'cell': idx[ok].tolist(),
           'lat': pt[ok].to_crs(4326).y.round(5).tolist(), 'lon': pt[ok].to_crs(4326).x.round(5).tolist()},
          open(A / 'grid_places.json', 'w'), ensure_ascii=False)
print('hücre:', sel.sum(), '| yer:', int(ok.sum()))
