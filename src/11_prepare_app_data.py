"""Web uygulaması için hafif veri: sıkıştırılmış rasterlar, WGS84 bindirme PNG'leri, sınır, mahalle endeksi."""
import numpy as np, pandas as pd, geopandas as gpd, rasterio, json, warnings
from rasterio.warp import calculate_default_transform, reproject, Resampling
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from PIL import Image
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
warnings.filterwarnings('ignore')
R = str(ROOT) + '/'; L = R + 'data/layers/'; A = R + 'app/assets/'
# 1) Özellik rasterını sıkıştır (GitHub 100 MB sınırı)
with rasterio.open(L + 'alanya_features_30m.tif') as s:
    arr = s.read(); prof = s.profile | {'compress': 'deflate', 'predictor': 3, 'tiled': True, 'blockxsize': 256, 'blockysize': 256}
    desc = s.descriptions
with rasterio.open(L + 'alanya_features_30m_c.tif', 'w', **prof) as o:
    o.write(arr); [o.set_band_description(i + 1, d) for i, d in enumerate(desc)]
# 2) Değer ve endeks bindirmeleri (EPSG:4326, ~90 m)
with rasterio.open(R + 'data/processed/value_grid_30m.tif') as s:
    tr, w, h = calculate_default_transform(s.crs, 'EPSG:4326', s.width, s.height, *s.bounds, resolution=0.0009)
    out = np.full((2, h, w), np.nan, 'float32')
    for b in (1, 2):
        reproject(s.read(b), out[b - 1], src_transform=s.transform, src_crs=s.crs, dst_transform=tr, dst_crs='EPSG:4326',
                  resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
west, north = tr.c, tr.f; east, south = west + w * tr.a, north + h * tr.e
bounds = [[south, west], [north, east]]
def png(a, cmap, norm, fn):
    rgba = (plt.get_cmap(cmap)(norm(a)) * 255).astype('uint8'); rgba[..., 3] = np.where(np.isfinite(a), 190, 0)
    Image.fromarray(rgba).save(A + fn, optimize=True)
v, ix = out
png(v, 'RdYlGn_r', matplotlib.colors.LogNorm(np.nanpercentile(v, 2), np.nanpercentile(v, 99)), 'value_overlay.png')
png(ix, 'RdYlBu_r', matplotlib.colors.TwoSlopeNorm(vmin=np.nanpercentile(ix, 2), vcenter=100, vmax=np.nanpercentile(ix, 99)), 'index_overlay.png')
json.dump({'bounds': bounds, 'value_range': [float(np.nanpercentile(v, 2)), float(np.nanpercentile(v, 99))],
           'index_range': [float(np.nanpercentile(ix, 2)), float(np.nanpercentile(ix, 99))]}, open(A + 'overlays.json', 'w'))
# 3) Sınır (WGS84)
gpd.read_file(L + 'osm_layers.gpkg', layer='boundary').to_crs(4326).to_file(A + 'boundary.geojson', driver='GeoJSON')
# 4) Mahalle bazında endeks (mahalle/köy merkezindeki tahmin)
pl = gpd.read_file(L + 'osm_layers.gpkg', layer='places'); pl['geometry'] = pl.geometry.representative_point()
with rasterio.open(R + 'data/processed/value_grid_30m.tif') as s:
    vals = np.array([x for x in s.sample(list(zip(pl.geometry.x, pl.geometry.y)))])
pl['tahmin_tl_m2'] = vals[:, 0].round(0); pl['endeks'] = vals[:, 1].round(0)
pl = pl.dropna(subset=['endeks']).to_crs(4326)
pl.assign(lat=pl.geometry.y.round(5), lon=pl.geometry.x.round(5))[['name', 'tahmin_tl_m2', 'endeks', 'lat', 'lon']] \
  .sort_values('endeks', ascending=False).to_csv(A + 'mahalle_endeks.csv', index=False)
print('overlay', out.shape, 'mahalle', len(pl))
