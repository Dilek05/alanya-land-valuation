"""OSM katmanlarını ayırır (UTM 36N), kıyı çizgisini sınırdan türetir, ilanlara koordinat verir."""
import geopandas as gpd, pandas as pd, numpy as np, unicodedata, re
from shapely.geometry import LineString, Point
from global_land_mask import globe
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
CRS = 32636; OUT = str(ROOT / 'data') + '/'
g = gpd.read_file(str(ROOT / 'data/raw/osm/alanya_osm.geojson'))
col = lambda c: g[c] if c in g else pd.Series(None, index=g.index)
bnd = g[col('boundary') == 'administrative'].to_crs(CRS)
area = bnd.geometry.iloc[0]
L = {}
L['boundary'] = bnd[['name', 'geometry']]
L['main_roads'] = g[col('highway').isin(['motorway', 'trunk', 'primary', 'secondary'])]
L['all_roads'] = g[col('highway').isin(['motorway', 'trunk', 'primary', 'secondary', 'tertiary'])]
L['transit'] = g[(col('highway') == 'bus_stop') | (col('amenity') == 'bus_station')]
L['schools'] = g[col('amenity') == 'school']
L['university'] = g[col('amenity').isin(['university', 'college'])]
L['hospitals'] = g[col('amenity') == 'hospital']
L['parks'] = g[col('leisure') == 'park']
L['rivers'] = g[col('waterway') == 'river']
L['places'] = g[col('place').notna() & col('name').notna()]
for k in L:
    if k != 'boundary': L[k] = L[k][['name', 'geometry']].to_crs(CRS)
# Şehir merkezi: place=town "Alanya" noktası
L['center'] = L['places'][g.loc[L['places'].index, 'place'].eq('town')].copy()
L['center']['geometry'] = L['center'].geometry.representative_point()
# Kıyı: ilçe sınırının denize komşu parçaları (global-land-mask, GLOBE 1 km ile tespit)
ring = area.exterior if area.geom_type == 'Polygon' else max(area.geoms, key=lambda x: x.area).exterior
pts = np.array(ring.coords); segs = []
ll = gpd.GeoSeries([Point(xy) for xy in pts], crs=CRS).to_crs(4326)
lat = ll.y.values; lon = ll.x.values
def near_sea(la, lo, r=0.012):
    return any(not globe.is_land(la + r * np.sin(a), lo + r * np.cos(a) / 0.8) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False))
flag = [near_sea(a, b) for a, b in zip(lat, lon)]
for i in range(len(pts) - 1):
    if flag[i] and flag[i + 1]: segs.append(LineString([pts[i], pts[i + 1]]))
L['coast'] = gpd.GeoDataFrame({'name': ['coast'] * len(segs)}, geometry=segs, crs=CRS)
for k, v in L.items():
    v.to_file(OUT + 'layers/osm_layers.gpkg', layer=k, driver='GPKG')
    print(f'{k:12s} {len(v):5d}')
print('kıyı uzunluğu (km):', round(L['coast'].length.sum() / 1000, 1), '| alan km²:', round(area.area / 1e6))
# --- ilanlara mahalle merkezi koordinatı ---
def norm(s):
    s = str(s).lower().replace('ı', 'i')
    s = unicodedata.normalize('NFKD', s); s = ''.join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r'\(.*?\)', '', s); s = re.sub(r'\b(mahallesi|mah|mh|koyu)\b\.?', '', s)
    return re.sub(r'[^a-z]', '', s)
pl = L['places'].copy(); pl['geometry'] = pl.geometry.representative_point()
pl['rank'] = g.loc[pl.index, 'place'].map({'village': 0, 'suburb': 1, 'neighbourhood': 2, 'town': 3, 'hamlet': 4})
pl['k'] = pl.name.map(norm); pl = pl.sort_values('rank').drop_duplicates('k')
lut = dict(zip(pl.k, pl.geometry))
d = pd.read_csv(str(ROOT / 'data/raw/listings_all_with_urls.csv'), dtype={'ilan_no': str})
d['k'] = d.mahalle.map(norm)
miss = d[~d.k.isin(lut)]
print('koordinat bulunamayan:', len(miss), miss.mahalle.value_counts().to_dict())
d = d[d.k.isin(lut)].copy()
pts = gpd.GeoSeries([lut[k] for k in d.k], crs=CRS)
d['x'] = pts.x.round(1).values; d['y'] = pts.y.round(1).values
w = pts.to_crs(4326); d['latitude'] = w.y.round(6).values; d['longitude'] = w.x.round(6).values
d.drop(columns='k').to_csv(OUT + 'raw/listings_geocoded.csv', index=False)
print('koordinatlı ilan:', len(d))
