import geopandas as gpd, pandas as pd
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
P = str(ROOT / 'data/layers/osm_layers.gpkg')
d = pd.read_csv(str(ROOT / 'data/raw/listings_geocoded.csv'), dtype={'ilan_no': str})
pts = gpd.GeoSeries(gpd.points_from_xy(d.x, d.y), crs=32636)
feat = {'dist_center': 'center', 'dist_main_road': 'main_roads', 'dist_any_road': 'all_roads',
        'dist_transit': 'transit', 'dist_school': 'schools', 'dist_university': 'university',
        'dist_hospital': 'hospitals', 'dist_park': 'parks', 'dist_river': 'rivers', 'dist_coast': 'coast'}
for c, layer in feat.items():
    u = gpd.read_file(P, layer=layer).geometry.union_all()
    d[c] = pts.distance(u).round(0).values
d.to_csv(str(ROOT / 'data/raw/listings_osm_with_urls.csv'), index=False)
print(d[list(feat)].describe().loc[['min', '50%', 'max']].round(0).to_string())
print(d[list(feat) + ['unit_tl_m2']].corr(method='spearman')['unit_tl_m2'].round(2).to_string())
