// =====================================================================
// CME434 – Uydu özellik katmanları (Alanya)
// Tek çok bantlı GeoTIFF üretir: 30 m, EPSG:32636 (UTM 36N)
// Kullanım: code.earthengine.google.com → yapıştır → Run → Tasks → RUN
// =====================================================================

var gb = ee.FeatureCollection('WM/geoLab/geoBoundaries/600/ADM2')
  .filter(ee.Filter.eq('shapeGroup', 'TUR'))
  .filter(ee.Filter.eq('shapeName', 'Alanya'));
var gaul = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM0_NAME', 'Turkey'))
  .filter(ee.Filter.eq('ADM2_NAME', 'Alanya'));
var aoi = ee.FeatureCollection(ee.Algorithms.If(gb.size().gt(0), gb, gaul));
var geom = aoi.geometry().buffer(500);  // kıyıdaki ilanlar için 500 m pay

// --- 1) Sentinel-2 (ESA/Copernicus), 2026 bulutsuz medyan ----------------
function maskS2(img) {
  var scl = img.select('SCL');
  // 3 gölge, 8-9 bulut, 10 ince bulut (cirrus)
  var ok = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10));
  return img.updateMask(ok).divide(10000);
}
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(geom).filterDate('2026-01-01', '2026-12-01')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
  .map(maskS2).median();
var ndvi  = s2.normalizedDifference(['B8', 'B4']).rename('ndvi');    // bitki örtüsü
var ndbi  = s2.normalizedDifference(['B11', 'B8']).rename('ndbi');   // yapılaşma
var mndwi = s2.normalizedDifference(['B3', 'B11']).rename('mndwi');  // su

// --- 2) VIIRS gece ışığı (NOAA), son 12 ay ortalaması --------------------
var viirs = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate('2024-12-01', '2026-12-01').select('avg_rad').mean().rename('night_light');

// --- 3) Copernicus DEM GLO-30: yükseklik ve eğim -------------------------
var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').filterBounds(geom).select('DEM');
var dem = demCol.mosaic().setDefaultProjection(demCol.first().projection()).rename('elevation');
var slope = ee.Terrain.slope(dem).rename('slope');

// --- 4) ESA WorldCover 2021: 500 m çevredeki yapılı alan oranı ----------
var wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');
var builtShare = wc.eq(50).reduceNeighborhood({
  reducer: ee.Reducer.mean(), kernel: ee.Kernel.circle(500, 'meters')
}).rename('built_share_500m');

// --- 5) GHSL (Avrupa Komisyonu JRC): yapılaşma değişimi 2015 → 2025 ------
var b15 = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_S/2015').select('built_surface');
var b25 = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_S/2025').select('built_surface');
var builtChange = b25.subtract(b15).rename('built_change_2015_2025');  // m² / 100 m hücre

// --- 6) Birleştir ve dışa aktar ------------------------------------------
var stack = ee.Image.cat([ndvi, ndbi, mndwi, viirs, dem, slope, builtShare, builtChange])
  .toFloat().clip(geom);
print('Bantlar:', stack.bandNames());

Map.centerObject(geom, 10);
Map.addLayer(ndvi.clip(geom), {min: -0.2, max: 0.8, palette: ['brown', 'yellow', 'green']}, 'NDVI');
Map.addLayer(dem.clip(geom), {min: 0, max: 2500}, 'Yükseklik', false);

Export.image.toDrive({
  image: stack, description: 'alanya_features_30m', folder: 'cme434',
  region: geom, scale: 30, crs: 'EPSG:32636', maxPixels: 1e10
});
