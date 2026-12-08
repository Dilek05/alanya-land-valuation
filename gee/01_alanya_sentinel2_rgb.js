// =====================================================================
// CME434 Final Projesi – Faz 0
// Alanya çalışma alanı sınırı + güncel Sentinel-2 RGB görüntüsü (tarihli)
// Kullanım: code.earthengine.google.com → yeni script → bu kodu yapıştır → Run
// =====================================================================

// 1) Alanya ilçe sınırı (geoBoundaries ADM2, OpenStreetMap kaynaklı)
var gb = ee.FeatureCollection('WM/geoLab/geoBoundaries/600/ADM2')
  .filter(ee.Filter.eq('shapeGroup', 'TUR'))
  .filter(ee.Filter.eq('shapeName', 'Alanya'));

// Yedek kaynak: FAO GAUL 2015 (geoBoundaries'te bulunamazsa)
var gaul = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM0_NAME', 'Turkey'))
  .filter(ee.Filter.eq('ADM2_NAME', 'Alanya'));

var aoi = ee.FeatureCollection(ee.Algorithms.If(gb.size().gt(0), gb, gaul));
var geom = aoi.geometry();
print('geoBoundaries kayıt sayısı (1 olmalı):', gb.size());
print('Alan (km²):', geom.area(100).divide(1e6));

// 2) Son 3 ayın Sentinel-2 görüntüleri
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(geom)
  .filterDate('2026-09-01', '2026-11-29')
  .map(function (img) { return img.set('gun', img.date().format('YYYY-MM-dd')); });

// 3) Alanı tam kaplayan (en çok karo içeren) günler içinden en az bulutlu günü seç
var gunler = ee.List(s2.aggregate_array('gun')).distinct();
var ozet = ee.FeatureCollection(gunler.map(function (g) {
  var c = s2.filter(ee.Filter.eq('gun', g));
  return ee.Feature(null, {gun: g, karo: c.size(), bulut: c.aggregate_mean('CLOUDY_PIXEL_PERCENTAGE')});
}));
var enIyi = ee.Feature(ozet.filter(ee.Filter.eq('karo', ozet.aggregate_max('karo')))
  .sort('bulut').first());
var tarih = ee.String(enIyi.get('gun'));
print('Seçilen görüntü tarihi:', tarih, 'Ortalama bulut (%):', enIyi.get('bulut'));

var rgb = s2.filter(ee.Filter.eq('gun', tarih)).mosaic().clip(geom);
var vis = {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000, gamma: 1.2};

// 4) Haritada göster + tarih etiketi
Map.centerObject(geom, 10);
Map.addLayer(rgb, vis, 'Sentinel-2 RGB');
Map.addLayer(ee.Image().paint(aoi, 0, 2), {palette: 'yellow'}, 'Alanya sınırı');
tarih.evaluate(function (t) {
  Map.add(ui.Label('Alanya · Sentinel-2 L2A RGB (B4-B3-B2) · Görüntü tarihi: ' + t,
    {position: 'bottom-left', fontWeight: 'bold', fontSize: '14px', padding: '6px'}));
});

// 5) Dışa aktar (Tasks sekmesinden RUN'a bas → Google Drive'a iner)
Export.table.toDrive({collection: aoi, description: 'alanya_study_area', fileFormat: 'GeoJSON'});
Export.image.toDrive({
  image: rgb.visualize(vis), description: 'alanya_sentinel2_rgb',
  region: geom, scale: 20, crs: 'EPSG:32636', maxPixels: 1e10
});
