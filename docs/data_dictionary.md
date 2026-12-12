# Data dictionary – `data/processed/regression_dataset.csv`

302 listings · target: `unit_tl_m2` · CRS of `x`, `y`: EPSG:32636 (WGS 84 / UTM 36N)
**Why `row_id` instead of `ilan_no`:** the guideline asks for `ilan_no` in the dataset but also says İlan No must not be published on GitHub/Zenodo. The public file therefore uses an anonymous `row_id`; the private appendix lists `row_id → İlan No → URL`.

Satellite features are the mean of a 7×7 pixel window (~100 m radius) around each point.

| Column | Unit | Source | Date | Resolution |
|---|---|---|---|---|
| row_id | text (L001…L302) | anonymous listing ID; maps to the real İlan No only in the private report appendix (Appendix A) | – | – |
| latitude, longitude | degrees (WGS84) | OSM place node of the listing's neighbourhood | OSM export 08.12.2026 | neighbourhood centroid |
| x, y | m (UTM 36N) | derived from latitude/longitude | – | – |
| mahalle | text | listing page | 08.12.2026 | – |
| ilan_tarihi | date | listing page | Nov–Dec 2026 | – |
| imar_durumu | category | listing title (keyword rules) | 08.12.2026 | – |
| area_m2 | m² | listing | 08.12.2026 | – |
| price_tl | TL | listing | 08.12.2026 | – |
| **unit_tl_m2** | TL/m² | price_tl / area_m2 (**target**) | – | – |
| log_area | ln(m²) | ln(area_m2) | – | – |
| hisseli | 0/1 | listing title contains "hisse" (shared title deed) | – | – |
| emlak_ofisi | 0/1 | listed by a real-estate office | – | – |
| imar_* (6) | 0/1 | one-hot of imar_durumu | – | – |
| ndvi | index | Sentinel-2 L2A (COPERNICUS/S2_SR_HARMONIZED), cloud-masked median, (B8−B4)/(B8+B4) | 2026 | 10 m (exported 30 m) |
| ndbi | index | Sentinel-2 L2A, (B11−B8)/(B11+B8) | 2026 | 20 m (exported 30 m) |
| mndwi | index | Sentinel-2 L2A, (B3−B11)/(B3+B11) | 2026 | 20 m (exported 30 m) |
| night_light | nW/cm²/sr | NOAA VIIRS DNB monthly (VCMSLCFG), mean | Dec 2024–Nov 2026 | ~460 m |
| elevation | m | Copernicus DEM GLO-30 | 2021 release | 30 m |
| slope | degrees | derived from Copernicus DEM | – | 30 m |
| built_share_500m | 0–1 | ESA WorldCover v200, share of built-up (class 50) within 500 m | 2021 | 10 m |
| built_change_2015_2025 | m² per 100 m cell | JRC GHSL GHS-BUILT-S P2023A, 2025 − 2015 | 2015, 2025 | 100 m |
| dist_center | m | Euclidean distance to OSM place=town "Alanya" | OSM 08.12.2026 | 30 m raster for map |
| dist_main_road | m | OSM highway = motorway/trunk/primary/secondary | OSM 08.12.2026 | vector |
| dist_any_road | m | above + tertiary | OSM 08.12.2026 | vector |
| dist_transit | m | OSM highway=bus_stop, amenity=bus_station | OSM 08.12.2026 | vector |
| dist_school | m | OSM amenity=school | OSM 08.12.2026 | vector |
| dist_university | m | OSM amenity=university/college | OSM 08.12.2026 | vector |
| dist_hospital | m | OSM amenity=hospital | OSM 08.12.2026 | vector |
| dist_park | m | OSM leisure=park | OSM 08.12.2026 | vector |
| dist_river | m | OSM waterway=river | OSM 08.12.2026 | vector |
| dist_coast | m | seaward segments of the OSM district boundary (sea detected with global-land-mask, GLOBE 1 km) | – | vector |
Data dictionary reviewed by Saliha ÇELİK.
