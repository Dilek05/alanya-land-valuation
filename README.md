# A GIS and ML-Based Land Parcel Valuation System for Decision Support – Alanya

**Course:** CME434 Geographic Information Systems, Department of Computer Engineering, Karabük University
Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

| Group member | Student no |
|---|---|
| Dilek ÜNLÜ | 2210213049 |
| Saliha ÇELİK | 2210213058 |

**Study area:** Alanya district, Antalya, Türkiye (~1,500–1,800 km²)
**Live application:** https://alanya-arsa-degerleme.streamlit.app
**Zenodo DOI:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25136917.svg)](https://doi.org/10.5281/zenodo.25136917)

> Results are guidance only and are not an official appraisal by a licensed valuation expert.

![Sentinel-2 RGB, 2026-09-09](figures/02_sentinel2_rgb_alanya_2026-09-09.png)

## What it does
The system estimates land value (TL/m²) anywhere in Alanya and answers *"Is this listing's price fair?"*.
It combines **302 manually collected "Satılık Arsa" listings** (sahibinden.com and emlakjet.com, collected 8 Dec 2026)
with **8 remote-sensing features** (Google Earth Engine) and **10 accessibility features** (OpenStreetMap).

## Pipeline
A guided, executed walkthrough of all results is in [`notebooks/alanya_land_valuation_walkthrough.ipynb`](notebooks/alanya_land_valuation_walkthrough.ipynb).

| Step | Script | Output |
|---|---|---|
| Study area + Sentinel-2 RGB | `gee/01_alanya_sentinel2_rgb.js` | figure 02 |
| Listing extraction from manually saved pages | `src/01`–`04` | `data/raw/` (private) |
| OSM layers, coastline, neighbourhood coordinates | `src/05`, `src/06` | `data/layers/osm_layers.gpkg` |
| Satellite features | `gee/02_alanya_features.js` | `data/layers/alanya_features_30m.tif` |
| Regression dataset | `src/07_build_dataset.py` | `data/processed/regression_dataset.csv`, `value_points.*` |
| Moran's I + LISA | `src/08_spatial_autocorrelation.py` | `data/processed/morans_i.json`, figure 03 |
| Models, spatial CV, SHAP | `src/09_train_models.py` | `models/`, figures 04–05 |
| 30 m value map + price index | `src/10_value_map.py` | `data/processed/value_grid_30m.tif`, figures 06–07 |
| Web app assets | `src/11_prepare_app_data.py` | `app/assets/` |
| Grid features for re-mapping after retraining (90 m) | `src/12_prepare_grid_features.py` | `app/assets/grid_90m.npz` |

## Results
**Spatial autocorrelation:** Global Moran's I = **0.537** (p = 0.001, 999 permutations, k = 8) → strong clustering, hence spatial block cross-validation.

**Model comparison** (target = ln(TL/m²), 5-fold spatial block CV on 10 k-means blocks, hyperparameters tuned with RandomizedSearchCV inside the same CV):

| Model | R² (spatial CV) | R² (random CV) | RMSE (TL/m²) | MAE (TL/m²) |
|---|---|---|---|---|
| Ridge (taban) | 0.452 | 0.574 | 12,812 | 6,905 |
| Random Forest | 0.537 | 0.605 | 10,992 | 5,642 |
| XGBoost | 0.5 | 0.589 | 11,255 | 5,826 |
| LightGBM | 0.499 | 0.601 | 11,197 | 5,802 |

Best model: **Random Forest**. Most important features (SHAP): distance to park, distance to coast, parcel size, night lights.

| LISA clusters | Value map (TL/m²) | Price index (median = 100) |
|---|---|---|
| ![](figures/03_lisa_map.png) | ![](figures/06_value_map_tl_m2.png) | ![](figures/07_price_index_map.png) |

## Web application (decision support system)
`streamlit run app/app.py` — click-to-predict map, fair-price check (±15 %), search by budget/area/zoning,
filters, scenario analysis (zoning change, new park/bus stop/school/hospital/road), price-index map,
CSV/GeoJSON upload with templates and validation (A: new listings, optionally with ready feature columns; B: feature data – new facility layer such as parks, bus/metro stops, schools, hospitals, roads), model retraining with before/after accuracy and versioning, automatic re-generation of the value map and price index after every update (90 m grid, before/after change by neighbourhood), downloads.
**No external API is called at runtime**: all rasters and vectors are stored in `data/`, the Leaflet library is served
from `app/static/`, and the OpenStreetMap basemap is optional (toggle in the sidebar).

## Run locally
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Data sources
Listings: sahibinden.com, emlakjet.com (public pages saved manually, 8 Dec 2026) · Sentinel-2 L2A (ESA/Copernicus) ·
VIIRS DNB monthly (NOAA) · Copernicus DEM GLO-30 · ESA WorldCover v200 · GHSL GHS-BUILT-S P2023A (EC JRC) ·
OpenStreetMap contributors (ODbL) · geoBoundaries ADM2 · global-land-mask (GLOBE). See `docs/data_dictionary.md`.

## Data policy and limitations
* Raw listing data (URLs, listing numbers, saved pages) is **not** published; only model variables are. Each listing has an anonymous `row_id`; the `row_id → İlan No → URL` table is in the private report appendix.
* Locations are neighbourhood centroids (listing pages do not show parcel coordinates).
* Zoning is derived from listing titles; emsal/KAKS and gabari were not consistently available and are not used.
* 18 listings in Güzelbağ fell outside the satellite export and were excluded.
