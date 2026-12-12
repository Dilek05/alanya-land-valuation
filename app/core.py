"""Uygulamanın hesaplama çekirdeği. Hiçbir harici API kullanmaz: tüm katmanlar data/ ve app/assets/ klasöründen okunur."""
from __future__ import annotations
import json, io, datetime as dt
from zoneinfo import ZoneInfo


def now_tr():
    """Sunucu UTC çalışıyor; tarihleri Türkiye saatiyle gösteriyoruz."""
    return dt.datetime.now(ZoneInfo('Europe/Istanbul'))
from pathlib import Path
import numpy as np, pandas as pd, rasterio, joblib
from rasterio.windows import Window
from rasterio.transform import from_origin
from rasterio.warp import calculate_default_transform, reproject, Resampling
from pyproj import Transformer
from scipy.spatial import cKDTree
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, ASSETS = ROOT / 'data', ROOT / 'models', ROOT / 'app' / 'assets'
TO_UTM = Transformer.from_crs(4326, 32636, always_xy=True)
TO_WGS = Transformer.from_crs(32636, 4326, always_xy=True)

IMAR = ['Belirtilmemis', 'Konut', 'Tarla/Bahce', 'Ticari', 'Villa', 'Zeytinlik']
IMAR_TR = {'Belirtilmemis': 'Belirtilmemiş', 'Konut': 'Konut', 'Tarla/Bahce': 'Tarla / Bahçe', 'Ticari': 'Ticari',
           'Villa': 'Villa', 'Zeytinlik': 'Zeytinlik'}
RS_BANDS = ['ndvi', 'ndbi', 'mndwi', 'night_light', 'elevation', 'slope', 'built_share_500m', 'built_change_2015_2025']
DIST = ['dist_center', 'dist_main_road', 'dist_any_road', 'dist_transit', 'dist_school', 'dist_university',
        'dist_hospital', 'dist_park', 'dist_river', 'dist_coast']
FEATURE_COLS = RS_BANDS + DIST
POI_LAYERS = {'Park': 'dist_park', 'Otobüs durağı / metro / toplu taşıma': 'dist_transit', 'Okul': 'dist_school',
              'Hastane': 'dist_hospital', 'Ana yol': 'dist_main_road', 'Üniversite': 'dist_university'}
# Tesis katmanı yüklemede kullanılan kısa kodlar
FACILITY_TYPES = {'park': 'dist_park', 'durak': 'dist_transit', 'metro': 'dist_transit', 'okul': 'dist_school',
                  'hastane': 'dist_hospital', 'ana_yol': 'dist_main_road', 'universite': 'dist_university'}
FAIR_BAND = 0.15
TEMPLATE_COLS = ['latitude', 'longitude', 'area_m2', 'price_tl', 'imar_durumu', 'hisseli', 'emlak_ofisi', 'ilan_tarihi']
LAT_RANGE, LON_RANGE = (36.2, 36.9), (31.7, 32.7)


class Engine:
    def __init__(self, model_path: Path | None = None):
        self.feat_src = rasterio.open(DATA / 'layers' / 'alanya_features_30m.tif')
        self.dist_src = rasterio.open(DATA / 'layers' / 'osm_distances_30m.tif')
        self.data = pd.read_csv(DATA / 'processed' / 'regression_dataset.csv')
        mp = model_path or sorted(MODELS.glob('model_v*.joblib'))[0]
        self.load_model(joblib.load(mp))
        self.extra_pois: list[tuple[str, float, float]] = []   # (mesafe sütunu, x, y) – yüklenen tesisler
        self.map_state: dict | None = None                       # güncellenmiş harita (yoksa hazır PNG'ler kullanılır)
        self._grid = None; self._baseline = None
        self.history: list[dict] = [{'version': self.bundle['version'], 'trained': self.bundle['trained'],
                                     'n_train': len(self.data), 'note': 'İlk model'}]

    def load_model(self, bundle: dict):
        self.bundle = bundle; self.model = bundle['model']; self.features = bundle['features']

    # ------------------------------------------------------------------ özellikler
    def point_features(self, lat: float, lon: float, area_m2: float, imar: str, hisseli: int = 0,
                       emlak_ofisi: int = 1, new_pois: list[tuple[str, float, float]] | None = None) -> dict | None:
        x, y = TO_UTM.transform(lon, lat)
        r, c = self.feat_src.index(x, y)
        if not (3 <= r < self.feat_src.height - 3 and 3 <= c < self.feat_src.width - 3):
            return None
        win = self.feat_src.read(window=Window(c - 3, r - 3, 7, 7))
        if not np.isfinite(win).any(axis=(1, 2)).all():
            return None
        f = {b: float(np.nanmean(win[i])) for i, b in enumerate(RS_BANDS)}
        dv = self.dist_src.read(window=Window(c, r, 1, 1))[:, 0, 0].astype(float)
        f.update(dict(zip(DIST, dv)))
        for key, px, py in self.extra_pois:                                   # yüklenen tesis katmanı
            f[key] = min(f[key], float(np.hypot(px - x, py - y)))
        for kind, plat, plon in (new_pois or []):                             # senaryodaki tesis
            px, py = TO_UTM.transform(plon, plat)
            key = POI_LAYERS[kind]; f[key] = min(f[key], float(np.hypot(px - x, py - y)))
        f.update({'log_area': float(np.log(max(area_m2, 1))), 'hisseli': int(hisseli), 'emlak_ofisi': int(emlak_ofisi)})
        for k in IMAR:
            f[f'imar_{k}'] = int(imar == k)
        f['_x'], f['_y'] = x, y
        return f

    def predict_unit(self, feats: dict | pd.DataFrame) -> np.ndarray:
        X = pd.DataFrame([feats]) if isinstance(feats, dict) else feats
        return np.exp(self.model.predict(X[self.features]))

    def explain(self, feats: dict, top: int = 6) -> pd.DataFrame:
        """Tek tahmin için SHAP katkıları (log ölçekte → yüzde etki)."""
        import shap
        ex = shap.TreeExplainer(self.model)
        sv = ex.shap_values(pd.DataFrame([feats])[self.features])[0]
        s = pd.Series(sv, index=self.features)
        s = s.reindex(s.abs().sort_values(ascending=False).index)[:top]
        return pd.DataFrame({'özellik': s.index, 'etki_%': ((np.exp(s.values) - 1) * 100).round(1)})

    @staticmethod
    def fair_label(asking_unit: float, pred_unit: float) -> tuple[str, float]:
        ratio = asking_unit / pred_unit
        if ratio < 1 - FAIR_BAND: return 'Ucuz', ratio
        if ratio > 1 + FAIR_BAND: return 'Pahalı', ratio
        return 'Makul', ratio

    # ------------------------------------------------------------------ ilan katmanı
    def listings(self) -> pd.DataFrame:
        d = self.data.copy()
        cv = pd.read_csv(MODELS / 'cv_predictions.csv')
        if len(cv) == len(d) and self.bundle['version'] == 'v1':
            d['tahmin_tl_m2'] = cv['pred_tl_m2_cv'].values
        else:
            d['tahmin_tl_m2'] = self.predict_unit(d).round(0)
        d['oran'] = d.unit_tl_m2 / d.tahmin_tl_m2
        d['deger_sinifi'] = np.select([d.oran < 1 - FAIR_BAND, d.oran > 1 + FAIR_BAND], ['Ucuz', 'Pahalı'], 'Makul')
        d['mahalle'] = d['mahalle'].fillna('(yüklenen ilan)') if 'mahalle' in d else '(yüklenen ilan)'
        return d

    # ------------------------------------------------------------------ yükleme + doğrulama
    @staticmethod
    def read_upload(name: str, raw: bytes) -> pd.DataFrame:
        if name.lower().endswith(('.geojson', '.json')):
            import geopandas as gpd
            g = gpd.read_file(io.BytesIO(raw))
            g = g.set_crs(4326) if g.crs is None else g.to_crs(4326)
            if not (g.geom_type == 'Point').all():
                raise ValueError('GeoJSON yalnızca nokta (Point) geometrisi içermeli.')
            df = pd.DataFrame(g.drop(columns='geometry')); df['latitude'] = g.geometry.y; df['longitude'] = g.geometry.x
            return df
        return pd.read_csv(io.BytesIO(raw))

    @staticmethod
    def _coord_check(df: pd.DataFrame):
        return (~df.latitude.between(*LAT_RANGE) | ~df.longitude.between(*LON_RANGE),
                'koordinat Alanya dışında (enlem/boylam yer değiştirmiş olabilir)')

    def validate(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
        """İlan dosyası: zorunlu sütunlar + isteğe bağlı hazır özellik sütunları. (geçerli satırlar, hatalar, kullanılan özellik sütunları)"""
        errs = []
        miss = [c for c in ['latitude', 'longitude', 'area_m2', 'price_tl', 'imar_durumu'] if c not in df.columns]
        if miss:
            return df.iloc[0:0], [f'Eksik zorunlu sütun(lar): {", ".join(miss)}. Şablonu indirip kullanın.'], []
        df = df.copy()
        for c in ['latitude', 'longitude', 'area_m2', 'price_tl']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        for c, dflt in (('hisseli', 0), ('emlak_ofisi', 1)):
            col = df[c] if c in df.columns else pd.Series(dflt, index=df.index)
            df[c] = pd.to_numeric(col, errors='coerce').fillna(dflt).clip(0, 1).astype(int)
        feat_cols = [c for c in FEATURE_COLS if c in df.columns]
        ok = pd.Series(True, index=df.index)
        checks = [
            (df[['latitude', 'longitude', 'area_m2', 'price_tl']].isna().any(axis=1), 'sayısal olmayan veya boş değer'),
            self._coord_check(df),
            (df.area_m2 <= 0, 'alan 0 veya negatif'),
            (df.price_tl <= 0, 'fiyat 0 veya negatif'),
            (~df.imar_durumu.isin(IMAR), f'imar_durumu şunlardan biri olmalı: {", ".join(IMAR)}'),
        ]
        for c in feat_cols:
            raw = df[c]; num = pd.to_numeric(raw, errors='coerce')
            checks.append((raw.notna() & num.isna(), f'"{c}" sütununda sayı olmayan değer'))
            if c.startswith('dist_'):
                checks.append((num < 0, f'"{c}" negatif olamaz (metre)'))
            df[c] = num
        for mask, msg in checks:
            mask = mask.fillna(True)
            if mask.any():
                errs.append(f'{int(mask.sum())} satır: {msg} (satırlar: {", ".join(map(str, (df.index[mask] + 2)[:10]))})')
            ok &= ~mask
        return df[ok], errs, feat_cols

    def featurize(self, df: pd.DataFrame, feat_cols: list[str] | None = None) -> tuple[pd.DataFrame, int]:
        """Özellikleri yerel katmanlardan hesaplar; dosyada hazır özellik sütunu varsa o değeri kullanır."""
        rows, dropped = [], 0
        for _, r in df.iterrows():
            f = self.point_features(r.latitude, r.longitude, r.area_m2, r.imar_durumu, r.hisseli, r.emlak_ofisi)
            if f is None:
                dropped += 1; continue
            for c in (feat_cols or []):
                if pd.notna(r[c]): f[c] = float(r[c])
            f.update({'latitude': r.latitude, 'longitude': r.longitude, 'area_m2': r.area_m2, 'price_tl': r.price_tl,
                      'imar_durumu': r.imar_durumu, 'unit_tl_m2': r.price_tl / r.area_m2, 'x': f.pop('_x'), 'y': f.pop('_y')})
            rows.append(f)
        return pd.DataFrame(rows), dropped

    # ------------------------------------------------------------------ tesis (özellik) katmanı yükleme
    def validate_facilities(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        miss = [c for c in ['latitude', 'longitude', 'tesis_turu'] if c not in df.columns]
        if miss:
            return df.iloc[0:0], [f'Eksik zorunlu sütun(lar): {", ".join(miss)}. Tesis şablonunu kullanın.']
        df = df.copy(); errs = []
        df['latitude'] = pd.to_numeric(df.latitude, errors='coerce'); df['longitude'] = pd.to_numeric(df.longitude, errors='coerce')
        df['tesis_turu'] = df.tesis_turu.astype(str).str.strip().str.lower()
        ok = pd.Series(True, index=df.index)
        for mask, msg in [(df[['latitude', 'longitude']].isna().any(axis=1), 'sayısal olmayan veya boş koordinat'),
                          self._coord_check(df),
                          (~df.tesis_turu.isin(FACILITY_TYPES), f'tesis_turu şunlardan biri olmalı: {", ".join(FACILITY_TYPES)}')]:
            mask = mask.fillna(True)
            if mask.any():
                errs.append(f'{int(mask.sum())} satır: {msg} (satırlar: {", ".join(map(str, (df.index[mask] + 2)[:10]))})')
            ok &= ~mask
        return df[ok], errs

    def add_facilities(self, df: pd.DataFrame) -> int:
        """Yeni tesisleri ekler; aynı türde 1 m içinde zaten olan tesis tekrar eklenmez. Eklenen sayıyı döndürür."""
        x, y = TO_UTM.transform(df.longitude.values, df.latitude.values)
        n = 0
        for t, xi, yi in zip(df.tesis_turu, x, y):
            key = FACILITY_TYPES[t]
            if any(k == key and abs(px - xi) < 1 and abs(py - yi) < 1 for k, px, py in self.extra_pois):
                continue
            self.extra_pois.append((key, float(xi), float(yi)))
            n += 1
        return n

    def _apply_pois(self, d: pd.DataFrame) -> pd.DataFrame:
        """Yüklenen tesisleri bir tablonun (eğitim verisi) mesafe sütunlarına uygular."""
        if not self.extra_pois: return d
        d = d.copy(); xy = d[['x', 'y']].values
        for key in {k for k, _, _ in self.extra_pois}:
            pts = np.array([(px, py) for k, px, py in self.extra_pois if k == key])
            dist, _ = cKDTree(pts).query(xy)
            d[key] = np.minimum(d[key].values, dist)
        return d

    # ------------------------------------------------------------------ grid tahmini ve harita
    def _load_grid(self):
        if self._grid is None:
            z = np.load(ASSETS / 'grid_90m.npz')
            g = {k: z[k] for k in z.files}
            meta = json.load(open(DATA / 'processed' / 'value_grid_meta.json'))
            g['default'] = meta['default_scenario']
            g['places'] = json.load(open(ASSETS / 'grid_places.json'))
            self._grid = g
        return self._grid

    def predict_grid(self, use_pois: bool = True) -> np.ndarray:
        g = self._load_grid(); n = len(g['x'])
        X = pd.DataFrame({f: np.full(n, g['default'].get(f, 0.0), 'float32') for f in self.features})
        for i, b in enumerate(g['rs_names']): X[str(b)] = g['rs'][:, i]
        for i, b in enumerate(g['dist_names']): X[str(b)] = g['dist'][:, i]
        if use_pois and self.extra_pois:
            xy = np.c_[g['x'], g['y']]
            for key in {k for k, _, _ in self.extra_pois}:
                pts = np.array([(px, py) for k, px, py in self.extra_pois if k == key])
                dist, _ = cKDTree(pts).query(xy)
                X[key] = np.minimum(X[key].values, dist)
        out = np.empty(n, 'float32')
        for s in range(0, n, 60_000):
            out[s:s + 60_000] = np.exp(self.model.predict(X.iloc[s:s + 60_000][self.features]))
        return out

    def _to_raster(self, vals: np.ndarray) -> np.ndarray:
        g = self._load_grid(); h, w = map(int, g['shape'])
        a = np.full((h, w), np.nan, 'float32'); a[g['r'], g['c']] = vals
        return a

    def _overlay(self, a: np.ndarray, cmap: str, norm) -> tuple[np.ndarray, list]:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        g = self._load_grid(); x0, y0, res = g['transform']; h, w = a.shape
        src_t = from_origin(x0, y0, res, res)
        left, top = x0, y0; right, bottom = x0 + w * res, y0 - h * res
        dt_, dw, dh = calculate_default_transform('EPSG:32636', 'EPSG:4326', w, h, left, bottom, right, top, resolution=0.0009)
        out = np.full((dh, dw), np.nan, 'float32')
        reproject(a, out, src_transform=src_t, src_crs='EPSG:32636', dst_transform=dt_, dst_crs='EPSG:4326',
                  resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
        rgba = (plt.get_cmap(cmap)(norm(out)) * 255).astype('uint8'); rgba[..., 3] = np.where(np.isfinite(out), 190, 0)
        west, north = dt_.c, dt_.f
        return rgba, [[north + dh * dt_.e, west], [north, west + dw * dt_.a]]

    def refresh_map(self, reason: str) -> dict:
        """Aktif model ve yüklenen tesislerle haritayı ve fiyat endeksini yeniden hesaplar."""
        import matplotlib.colors as mc
        if self._baseline is None:
            first = joblib.load(sorted(MODELS.glob('model_v*.joblib'))[0])
            cur, self.model = self.model, first['model']
            self._baseline = self.predict_grid(use_pois=False); self.model = cur
        v = self.predict_grid(); med = float(np.median(v)); idx = v / med * 100
        V, I = self._to_raster(v), self._to_raster(idx)
        vr = [float(np.percentile(v, 2)), float(np.percentile(v, 99))]
        ir = [float(np.percentile(idx, 2)), float(np.percentile(idx, 99))]
        v_rgba, bounds = self._overlay(V, 'RdYlGn_r', mc.LogNorm(*vr))
        i_rgba, _ = self._overlay(I, 'RdYlBu_r', mc.TwoSlopeNorm(vmin=min(ir[0], 99), vcenter=100, vmax=max(ir[1], 101)))
        g = self._load_grid(); pl = g['places']; cell = np.array(pl['cell'])
        mah = pd.DataFrame({'name': pl['name'], 'tahmin_tl_m2': v[cell].round(0), 'endeks': idx[cell].round(0),
                            'onceki_tl_m2': self._baseline[cell].round(0), 'lat': pl['lat'], 'lon': pl['lon']})
        mah['degisim_%'] = ((mah.tahmin_tl_m2 / mah.onceki_tl_m2 - 1) * 100).round(1)
        change = (v / self._baseline - 1) * 100
        self.map_state = {'value_rgba': v_rgba, 'index_rgba': i_rgba, 'bounds': bounds, 'value_range': vr, 'index_range': ir,
                          'median': med, 'median_before': float(np.median(self._baseline)),
                          'mean_abs_change_%': float(np.mean(np.abs(change))), 'max_change_%': float(np.max(np.abs(change))),
                          'mahalle': mah.sort_values('endeks', ascending=False), 'values': v, 'reason': reason,
                          'version': self.bundle['version'], 'time': now_tr().strftime('%d.%m.%Y %H:%M')}
        return self.map_state

    def value_grid_geotiff(self) -> bytes:
        """Güncel haritayı (TL/m² + endeks, 90 m) GeoTIFF olarak döndürür."""
        g = self._load_grid(); v = self.map_state['values']; x0, y0, res = g['transform']
        V, I = self._to_raster(v), self._to_raster(v / np.median(v) * 100); h, w = V.shape
        buf = io.BytesIO()
        with rasterio.MemoryFile() as mem:
            with mem.open(driver='GTiff', width=w, height=h, count=2, dtype='float32', crs='EPSG:32636',
                          transform=from_origin(x0, y0, res, res), nodata=np.nan, compress='deflate') as o:
                o.write(np.stack([V, I])); o.set_band_description(1, 'pred_tl_m2'); o.set_band_description(2, 'price_index_median100')
            buf.write(mem.read())
        return buf.getvalue()

    # ------------------------------------------------------------------ yeniden eğitim
    @staticmethod
    def spatial_cv(model, d: pd.DataFrame, features: list[str]) -> dict:
        y = np.log(d.unit_tl_m2.values)
        groups = KMeans(10, random_state=42, n_init=10).fit_predict(d[['x', 'y']])
        p = cross_val_predict(clone(model), d[features], y, cv=GroupKFold(5), groups=groups)
        t, pe = np.exp(y), np.exp(p)
        return {'n': len(d), 'R2_log': round(r2_score(y, p), 3), 'RMSE_TL': round(float(np.sqrt(mean_squared_error(t, pe)))),
                'MAE_TL': round(float(mean_absolute_error(t, pe)))}

    def retrain(self, new_rows: pd.DataFrame | None = None, note: str = '') -> dict:
        new_rows = new_rows if new_rows is not None else pd.DataFrame()
        base = self.data
        before = self.spatial_cv(self.model, base, self.features)
        old_on_new = None
        if len(new_rows):
            p = self.predict_unit(new_rows); t = new_rows.unit_tl_m2.values
            old_on_new = {'n': len(new_rows), 'MAE_TL': round(float(mean_absolute_error(t, p))),
                          'R2_log': round(r2_score(np.log(t), np.log(p)), 3) if len(new_rows) > 2 else None}
            base = pd.concat([base, new_rows[[c for c in base.columns if c in new_rows.columns]]], ignore_index=True)
        comb = self._apply_pois(base)                       # yüklenen tesisler eğitim verisine de yansır
        after = self.spatial_cv(self.model, comb, self.features)
        newm = clone(self.model).fit(comb[self.features], np.log(comb.unit_tl_m2.values))
        ver = len(self.history) + 1
        t_now = now_tr()
        stamp = t_now.strftime('%Y%m%d_%H%M')          # dosya adı için
        shown = t_now.strftime('%Y-%m-%d %H:%M')        # ekranda gösterilen
        bundle = {'model': newm, 'features': self.features, 'name': self.bundle['name'], 'version': f'v{ver}',
                  'trained': shown, 'metrics': after, 'n_train': len(comb)}
        path = MODELS / f'model_v{ver}_{stamp}.joblib'
        joblib.dump(bundle, path)
        self.load_model(bundle); self.data = comb
        self.history.append({'version': f'v{ver}', 'trained': shown, 'n_train': len(comb), 'note': note})
        ms = self.refresh_map(f'Model {bundle["version"]} ile yeniden hesaplandı')
        return {'before': before, 'after': after, 'old_model_on_new_data': old_on_new, 'path': path.name,
                'version': f'v{ver}', 'bundle': bundle,
                'map': {'median_before': round(ms['median_before']), 'median_after': round(ms['median']),
                        'mean_abs_change_%': round(ms['mean_abs_change_%'], 1)}}


def template_csv() -> bytes:
    ex = pd.DataFrame([{'latitude': 36.5446, 'longitude': 32.0122, 'area_m2': 600, 'price_tl': 9_000_000,
                        'imar_durumu': 'Konut', 'hisseli': 0, 'emlak_ofisi': 1, 'ilan_tarihi': '2026-12-08'}])
    return ex[TEMPLATE_COLS].to_csv(index=False).encode('utf-8')


def template_geojson() -> bytes:
    return json.dumps({'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'geometry': {
        'type': 'Point', 'coordinates': [32.0122, 36.5446]}, 'properties': {
        'area_m2': 600, 'price_tl': 9000000, 'imar_durumu': 'Konut', 'hisseli': 0, 'emlak_ofisi': 1,
        'ilan_tarihi': '2026-12-08'}}]}, ensure_ascii=False, indent=1).encode('utf-8')


def template_features_csv() -> bytes:
    """Hazır özellik değerleriyle ilan şablonu (boş bırakılan özellik yerel katmanlardan hesaplanır)."""
    row = {'latitude': 36.5446, 'longitude': 32.0122, 'area_m2': 600, 'price_tl': 9_000_000, 'imar_durumu': 'Konut',
           'hisseli': 0, 'emlak_ofisi': 1, 'ilan_tarihi': '2026-12-08'}
    row.update({c: '' for c in FEATURE_COLS}); row['dist_park'] = 250; row['ndvi'] = 0.31
    return pd.DataFrame([row]).to_csv(index=False).encode('utf-8')


def template_facilities_csv() -> bytes:
    return pd.DataFrame([{'latitude': 36.5600, 'longitude': 32.0500, 'tesis_turu': 'park', 'ad': 'Yeni mahalle parkı'},
                         {'latitude': 36.5300, 'longitude': 32.0900, 'tesis_turu': 'metro', 'ad': 'Planlanan istasyon'}]
                        ).to_csv(index=False).encode('utf-8')


def template_facilities_geojson() -> bytes:
    return json.dumps({'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'geometry': {
        'type': 'Point', 'coordinates': [32.05, 36.56]}, 'properties': {'tesis_turu': 'park', 'ad': 'Yeni mahalle parkı'}}]},
        ensure_ascii=False, indent=1).encode('utf-8')
