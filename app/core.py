"""Uygulamanın hesaplama çekirdeği. Hiçbir harici API kullanmaz: tüm katmanlar data/ klasöründen okunur."""
from __future__ import annotations
import json, io, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, rasterio, joblib
from rasterio.windows import Window
from pyproj import Transformer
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
POI_LAYERS = {'Park': 'dist_park', 'Otobüs durağı / toplu taşıma': 'dist_transit', 'Okul': 'dist_school',
              'Hastane': 'dist_hospital', 'Ana yol': 'dist_main_road'}
FAIR_BAND = 0.15
TEMPLATE_COLS = ['latitude', 'longitude', 'area_m2', 'price_tl', 'imar_durumu', 'hisseli', 'emlak_ofisi', 'ilan_tarihi']


class Engine:
    def __init__(self, model_path: Path | None = None):
        self.feat_src = rasterio.open(DATA / 'layers' / 'alanya_features_30m.tif')
        self.dist_src = rasterio.open(DATA / 'layers' / 'osm_distances_30m.tif')
        self.data = pd.read_csv(DATA / 'processed' / 'regression_dataset.csv')
        mp = model_path or sorted(MODELS.glob('model_v*.joblib'))[-1]
        self.load_model(joblib.load(mp))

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
        for kind, plat, plon in (new_pois or []):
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
        """Tek tahmin için SHAP katkıları (TL/m² değil, log ölçekte → yüzde etki)."""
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
        d['tahmin_tl_m2'] = cv['pred_tl_m2_cv'].values if len(cv) == len(d) else self.predict_unit(d)
        d['oran'] = d.unit_tl_m2 / d.tahmin_tl_m2
        d['deger_sinifi'] = np.select([d.oran < 1 - FAIR_BAND, d.oran > 1 + FAIR_BAND], ['Ucuz', 'Pahalı'], 'Makul')
        return d

    # ------------------------------------------------------------------ yükleme + doğrulama
    def read_upload(self, name: str, raw: bytes) -> pd.DataFrame:
        if name.lower().endswith(('.geojson', '.json')):
            import geopandas as gpd
            g = gpd.read_file(io.BytesIO(raw)).to_crs(4326)
            df = pd.DataFrame(g.drop(columns='geometry')); df['latitude'] = g.geometry.y; df['longitude'] = g.geometry.x
            return df
        return pd.read_csv(io.BytesIO(raw))

    def validate(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        errs = []
        miss = [c for c in ['latitude', 'longitude', 'area_m2', 'price_tl', 'imar_durumu'] if c not in df.columns]
        if miss:
            return df.iloc[0:0], [f'Eksik zorunlu sütun(lar): {", ".join(miss)}. Şablonu indirip kullanın.']
        df = df.copy()
        for c in ['latitude', 'longitude', 'area_m2', 'price_tl']:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        for c, dflt in (('hisseli', 0), ('emlak_ofisi', 1)):
            col = df[c] if c in df.columns else pd.Series(dflt, index=df.index)
            df[c] = pd.to_numeric(col, errors='coerce').fillna(dflt).clip(0, 1).astype(int)
        ok = pd.Series(True, index=df.index)
        checks = [
            (df[['latitude', 'longitude', 'area_m2', 'price_tl']].isna().any(axis=1), 'sayısal olmayan veya boş değer'),
            (~df.latitude.between(36.2, 36.9) | ~df.longitude.between(31.7, 32.7), 'koordinat Alanya dışında (enlem/boylam yer değiştirmiş olabilir)'),
            (df.area_m2 <= 0, 'alan 0 veya negatif'),
            (df.price_tl <= 0, 'fiyat 0 veya negatif'),
            (~df.imar_durumu.isin(IMAR), f'imar_durumu şunlardan biri olmalı: {", ".join(IMAR)}'),
        ]
        for mask, msg in checks:
            mask = mask.fillna(True)
            if mask.any():
                errs.append(f'{int(mask.sum())} satır: {msg} (satırlar: {", ".join(map(str, (df.index[mask] + 2)[:10]))})')
            ok &= ~mask
        return df[ok], errs

    def featurize(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        rows, dropped = [], 0
        for _, r in df.iterrows():
            f = self.point_features(r.latitude, r.longitude, r.area_m2, r.imar_durumu, r.hisseli, r.emlak_ofisi)
            if f is None:
                dropped += 1; continue
            f.update({'latitude': r.latitude, 'longitude': r.longitude, 'area_m2': r.area_m2, 'price_tl': r.price_tl,
                      'imar_durumu': r.imar_durumu, 'unit_tl_m2': r.price_tl / r.area_m2, 'x': f.pop('_x'), 'y': f.pop('_y')})
            rows.append(f)
        return pd.DataFrame(rows), dropped

    # ------------------------------------------------------------------ yeniden eğitim
    @staticmethod
    def spatial_cv(model, d: pd.DataFrame, features: list[str]) -> dict:
        y = np.log(d.unit_tl_m2.values)
        groups = KMeans(10, random_state=42, n_init=10).fit_predict(d[['x', 'y']])
        p = cross_val_predict(clone(model), d[features], y, cv=GroupKFold(5), groups=groups)
        t, pe = np.exp(y), np.exp(p)
        return {'n': len(d), 'R2_log': round(r2_score(y, p), 3), 'RMSE_TL': round(float(np.sqrt(mean_squared_error(t, pe)))),
                'MAE_TL': round(float(mean_absolute_error(t, pe)))}

    def retrain(self, new_rows: pd.DataFrame) -> dict:
        base = self.data
        before = self.spatial_cv(self.model, base, self.features)
        old_on_new = None
        if len(new_rows):
            p = self.predict_unit(new_rows); t = new_rows.unit_tl_m2.values
            old_on_new = {'n': len(new_rows), 'MAE_TL': round(float(mean_absolute_error(t, p))),
                          'R2_log': round(r2_score(np.log(t), np.log(p)), 3) if len(new_rows) > 2 else None}
        comb = pd.concat([base, new_rows[[c for c in base.columns if c in new_rows.columns]]], ignore_index=True)
        after = self.spatial_cv(self.model, comb, self.features)
        newm = clone(self.model).fit(comb[self.features], np.log(comb.unit_tl_m2.values))
        ver = len(sorted(MODELS.glob('model_v*.joblib'))) + 1
        stamp = dt.datetime.now().strftime('%Y%m%d_%H%M')
        bundle = {'model': newm, 'features': self.features, 'name': self.bundle['name'], 'version': f'v{ver}',
                  'trained': stamp, 'metrics': after, 'n_train': len(comb)}
        path = MODELS / f'model_v{ver}_{stamp}.joblib'
        joblib.dump(bundle, path)
        self.load_model(bundle); self.data = comb
        return {'before': before, 'after': after, 'old_model_on_new_data': old_on_new, 'path': path.name, 'version': f'v{ver}'}


def template_csv() -> bytes:
    ex = pd.DataFrame([{'latitude': 36.5446, 'longitude': 32.0122, 'area_m2': 600, 'price_tl': 9_000_000,
                        'imar_durumu': 'Konut', 'hisseli': 0, 'emlak_ofisi': 1, 'ilan_tarihi': '2026-12-08'}])
    return ex[TEMPLATE_COLS].to_csv(index=False).encode('utf-8')


def template_geojson() -> bytes:
    return json.dumps({'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'geometry': {
        'type': 'Point', 'coordinates': [32.0122, 36.5446]}, 'properties': {
        'area_m2': 600, 'price_tl': 9000000, 'imar_durumu': 'Konut', 'hisseli': 0, 'emlak_ofisi': 1,
        'ilan_tarihi': '2026-12-08'}}]}, ensure_ascii=False, indent=1).encode('utf-8')
