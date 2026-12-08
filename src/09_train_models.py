"""Faz 4: Ridge (taban) + RF + XGBoost + LightGBM, mekânsal blok CV, hiperparametre ayarı, SHAP."""
import numpy as np, pandas as pd, json, joblib, time, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import shap
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
R = str(ROOT) + '/'
d = pd.read_csv(R + 'data/processed/regression_dataset.csv')
FEAT = json.load(open(R + 'data/processed/meta.json'))['features']
X, y = d[FEAT], np.log(d.unit_tl_m2.values)
# Mekânsal bloklar: koordinatlara göre 10 küme → 5 katlı GroupKFold
d['block'] = KMeans(10, random_state=42, n_init=10).fit_predict(d[['x', 'y']])
groups = d.block.values; scv = GroupKFold(5); rcv = KFold(5, shuffle=True, random_state=42)
models = {
    'Ridge (taban)': (make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))), None),
    'Random Forest': (RandomForestRegressor(random_state=42, n_jobs=-1),
                      {'n_estimators': [200, 400, 600], 'max_depth': [None, 6, 10, 16], 'min_samples_leaf': [1, 2, 4, 8],
                       'max_features': ['sqrt', 0.5, 0.8]}),
    'XGBoost': (XGBRegressor(random_state=42, n_jobs=4, verbosity=0),
                {'n_estimators': [200, 400, 800], 'max_depth': [2, 3, 4, 6], 'learning_rate': [0.02, 0.05, 0.1],
                 'subsample': [0.7, 0.9, 1.0], 'colsample_bytree': [0.5, 0.7, 1.0], 'min_child_weight': [1, 3, 5]}),
    'LightGBM': (LGBMRegressor(random_state=42, verbose=-1),
                 {'n_estimators': [200, 400, 800], 'num_leaves': [7, 15, 31], 'learning_rate': [0.02, 0.05, 0.1],
                  'min_child_samples': [5, 10, 20], 'subsample': [0.7, 0.9, 1.0], 'subsample_freq': [1],
                  'colsample_bytree': [0.5, 0.7, 1.0]}),
}
def metrics(pred_log):
    p, t = np.exp(pred_log), np.exp(y)
    return {'R2_log': round(r2_score(y, pred_log), 3), 'R2_TL': round(r2_score(t, p), 3),
            'RMSE_TL': round(float(np.sqrt(mean_squared_error(t, p)))), 'MAE_TL': round(float(mean_absolute_error(t, p)))}
rows, best = [], {}
for name, (est, grid) in models.items():
    t0 = time.time()
    default_pred = cross_val_predict(est, X, y, cv=scv, groups=groups)
    if grid:
        rs = RandomizedSearchCV(est, grid, n_iter=25, cv=scv, scoring='neg_root_mean_squared_error', random_state=42, n_jobs=1)
        rs.fit(X, y, groups=groups); tuned = rs.best_estimator_; params = rs.best_params_
    else:
        tuned, params = est, {}
    sp = cross_val_predict(tuned, X, y, cv=scv, groups=groups)
    rp = cross_val_predict(tuned, X, y, cv=rcv)
    m = metrics(sp); md = metrics(default_pred); mr = metrics(rp)
    rows.append({'Model': name, 'R²(log) mekânsal CV': m['R2_log'], 'R² (TL/m²)': m['R2_TL'], 'RMSE (TL/m²)': m['RMSE_TL'],
                 'MAE (TL/m²)': m['MAE_TL'], 'R²(log) varsayılan ayar': md['R2_log'], 'R²(log) rastgele CV': mr['R2_log'],
                 'Süre (sn)': round(time.time() - t0, 1), 'En iyi parametreler': json.dumps(params)})
    best[name] = (tuned, m['R2_log'], sp)
    print(rows[-1])
tab = pd.DataFrame(rows); tab.to_csv(R + 'models/model_comparison.csv', index=False)
win = max([k for k in best if k != 'Ridge (taban)'], key=lambda k: best[k][1])
final = best[win][0].fit(X, y)
joblib.dump({'model': final, 'features': FEAT, 'name': win, 'version': 'v1', 'trained': '2026-12-08',
             'metrics': tab[tab.Model == win].iloc[0].to_dict()}, R + 'models/model_v1_20261208.joblib')
d['pred_tl_m2_cv'] = np.exp(best[win][2]).round(0); d[['x', 'y', 'unit_tl_m2', 'pred_tl_m2_cv', 'block']].to_csv(R + 'models/cv_predictions.csv', index=False)
print('EN İYİ:', win)
# --- SHAP ---
ex = shap.TreeExplainer(final); sv = ex.shap_values(X)
plt.figure(); shap.summary_plot(sv, X, show=False, max_display=15); plt.title(f'SHAP özeti – {win}')
plt.savefig(R + 'figures/05_shap_summary.png', dpi=130, bbox_inches='tight'); plt.close()
imp = pd.Series(np.abs(sv).mean(0), index=FEAT).sort_values(ascending=False)
imp.round(4).to_csv(R + 'models/shap_importance.csv', header=['mean_abs_shap'])
print(imp.head(10).round(3).to_string())
# Gerçek vs tahmin
f, ax = plt.subplots(figsize=(5.5, 5)); t = np.exp(y); p = np.exp(best[win][2])
ax.scatter(t, p, s=14, alpha=.6); lim = [80, 1.2e5]; ax.plot(lim, lim, 'k--', lw=1)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Gerçek (TL/m²)'); ax.set_ylabel('Tahmin – mekânsal CV (TL/m²)'); ax.set_title(f'{win}: gerçek vs tahmin')
plt.savefig(R + 'figures/04_observed_vs_predicted.png', dpi=130, bbox_inches='tight')
