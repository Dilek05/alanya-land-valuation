"""Global Moran's I + LISA (log birim fiyat, 8 en yakın komşu)."""
import numpy as np, pandas as pd, geopandas as gpd, json, warnings
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from libpysal.weights import KNN
from esda.moran import Moran, Moran_Local
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
warnings.filterwarnings('ignore')
R = str(ROOT) + '/'
d = pd.read_csv(R + 'data/processed/regression_dataset.csv')
# Aynı mahalledeki ilanlar aynı noktada → komşuluk için 1 m'lik kararlı sapma (sadece ağırlık matrisi için)
rng = np.random.default_rng(42)
xy = np.c_[d.x + rng.normal(0, 1, len(d)), d.y + rng.normal(0, 1, len(d))]
w = KNN.from_array(xy, k=8); w.transform = 'r'
y = np.log(d.unit_tl_m2.values)
mi = Moran(y, w, permutations=999)
lisa = Moran_Local(y, w, permutations=999, seed=42)
sig = lisa.p_sim < 0.05
lab = np.array(['Anlamsız'] * len(d), dtype=object)
for q, name in {1: 'Yüksek-Yüksek', 2: 'Düşük-Yüksek', 3: 'Düşük-Düşük', 4: 'Yüksek-Düşük'}.items():
    lab[sig & (lisa.q == q)] = name
d['lisa'] = lab
res = {'morans_I': round(mi.I, 3), 'expected_I': round(mi.EI, 4), 'z': round(mi.z_sim, 2), 'p_value': mi.p_sim,
       'k_neighbors': 8, 'lisa_counts': pd.Series(lab).value_counts().to_dict()}
json.dump(res, open(R + 'data/processed/morans_i.json', 'w'), indent=1, ensure_ascii=False)
print(res)
col = {'Yüksek-Yüksek': '#d7191c', 'Düşük-Düşük': '#2c7bb6', 'Yüksek-Düşük': '#fdae61', 'Düşük-Yüksek': '#abd9e9', 'Anlamsız': '#d9d9d9'}
b = gpd.read_file(R + 'data/layers/osm_layers.gpkg', layer='boundary')
c = gpd.read_file(R + 'data/layers/osm_layers.gpkg', layer='coast')
f, ax = plt.subplots(figsize=(10, 7))
b.boundary.plot(ax=ax, color='k', lw=.6); c.plot(ax=ax, color='deepskyblue', lw=2)
for k, v in col.items():
    s = d[d.lisa == k]
    if len(s): ax.scatter(s.x, s.y, c=v, s=40, edgecolor='k', lw=.3, label=f'{k} ({len(s)})')
ax.legend(loc='upper right', title='LISA kümesi (p<0,05)')
ax.set_title(f"Alanya arsa birim fiyatı – LISA haritası\nGlobal Moran's I = {mi.I:.3f}, p = {mi.p_sim:.3f} (999 permütasyon, k=8)")
ax.set_axis_off(); plt.savefig(R + 'figures/03_lisa_map.png', dpi=130, bbox_inches='tight')
