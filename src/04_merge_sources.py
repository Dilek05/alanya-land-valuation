import re, sys
import pandas as pd
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
sys.path.insert(0, '')
s = pd.read_csv(str(ROOT / 'data/raw/listings_clean.csv'), dtype={'ilan_no': str})
e = pd.read_csv(str(ROOT / 'data/raw/emlakjet_raw.csv'), dtype=str)
num = lambda x: pd.to_numeric(x.str.replace('.', '', regex=False), errors='coerce')
e['area_m2'] = num(e.area_raw); e['fiyat'] = num(e.price_raw); e['para_birimi'] = 'TL'
e['ilan_tarihi'] = pd.to_datetime(e.date_raw, format='%d.%m.%Y').dt.strftime('%Y-%m-%d')
e['toplama_tarihi'] = '2026-12-08'; e['kaynak_site'] = 'emlakjet'; e['konum_hassasiyeti'] = 'mahalle'
e['mahalle'] = e.mahalle_raw.str.replace(r'\s*Mahallesi$', '', regex=True).str.strip()
e['bolge'] = None; e['kimden'] = 'Emlak ofisi'
t = e.title.str.lower()
def imar(x):
    if re.search(r'otel|turizm', x): return 'Turizm'
    if re.search(r'ticari', x): return 'Ticari'
    if re.search(r'villa', x): return 'Villa'
    if re.search(r'konut|imarl[ıi]|kat imar|apartman|daire', x): return 'Konut'
    if re.search(r'zeytin', x): return 'Zeytinlik'
    if re.search(r'tarla|bah[çc]e|narenciye|portakal|muz|sera|arazi', x): return 'Tarla/Bahce'
    return 'Belirtilmemis'
e['imar_durumu'] = t.map(imar); e['hisseli'] = t.str.contains('hisse')
e['unit_tl_m2'] = (e.fiyat / e.area_m2).round(0)
d = pd.concat([s, e[s.columns]], ignore_index=True)
key = d.mahalle.str.lower().str.strip() + '|' + d.area_m2.round(0).astype(str) + '|' + d.fiyat.astype(str)
dup = key.duplicated(keep='first')
print('emlakjet:', len(e), '| siteler arası tekrar:', dup.sum())
d = d[~dup]
d.to_csv(str(ROOT / 'data/raw/listings_all_with_urls.csv'), index=False)
print('TOPLAM:', len(d), '| mahalle:', d.mahalle.nunique()); print(d.kaynak_site.value_counts().to_string())
print(sorted(set(e.mahalle) - set(s.mahalle)))
