import sys, re
import pandas as pd
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
d = pd.read_csv(sys.argv[1], dtype=str).drop_duplicates('ilan_no')
num = lambda s: pd.to_numeric(s.str.replace(r'[^\d,]', '', regex=True).str.replace(',', '.'), errors='coerce')
d['area_m2'] = num(d.area_raw)
d['para_birimi'] = d.price_raw.str.extract(r'(TL|USD|EUR|GBP|\$|€|£)')[0].replace({'$': 'USD', '€': 'EUR', '£': 'GBP'})
d['fiyat'] = num(d.price_raw.str.replace(r'\s*(TL|USD|EUR|GBP|\$|€|£)\s*', '', regex=True))
ay = {'Ocak':1,'Şubat':2,'Mart':3,'Nisan':4,'Mayıs':5,'Haziran':6,'Temmuz':7,'Ağustos':8,'Eylül':9,'Ekim':10,'Kasım':11,'Aralık':12}
def dt(s):
    p = s.split(); return f"{int(p[2])}-{ay[p[1]]:02d}-{int(p[0]):02d}"
d['ilan_tarihi'] = d.date_raw.map(dt)
d['toplama_tarihi'] = '2026-12-08'
loc = d.loc_raw.str.split('|')
d['bolge'] = loc.str[0]
d['mahalle'] = loc.str[1].str.replace(r'\s*(Mh\.|Mah\.)$', '', regex=True).str.strip()
d['kimden'] = d.store.notna().map({True: 'Emlak ofisi', False: 'Sahibinden/diger'})
t = d.title.str.lower()
def imar(x):
    if re.search(r'otel|turizm', x): return 'Turizm'
    if re.search(r'ticari', x): return 'Ticari'
    if re.search(r'villa', x): return 'Villa'
    if re.search(r'konut|imarl[ıi]|kat imar|apartman|daire', x): return 'Konut'
    if re.search(r'zeytin', x): return 'Zeytinlik'
    if re.search(r'tarla|bah[çc]e|narenciye|portakal|muz|sera|arazi', x): return 'Tarla/Bahce'
    return 'Belirtilmemis'
d['imar_durumu'] = t.map(imar)
d['hisseli'] = t.str.contains('hisse')
d['kaynak_site'] = 'sahibinden'
d['konum_hassasiyeti'] = 'mahalle'
d['unit_tl_m2'] = (d.fiyat / d.area_m2).round(0)
cols = ['ilan_no','ilan_tarihi','toplama_tarihi','kaynak_site','url','title','bolge','mahalle','konum_hassasiyeti',
        'imar_durumu','hisseli','area_m2','fiyat','para_birimi','unit_tl_m2','kimden']
d[cols].to_csv(sys.argv[2], index=False)
print(d.para_birimi.value_counts(dropna=False)); print(d.imar_durumu.value_counts()); print('hisseli', d.hisseli.sum())
print(d[['area_m2','fiyat','unit_tl_m2']].describe().round(0).to_string())
print(d[d.para_birimi.ne('TL')][['price_raw','title']].to_string())
