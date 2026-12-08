import sys, os, re, glob
from bs4 import BeautifulSoup
import pandas as pd
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.html'))):
    soup = BeautifulSoup(open(f, encoding='utf-8', errors='ignore').read(), 'html.parser')
    for card in soup.select('article.listing-row-card'):
        a = card.find('a', href=re.compile(r'/ilan/.*-\d+$'))
        if not a: continue
        iid = re.search(r'-(\d+)$', a['href']).group(1)
        txt = card.get_text(' | ', strip=True)
        loc = re.search(r'([^|]+?),\s*([^|]+?Mahallesi)', txt)
        area = re.search(r'([\d.]+)\s*m²\s*\|', txt)
        price = re.search(r'([\d.]+)\s*₺', txt)
        date = re.search(r'(\d{2}\.\d{2}\.\d{4})', txt)
        title = re.search(r'Hemen Ara\s*\|\s*([^|]+)\|', txt)
        rows.append(dict(ilan_no=iid, url=a['href'], title=title.group(1).strip() if title else None,
                         ilce=loc.group(1).strip() if loc else None, mahalle_raw=loc.group(2).strip() if loc else None,
                         area_raw=area.group(1) if area else None, price_raw=price.group(1) if price else None,
                         date_raw=date.group(1) if date else None))
d = pd.DataFrame(rows).drop_duplicates('ilan_no')
d.to_csv(sys.argv[2], index=False)
print(len(d)); print(d.isna().sum().to_string()); print(d.ilce.value_counts().to_string()); print(d.head(2).T.to_string())
