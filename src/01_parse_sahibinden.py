import sys, os, re, glob, json
from bs4 import BeautifulSoup
import pandas as pd
ROOT = __import__('pathlib').Path(__file__).resolve().parents[1]
src = sys.argv[1]; out = sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(src, '*.html'))):
    soup = BeautifulSoup(open(f, encoding='utf-8', errors='ignore').read(), 'html.parser')
    for tr in soup.select('tr.searchResultsItem[data-id]'):
        a = tr.select_one('a.classifiedTitle')
        if not a: continue
        attrs = [td.get_text(' ', strip=True) for td in tr.select('td.searchResultsAttributeValue')]
        prices = [td.get_text(' ', strip=True) for td in tr.select('td.searchResultsPriceValue')]
        date = tr.select_one('td.searchResultsDateValue')
        loc = tr.select_one('td.searchResultsLocationValue')
        store = tr.select_one('a.store-icon')
        rows.append(dict(
            ilan_no=tr['data-id'], currency=tr.get('data-currency'),
            title=a.get_text(strip=True), url=a.get('href'),
            area_raw=attrs[0] if attrs else None,
            price_raw=prices[0] if prices else None,
            unit_raw=prices[1] if len(prices) > 1 else None,
            date_raw=date.get_text(' ', strip=True) if date else None,
            loc_raw=loc.get_text('|', strip=True) if loc else None,
            store=store.get('title') if store else None,
            page=os.path.basename(f)))
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
print(len(df), df.ilan_no.nunique())
print(df.head(3).T)
