"""Alanya Arsa Değerleme – Karar Destek Sistemi (Streamlit).
Çalıştırma: streamlit run app/app.py   ·   Harici API yok; altlık harita isteğe bağlı."""
import json, io, datetime as dt
import numpy as np, pandas as pd, streamlit as st, folium
from streamlit_folium import st_folium
from core import (Engine, IMAR, IMAR_TR, POI_LAYERS, FAIR_BAND, ASSETS, MODELS, DATA, template_csv, template_geojson)

# ------------------------------------------------------------------ proje bilgileri
PROJECT = 'A GIS and ML-Based Land Parcel Valuation System for Decision Support – Alanya'
MEMBERS = ['Dilek ÜNLÜ (2210213049)', 'Saliha ÇELİK (2210213058)']
SUPERVISOR = 'Dr. Öğr. Üyesi Sohaib K. M. Abujayyab'
COURSE = 'CME434 Geographic Information Systems · Karabük University'

st.set_page_config(page_title='Alanya Arsa Değerleme', page_icon='🗺️', layout='wide')

# Harita kütüphanesi (Leaflet) uygulamanın içinden sunulur → çalışırken CDN / harici kaynak gerekmez
# (data: URI olarak gömülür; adres öneki ne olursa olsun çalışır — Streamlit Cloud uygulamayı /~/+/ altında sunar)
import base64
from pathlib import Path as _P
_S = _P(__file__).parent / 'static'
_b64 = lambda f: base64.b64encode((_S / f).read_bytes()).decode()
folium.Map.default_js = [('leaflet', 'data:text/javascript;base64,' + _b64('leaflet.js'))]
folium.Map.default_css = [('leaflet_css', 'data:text/css;base64,' + _b64('leaflet.css'))]


def header():
    st.markdown(f"### {PROJECT}")
    st.caption(f"{COURSE} · Grup: {', '.join(MEMBERS)} · Supervisor: {SUPERVISOR}")
    st.warning('Sonuçlar yalnızca yol göstericidir; lisanslı bir değerleme uzmanının resmî ekspertiz raporu değildir.', icon='⚠️')


@st.cache_resource
def engine():
    return Engine()


E = engine()
OV = json.load(open(ASSETS / 'overlays.json'))
BOUNDARY = json.load(open(ASSETS / 'boundary.geojson'))
CENTER = [36.58, 32.08]
CLASS_COLOR = {'Ucuz': '#1a9850', 'Makul': '#fdae61', 'Pahalı': '#d73027'}
tl = lambda v: f"{v:,.0f}".replace(',', '.')

header()
with st.sidebar:
    st.subheader('Harita ayarları')
    use_basemap = st.toggle('Altlık harita (OpenStreetMap)', value=True,
                            help='İsteğe bağlıdır. Kapatıldığında uygulama tamamen yerel verilerle çalışır.')
    overlay = st.radio('Bindirme katmanı', ['Tahmini değer (TL/m²)', 'Fiyat endeksi (medyan=100)', 'Yok'])
    st.divider()
    st.caption(f"Aktif model: **{E.bundle['name']} {E.bundle['version']}** · eğitim: {E.bundle['trained']}")


def base_map(zoom=10, center=CENTER):
    m = folium.Map(location=center, zoom_start=zoom, tiles='OpenStreetMap' if use_basemap else None, control_scale=True)
    if not use_basemap:
        m.get_root().html.add_child(folium.Element('<style>.leaflet-container{background:#eef2f5}</style>'))
    if overlay != 'Yok':
        fn = 'value_overlay.png' if overlay.startswith('Tahmini') else 'index_overlay.png'
        folium.raster_layers.ImageOverlay(str(ASSETS / fn), bounds=OV['bounds'], opacity=.75, name=overlay).add_to(m)
    folium.GeoJson(BOUNDARY, name='Alanya sınırı', style_function=lambda _: {'color': '#222', 'weight': 1.5, 'fill': False}).add_to(m)
    return m


def legend():
    if overlay.startswith('Tahmini'):
        lo, hi = OV['value_range']; st.caption(f'🟩 düşük ({tl(lo)} TL/m²) → 🟨 → 🟥 yüksek ({tl(hi)} TL/m²) · log ölçek')
    elif overlay.startswith('Fiyat'):
        lo, hi = OV['index_range']; st.caption(f'🟦 {lo:.0f} (medyanın altı) → ⬜ 100 (medyan) → 🟥 {hi:.0f} (medyanın üstü)')


tabs = st.tabs(['🗺️ Harita & tahmin', '⚖️ Adil fiyat kontrolü', '🔎 Arsa ara', '🧪 Senaryo', '📈 Fiyat endeksi',
                '⬆️ Veri yükle & modeli güncelle', 'ℹ️ Model & indirme'])
L = E.listings()

# ================================================================== 1. HARİTA & TAHMİN
with tabs[0]:
    c1, c2 = st.columns([2.2, 1])
    with c2:
        st.markdown('**İlan filtreleri**')
        f_imar = st.multiselect('İmar durumu', IMAR, default=IMAR, format_func=IMAR_TR.get)
        f_cls = st.multiselect('Değer sınıfı (ilan fiyatı / model tahmini)', ['Ucuz', 'Makul', 'Pahalı'], default=['Ucuz', 'Makul', 'Pahalı'])
        st.markdown('**Tıklanan nokta için varsayımlar**')
        area = st.number_input('Parsel alanı (m²)', 50, 200_000, 600, step=50, key='m_area')
        imar = st.selectbox('İmar durumu', IMAR, index=1, format_func=IMAR_TR.get, key='m_imar')
    with c1:
        m = base_map()
        show = L[L.imar_durumu.isin(f_imar) & L.deger_sinifi.isin(f_cls)]
        for _, r in show.iterrows():
            folium.CircleMarker([r.latitude, r.longitude], radius=5, color='#333', weight=.6, fill=True,
                                fill_color=CLASS_COLOR[r.deger_sinifi], fill_opacity=.9,
                                tooltip=(f"{r.mahalle} · {IMAR_TR[r.imar_durumu]}<br>{tl(r.area_m2)} m² · {tl(r.price_tl)} TL<br>"
                                         f"İlan: {tl(r.unit_tl_m2)} TL/m² · Model: {tl(r.tahmin_tl_m2)} TL/m²<br><b>{r.deger_sinifi}</b>")).add_to(m)
        out = st_folium(m, height=560, use_container_width=True, returned_objects=['last_clicked'], key='map1')
        legend(); st.caption(f'Haritada {len(show)} ilan gösteriliyor. Noktalar: 🟢 ucuz · 🟠 makul · 🔴 pahalı (±%15).')
    with c2:
        ck = (out or {}).get('last_clicked')
        if ck:
            f = E.point_features(ck['lat'], ck['lng'], area, imar)
            if f is None:
                st.error('Bu nokta çalışma alanı (uydu verisi) dışında.')
            else:
                p = E.predict_unit(f)[0]
                st.metric('Tahmini değer', f'{tl(p)} TL/m²', help='Random Forest, 27 özellik')
                st.metric(f'{tl(area)} m² için toplam', f'{tl(p * area)} TL')
                st.caption(f"📍 {ck['lat']:.5f}, {ck['lng']:.5f} · denize {tl(f['dist_coast'])} m · merkeze {tl(f['dist_center'])} m")
                with st.expander('Bu tahmini en çok etkileyen özellikler (SHAP)'):
                    st.dataframe(E.explain(f), hide_index=True, width='stretch')
        else:
            st.info('Tahmin için haritada bir noktaya tıklayın.')

# ================================================================== 2. ADİL FİYAT
with tabs[1]:
    st.markdown('Bir ilanın konumunu, alanını, imarını ve fiyatını girin; sistem model tahminiyle karşılaştırır. '
                f'Fark ±%{int(FAIR_BAND * 100)} içindeyse **makul** kabul edilir.')
    a, b = st.columns([1, 1.6])
    with a:
        lat = st.number_input('Enlem', 36.2, 36.9, 36.5446, format='%.5f')
        lon = st.number_input('Boylam', 31.7, 32.7, 32.0122, format='%.5f')
        ar = st.number_input('Alan (m²)', 50, 200_000, 600, step=50, key='f_area')
        im = st.selectbox('İmar durumu', IMAR, index=1, format_func=IMAR_TR.get, key='f_imar')
        pr = st.number_input('İlan fiyatı (TL)', 10_000, 2_000_000_000, 9_000_000, step=100_000)
        hs = st.checkbox('Hisseli tapu')
        go = st.button('Kontrol et', type='primary')
    with b:
        if go:
            f = E.point_features(lat, lon, ar, im, int(hs))
            if f is None:
                st.error('Konum çalışma alanı dışında.')
            else:
                p = E.predict_unit(f)[0]; lab, ratio = E.fair_label(pr / ar, p)
                icon = {'Ucuz': '🟢', 'Makul': '🟠', 'Pahalı': '🔴'}[lab]
                st.subheader(f'{icon} {lab}')
                x1, x2, x3 = st.columns(3)
                x1.metric('İlan birim fiyatı', f'{tl(pr / ar)} TL/m²'); x2.metric('Model tahmini', f'{tl(p)} TL/m²')
                x3.metric('Fark', f'{(ratio - 1) * 100:+.0f}%')
                st.caption(f'Makul aralık: {tl(p * (1 - FAIR_BAND) * ar)} – {tl(p * (1 + FAIR_BAND) * ar)} TL')
                mm = base_map(13, [lat, lon]); folium.CircleMarker([lat, lon], radius=9, color='#000', weight=2, fill=True, fill_color={'Ucuz': '#1a9850', 'Makul': '#fdae61', 'Pahalı': '#d73027'}[lab], fill_opacity=.9, tooltip=lab).add_to(mm)
                st_folium(mm, height=330, use_container_width=True, returned_objects=[], key='map2')

# ================================================================== 3. ARSA ARA
with tabs[2]:
    st.markdown('Bütçenize ve ihtiyacınıza uyan ilanları **değer oranına** göre sıralar (model tahmini / ilan fiyatı; yüksek = daha avantajlı).')
    s1, s2, s3 = st.columns(3)
    budget = s1.slider('Bütçe (milyon TL)', 0.1, 100.0, (1.0, 15.0), 0.1)
    msq = s2.slider('Alan (m²)', 50, 20_000, (300, 3_000), 50)
    sim = s3.multiselect('İmar', IMAR, default=IMAR, format_func=IMAR_TR.get, key='s_imar')
    q = L[L.price_tl.between(budget[0] * 1e6, budget[1] * 1e6) & L.area_m2.between(*msq) & L.imar_durumu.isin(sim)].copy()
    q['deger_orani'] = (q.tahmin_tl_m2 / q.unit_tl_m2).round(2)
    q = q.sort_values('deger_orani', ascending=False)
    st.caption(f'{len(q)} ilan bulundu.')
    st.dataframe(q[['mahalle', 'imar_durumu', 'area_m2', 'price_tl', 'unit_tl_m2', 'tahmin_tl_m2', 'deger_orani', 'deger_sinifi']]
                 .rename(columns={'imar_durumu': 'imar', 'area_m2': 'm²', 'price_tl': 'fiyat (TL)', 'unit_tl_m2': 'ilan TL/m²',
                                  'tahmin_tl_m2': 'model TL/m²', 'deger_orani': 'değer oranı', 'deger_sinifi': 'sınıf'}),
                 hide_index=True, width='stretch', height=280)
    if len(q):
        mq = base_map()
        for _, r in q.head(20).iterrows():
            folium.CircleMarker([r.latitude, r.longitude], radius=7, color='#000', weight=1, fill=True, fill_opacity=.9,
                                fill_color=CLASS_COLOR[r.deger_sinifi], tooltip=f"{r.mahalle}: oran {r.deger_orani}").add_to(mq)
        st_folium(mq, height=380, use_container_width=True, returned_objects=[], key='map3')

# ================================================================== 4. SENARYO
with tabs[3]:
    st.markdown('**Ne olur?** Bir noktanın değerinin; imar değişikliği veya yakına yeni bir park, durak, okul, hastane ya da yol '
                'yapılmasıyla nasıl değişeceğini görün. Önce haritada parselin yerine tıklayın.')
    st.caption('Not: İlan sayfalarında emsal/KAKS bilgisi tutarlı olarak yer almadığı için modelde emsal yok; '
               'emsal senaryosu yerine imar değişikliği senaryosu sunulur.')
    k1, k2 = st.columns([2, 1])
    with k2:
        sc_area = st.number_input('Alan (m²)', 50, 200_000, 600, step=50, key='sc_area')
        im0 = st.selectbox('Mevcut imar', IMAR, index=2, format_func=IMAR_TR.get, key='sc_i0')
        im1 = st.selectbox('Senaryodaki imar', IMAR, index=1, format_func=IMAR_TR.get, key='sc_i1')
        poi = st.selectbox('Eklenecek yeni tesis', ['(yok)'] + list(POI_LAYERS))
        dist = st.slider('Tesisin parsele uzaklığı (m)', 50, 3000, 300, 50)
    with k1:
        ms = base_map(11)
        o4 = st_folium(ms, height=460, use_container_width=True, returned_objects=['last_clicked'], key='map4')
    with k2:
        ck = (o4 or {}).get('last_clicked')
        if ck:
            plat = ck['lat'] + dist / 111_320
            pois = [] if poi == '(yok)' else [(poi, plat, ck['lng'])]
            f0 = E.point_features(ck['lat'], ck['lng'], sc_area, im0)
            f1 = E.point_features(ck['lat'], ck['lng'], sc_area, im1, new_pois=pois)
            if f0 is None:
                st.error('Nokta çalışma alanı dışında.')
            else:
                p0, p1 = E.predict_unit(f0)[0], E.predict_unit(f1)[0]
                st.metric('Bugün', f'{tl(p0)} TL/m²'); st.metric('Senaryo', f'{tl(p1)} TL/m²', f'{(p1 / p0 - 1) * 100:+.1f}%')
                st.caption(f'Toplam değer farkı ({tl(sc_area)} m²): {tl((p1 - p0) * sc_area)} TL')
        else:
            st.info('Haritada bir parsel seçin.')

# ================================================================== 5. FİYAT ENDEKSİ
with tabs[4]:
    st.markdown('Endeks = tahmini değer / Alanya medyanı × 100. **100** Alanya ortası, **200** medyanın iki katı demektir. '
                'Harita varsayılan senaryoyu gösterir: medyan alan, müstakil tapu, imar belirtilmemiş.')
    e1, e2 = st.columns([2, 1])
    with e1:
        mi = folium.Map(location=CENTER, zoom_start=10, tiles='OpenStreetMap' if use_basemap else None)
        folium.raster_layers.ImageOverlay(str(ASSETS / 'index_overlay.png'), bounds=OV['bounds'], opacity=.8).add_to(mi)
        folium.GeoJson(BOUNDARY, style_function=lambda _: {'color': '#222', 'weight': 1.5, 'fill': False}).add_to(mi)
        st_folium(mi, height=520, use_container_width=True, returned_objects=[], key='map5')
        lo, hi = OV['index_range']; st.caption(f'🟦 {lo:.0f} → ⬜ 100 → 🟥 {hi:.0f}')
    with e2:
        me = pd.read_csv(ASSETS / 'mahalle_endeks.csv')
        st.markdown('**Mahalle / köy endeksleri**')
        st.dataframe(me[['name', 'endeks', 'tahmin_tl_m2']].rename(columns={'name': 'mahalle', 'tahmin_tl_m2': 'TL/m²'}),
                     hide_index=True, width='stretch', height=480)

# ================================================================== 6. YÜKLE & GÜNCELLE
with tabs[5]:
    st.markdown('Yeni ilanları şablona uygun **CSV** veya **GeoJSON** olarak yükleyin. Sistem kontrol eder, özellikleri '
                'yerel katmanlardan hesaplar ve modeli yeniden eğitir.')
    t1, t2 = st.columns(2)
    t1.download_button('📄 CSV şablonu', template_csv(), 'alanya_upload_template.csv', 'text/csv')
    t2.download_button('🗺️ GeoJSON şablonu', template_geojson(), 'alanya_upload_template.geojson', 'application/geo+json')
    st.caption(f"Zorunlu: latitude, longitude, area_m2, price_tl, imar_durumu ({', '.join(IMAR)}). "
               'İsteğe bağlı: hisseli (0/1), emlak_ofisi (0/1), ilan_tarihi.')
    up = st.file_uploader('Dosya yükle', type=['csv', 'geojson', 'json'])
    if up:
        try:
            df = E.read_upload(up.name, up.getvalue())
        except Exception as ex:
            st.error(f'Dosya okunamadı: {ex}'); df = None
        if df is not None:
            valid, errs = E.validate(df)
            for e_ in errs: st.error(e_)
            st.success(f'{len(valid)} / {len(df)} satır geçerli.')
            if len(valid) and st.button('Özellikleri hesapla ve modeli yeniden eğit', type='primary'):
                with st.spinner('Özellikler hesaplanıyor ve model eğitiliyor (mekânsal CV)…'):
                    rows, dropped = E.featurize(valid)
                    if dropped: st.warning(f'{dropped} satır uydu verisi kapsamı dışında kaldı.')
                    res = E.retrain(rows)
                st.session_state['retrain'] = res
    if 'retrain' in st.session_state:
        r = st.session_state['retrain']
        st.subheader(f"Model güncellendi → {r['version']}")
        cmp = pd.DataFrame([{'': 'Önce (eski veri, mekânsal CV)', **r['before']}, {'': 'Sonra (yeni veri dahil, mekânsal CV)', **r['after']}])
        st.dataframe(cmp, hide_index=True, width='stretch')
        if r['old_model_on_new_data']:
            st.caption(f"Eski modelin yeni yüklenen ilanlardaki ortalama mutlak hatası: {tl(r['old_model_on_new_data']['MAE_TL'])} TL/m²")
        st.caption(f"Kaydedilen dosya: models/{r['path']} · tarih: {dt.datetime.now():%d.%m.%Y %H:%M}")
        st.download_button('⬇️ Güncellenmiş eğitim verisi (CSV)', E.data.to_csv(index=False).encode(), 'training_data_updated.csv')

# ================================================================== 7. MODEL & İNDİRME
with tabs[6]:
    st.markdown('#### Model karşılaştırması (mekânsal blok CV, 5 kat)')
    st.dataframe(pd.read_csv(MODELS / 'model_comparison.csv').drop(columns=['En iyi parametreler']), hide_index=True, width='stretch')
    mor = json.load(open(DATA / 'processed' / 'morans_i.json'))
    st.caption(f"Global Moran's I = {mor['morans_I']} (p = {mor['p_value']}) → güçlü mekânsal kümelenme; bu yüzden rastgele değil mekânsal CV kullanıldı.")
    g1, g2 = st.columns(2)
    fig = DATA.parent / 'figures'
    g1.image(str(fig / '05_shap_summary.png'), caption='SHAP özeti (Random Forest)')
    g2.image(str(fig / '03_lisa_map.png'), caption='LISA kümeleri')
    st.markdown('#### İndir')
    d1, d2, d3 = st.columns(3)
    d1.download_button('İlan noktaları + tahminler (CSV)', L.drop(columns=[c for c in L.columns if c.startswith(('imar_',))]).to_csv(index=False).encode(),
                       'alanya_listings_predictions.csv')
    d2.download_button('Değer grid’i (GeoTIFF, 30 m)', open(DATA / 'processed' / 'value_grid_30m.tif', 'rb').read(), 'alanya_value_grid_30m.tif')
    d3.download_button('Mahalle endeksleri (CSV)', open(ASSETS / 'mahalle_endeks.csv', 'rb').read(), 'alanya_mahalle_endeks.csv')
    st.caption('Veri kaynakları: ilanlar (sahibinden.com, emlakjet.com; 8 Aralık 2026, elle kaydedilen sayfalar) · Sentinel-2 L2A (ESA) · '
               'VIIRS DNB (NOAA) · Copernicus DEM GLO-30 · ESA WorldCover 2021 · GHSL P2023A (JRC) · OpenStreetMap katkıcıları.')
