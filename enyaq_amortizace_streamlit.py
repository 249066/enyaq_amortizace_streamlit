"""
Streamlit web verze amortizační analýzy Škoda Enyaq.

Spuštění (v terminálu):
    pip install streamlit plotly pandas numpy scipy openpyxl
    streamlit run enyaq_amortizace_streamlit.py

Aplikace se otevře v prohlížeči na http://localhost:8501.

Data se nahrávají přes file uploader v levém panelu — žádná pevná cesta v kódu.
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from scipy.optimize import curve_fit
from scipy.stats import pearsonr
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# KONFIGURACE — volitelný lokální fallback (pokud Excel leží vedle skriptu)
# ─────────────────────────────────────────────
LOCAL_FALLBACK = Path(__file__).parent / 'qfb - enyaq.xlsx'

POHON_COLORS = {'4x4': '#e74c3c', 'zadní': '#3498db'}
POHON_DASH   = {'4x4': 'dash',    'zadní': 'solid'}
KAR_SYMBOLS  = {'SUV': 'circle', 'Kombi': 'square', 'Kupé': 'triangle-up'}

st.set_page_config(
    page_title='Amortizace Škoda Enyaq',
    page_icon='🚗',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ─────────────────────────────────────────────
# NAČTENÍ DAT (s cache pro rychlost)
# ─────────────────────────────────────────────
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    df = df.rename(columns={
        'Stáří [měsíce]':   'stari_mesice',
        'Stáří [rok]':      'stari_rok',
        'Cena (s DPH)':     'cena',
        'Nájezd [km]':      'najezd',
        'Kapacita baterie': 'kapacita',
        'Výkon [kW]':       'vykon',
        'Motorizace':       'pohon',
        'Karoserie':        'karoserie',
        'Tech. stav':       'stav',
        'SoH':              'soh',
    })
    df = df.dropna(subset=['cena', 'stari_mesice', 'najezd'])
    df = df[(df['cena'] > 0) & (df['kapacita'] > 0) & (df['najezd'] >= 0)]

    def group_kap(k):
        if k in [52, 55]:               return 50
        elif k in [57, 58, 60, 62, 63]: return 60
        elif k in [77, 80, 82, 84, 85]: return 80
        return None

    df['kap_skupina'] = df['kapacita'].apply(group_kap)
    df = df[df['kap_skupina'].notna()].copy()
    df['kap_skupina'] = df['kap_skupina'].astype(int)

    # Normalizace ID vozu — Enyaq má v Excelu čísla (1, 2, ...), Tesla má 't1, t2, ...'.
    # Sjednotíme na 't1, t2, ...' kvůli čitelnosti v selectboxu a tooltipu.
    def _norm_auto(v):
        if pd.isna(v):
            return ''
        s = str(v).strip()
        if s.isdigit():
            return f't{int(s)}'
        return s
    df['Auto'] = df['Auto'].apply(_norm_auto)
    return df

# ─────────────────────────────────────────────
# REGRESE — exponenciální (adaptivní b0); lineární fallback
# ─────────────────────────────────────────────
def exp_decay(x, a, b):
    return a * np.exp(-b * x)

def fit_exp_or_linear(x, y):
    """Vrátí (x_r, y_fit, R², kind) — kind je 'exp' nebo 'lin'."""
    x, y = np.array(x, float), np.array(y, float)
    if len(x) < 5:
        return None
    x_r = np.linspace(x.min(), x.max(), 300)
    x_span = max(x.max() - x.min(), 1e-9)
    b0 = np.log(2.0) / x_span
    try:
        popt, _ = curve_fit(exp_decay, x, y, p0=[y.max(), b0], maxfev=8000)
        if popt[1] <= 0:
            raise ValueError('není klesající')
        y_fit = exp_decay(x_r, *popt)
        r, _ = pearsonr(y, exp_decay(x, *popt))
        return x_r, y_fit, r**2, 'exp'
    except Exception:
        try:
            coeffs = np.polyfit(x, y, 1)
            y_fit = np.polyval(coeffs, x_r)
            r, _ = pearsonr(y, np.polyval(coeffs, x))
            return x_r, y_fit, r**2, 'lin'
        except Exception:
            return None

# ─────────────────────────────────────────────
# UI HEADER
# ─────────────────────────────────────────────
st.title('🚗 Amortizace Škoda Enyaq')
st.caption('Analýza závislosti ceny na stáří a nájezdu — exponenciální regrese zvlášť dle pohonu')

# ─────────────────────────────────────────────
# NAČTENÍ DAT — file uploader v sidebaru (s lokálním fallbackem)
# ─────────────────────────────────────────────
with st.sidebar:
    st.header('📂 Data')
    uploaded = st.file_uploader(
        'Nahraj Excel (qfb - enyaq.xlsx)',
        type=['xlsx', 'xlsm'],
        help='Nahraj soubor s daty inzerce. Vyžaduje sloupce: Auto, Karoserie, '
             'Tech. stav, Cena (s DPH), Nájezd [km], Motorizace, Stáří [měsíce], '
             'Stáří [rok], Kapacita baterie, Výkon [kW].',
    )

source_label = None
df = None

if uploaded is not None:
    try:
        df = load_data(uploaded)
        source_label = f'nahraný soubor: **{uploaded.name}**'
    except Exception as e:
        st.error(f'❌ Chyba při čtení nahraného souboru: {e}')
        st.stop()
elif LOCAL_FALLBACK.exists():
    try:
        df = load_data(str(LOCAL_FALLBACK))
        source_label = f'lokální soubor: `{LOCAL_FALLBACK.name}`'
    except Exception as e:
        st.error(f'❌ Chyba při načítání lokálního souboru: {e}')
        st.stop()
else:
    st.info('👈 Nahraj Excel soubor v levém panelu, aby se aplikace spustila.')
    st.stop()

# ─────────────────────────────────────────────
# SIDEBAR — FILTRY
# ─────────────────────────────────────────────
with st.sidebar:
    st.header('Filtry')

    pohon_options = sorted(df['pohon'].dropna().unique().tolist())
    pohon_sel = st.multiselect('Pohon', pohon_options, default=pohon_options)

    kar_options = sorted(df['karoserie'].dropna().unique().tolist())
    kar_sel = st.multiselect('Karoserie', kar_options, default=kar_options)

    kap_options = sorted(df['kap_skupina'].unique().tolist())
    kap_labels = {50: '~50 kWh (52,55)', 60: '~60 kWh (57-63)', 80: '~80 kWh (77-85)'}
    kap_sel = st.multiselect(
        'Kapacita baterie',
        kap_options,
        default=kap_options,
        format_func=lambda k: kap_labels.get(k, f'{k} kWh'),
    )

    st.divider()
    st.header('Označení vozu')

    # Filtrovaná data — pro selectbox pinu nabízíme jen viditelné vozy
    dff = df[
        df['pohon'].isin(pohon_sel)
        & df['karoserie'].isin(kar_sel)
        & df['kap_skupina'].isin(kap_sel)
    ].copy()

    pin_options = ['— žádné —'] + dff['Auto'].tolist()
    pin_sel = st.selectbox(
        'Připíchnout auto (zlatá hvězda v obou grafech)',
        pin_options,
        index=0,
        help='Vybraný vůz se zvýrazní v obou grafech, ať vidíš, jak souvisí jeho stáří a nájezd s cenou.',
    )
    pinned = None if pin_sel == '— žádné —' else pin_sel

    if st.button('🔄 Reset filtrů', use_container_width=True):
        st.rerun()

# ─────────────────────────────────────────────
# OBSAH STRÁNKY
# ─────────────────────────────────────────────
if len(dff) == 0:
    st.warning('Aktuální filtry nevybírají žádné vozy. Uvolni nějaký filtr v levém panelu.')
    st.stop()

# Hlavička se statistikami
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric('Vozů ve výběru', len(dff))
c2.metric('Cena medián',  f'{dff["cena"].median()/1000:.0f}k Kč')
c3.metric('Cena průměr',  f'{dff["cena"].mean()/1000:.0f}k Kč')
c4.metric('Nájezd medián', f'{dff["najezd"].median()/1000:.0f}k km')
c5.metric('Stáří medián',  f'{dff["stari_mesice"].median():.0f} měs.')


# ─────────────────────────────────────────────
# KRESLENÍ GRAFU — Plotly
# ─────────────────────────────────────────────
def hover_template():
    return (
        '<b>%{customdata[0]}</b> (%{customdata[1]} / %{customdata[2]})<br>'
        'Kapacita: %{customdata[3]} kWh<br>'
        'Cena:     %{y:,.0f} Kč<br>'
        'Stáří:    %{customdata[4]:.0f} měs.<br>'
        'Nájezd:   %{customdata[5]:,.0f} km<br>'
        'Stav:     %{customdata[6]}'
        '<extra></extra>'
    )


def make_chart(dff: pd.DataFrame, xcol: str, xlabel: str, title: str, pinned: str | None) -> go.Figure:
    fig = go.Figure()

    # Body — pro každou kombinaci pohon × karoserie samostatná stopa (kvůli legendě)
    for pohon in sorted(dff['pohon'].unique()):
        sub_p = dff[dff['pohon'] == pohon]
        color = POHON_COLORS.get(pohon, '#7f8c8d')
        for kar in sorted(sub_p['karoserie'].unique()):
            ss = sub_p[sub_p['karoserie'] == kar]
            if ss.empty:
                continue
            customdata = np.column_stack([
                ss['Auto'].values,
                ss['pohon'].values,
                ss['karoserie'].values,
                ss['kap_skupina'].astype(int).astype(str).values + ' (' + ss['kapacita'].astype(int).astype(str) + ')',
                ss['stari_mesice'].astype(float).values,
                ss['najezd'].astype(float).values,
                ss['stav'].astype(str).values,
            ])
            fig.add_trace(go.Scatter(
                x=ss[xcol], y=ss['cena'],
                mode='markers',
                name=f'{pohon} / {kar} (n={len(ss)})',
                marker=dict(
                    size=10, color=color,
                    symbol=KAR_SYMBOLS.get(kar, 'circle'),
                    line=dict(width=0.5, color='rgba(0,0,0,0.3)'),
                ),
                customdata=customdata,
                hovertemplate=hover_template(),
                legendgroup=pohon,
            ))

    # Exponenciální regrese zvlášť pro každý pohon
    for pohon in sorted(dff['pohon'].unique()):
        sub = dff[dff['pohon'] == pohon]
        result = fit_exp_or_linear(sub[xcol], sub['cena'])
        if result is None:
            continue
        x_r, y_fit, r2, kind = result
        kind_lbl = 'Exp.' if kind == 'exp' else 'Lin.'
        fig.add_trace(go.Scatter(
            x=x_r, y=y_fit,
            mode='lines',
            name=f'{kind_lbl} regrese {pohon} (R²={r2:.3f})',
            line=dict(
                color=POHON_COLORS.get(pohon, '#7f8c8d'),
                dash=POHON_DASH.get(pohon, 'solid'),
                width=3,
            ),
            legendgroup=pohon,
            hovertemplate=f'Regrese {pohon}<br>%{{x}}<br>%{{y:,.0f}} Kč<extra></extra>',
        ))

    # Pinned auto — zlatá hvězda
    if pinned:
        pin_row = dff[dff['Auto'] == pinned]
        if not pin_row.empty:
            r0 = pin_row.iloc[0]
            fig.add_trace(go.Scatter(
                x=[r0[xcol]], y=[r0['cena']],
                mode='markers',
                name=f'⭐ {pinned}',
                marker=dict(size=22, color='gold', symbol='star',
                            line=dict(width=2, color='black')),
                customdata=[[
                    r0['Auto'], r0['pohon'], r0['karoserie'],
                    f"{int(r0['kap_skupina'])} ({int(r0['kapacita'])})",
                    float(r0['stari_mesice']), float(r0['najezd']), str(r0['stav'])
                ]],
                hovertemplate=hover_template(),
                showlegend=True,
            ))

    fig.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title='Cena [Kč]',
        height=520,
        hovermode='closest',
        template='plotly_white',
        legend=dict(orientation='v', yanchor='top', y=0.98, xanchor='right', x=0.99,
                    bgcolor='rgba(255,255,255,0.85)', bordercolor='#ccc', borderwidth=1),
        margin=dict(l=60, r=20, t=60, b=50),
    )
    if xcol == 'najezd':
        fig.update_xaxes(tickformat=',.0f', ticksuffix=' km')
    else:
        fig.update_xaxes(ticksuffix=' měs.')
    fig.update_yaxes(tickformat=',.0f', ticksuffix=' Kč')
    return fig


# Dvě stopy v sloupcích pod sebou (širší pro web)
fig1 = make_chart(dff, 'stari_mesice', 'Stáří [měsíce]',
                  'Graf 1: Cena vs Stáří', pinned)
fig2 = make_chart(dff, 'najezd',       'Nájezd [km]',
                  'Graf 2: Cena vs Nájezd', pinned)

st.plotly_chart(fig1, use_container_width=True)
st.plotly_chart(fig2, use_container_width=True)

# ─────────────────────────────────────────────
# ROZPAD PODLE POHONU + DETAIL PIN
# ─────────────────────────────────────────────
with st.expander('📊 Rozpad podle pohonu', expanded=False):
    summary = (
        dff.groupby('pohon')
           .agg(pocet=('cena', 'size'),
                cena_median=('cena', 'median'),
                cena_prumer=('cena', 'mean'),
                najezd_median=('najezd', 'median'),
                stari_median=('stari_mesice', 'median'))
           .round(0)
    )
    summary['cena_median']   = summary['cena_median'].apply(lambda v: f'{v/1000:.0f}k Kč')
    summary['cena_prumer']   = summary['cena_prumer'].apply(lambda v: f'{v/1000:.0f}k Kč')
    summary['najezd_median'] = summary['najezd_median'].apply(lambda v: f'{v/1000:.0f}k km')
    summary['stari_median']  = summary['stari_median'].apply(lambda v: f'{v:.0f} měs.')
    st.dataframe(summary, use_container_width=True)

if pinned:
    pin_row = dff[dff['Auto'] == pinned]
    if not pin_row.empty:
        with st.expander(f'⭐ Detail vozu {pinned}', expanded=True):
            r0 = pin_row.iloc[0]
            d1, d2, d3, d4 = st.columns(4)
            d1.metric('Cena', f'{r0["cena"]/1000:.0f}k Kč')
            d2.metric('Stáří', f'{r0["stari_mesice"]:.0f} měs.')
            d3.metric('Nájezd', f'{r0["najezd"]/1000:.1f}k km')
            d4.metric('Kapacita', f'{int(r0["kap_skupina"])} kWh')
            st.write(f'**Pohon:** {r0["pohon"]}  •  **Karoserie:** {r0["karoserie"]}  '
                     f'•  **Stav:** {r0["stav"]}  •  **VIN:** `{r0.get("VIN", "—")}`')

# ─────────────────────────────────────────────
# DATATABULKA (volitelně)
# ─────────────────────────────────────────────
with st.expander(f'🗂️ Tabulka aktuálního výběru ({len(dff)} vozů)', expanded=False):
    show_cols = ['Auto', 'pohon', 'karoserie', 'kap_skupina', 'kapacita',
                 'cena', 'stari_mesice', 'najezd', 'stav']
    show_cols = [c for c in show_cols if c in dff.columns]
    st.dataframe(dff[show_cols].reset_index(drop=True), use_container_width=True)

st.caption(f'Zdroj dat: {source_label} • Celkem řádků: {len(df)} • Po filtrech: {len(dff)}')
