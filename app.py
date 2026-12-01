"""Streamlit-app till mitt ML-projekt om flygpassagerares nöjdhet.

Kör notebooken först (den sparar modellerna i models/), sedan:
    python -m streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# models/ relativt app.py, annars hittas den inte om terminalen står i fel mapp
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"

st.set_page_config(page_title="Flygpassagerarnas nöjdhet", layout="wide")

# --- tema / färger ---
NAVY = "#050A14"
NAVY_LIGHT = "#0B1424"
GOLD = "#C9A54C"
CHAMPAGNE = "#E6D3A3"
IVORY = "#F3EDE2"
MUTED = "#9AA7B8"
SLATE = "#4A5A70"
STEEL = "#7FA7C9"
ROSE = "#C0705A"

PALETTE = [GOLD, STEEL, CHAMPAGNE, ROSE, SLATE]

st.markdown(f"""
<style>
html, body, .stMarkdown, p, li, label {{ font-family: 'Segoe UI', Arial, Helvetica, sans-serif; }}
.stMarkdown p, .stMarkdown li {{ font-size: 1rem; line-height: 1.6; }}
[data-testid="stCaptionContainer"] p {{ font-size: .875rem !important; color: {MUTED} !important; }}
[data-testid="stWidgetLabel"] p {{ font-size: .9rem !important; }}

h1, h2, h3, h4, h5 {{ font-family: Georgia, 'Times New Roman', serif !important;
                     color: {IVORY} !important; letter-spacing: 0.3px; }}
h1 {{ font-size: 2.3rem !important; font-weight: 600 !important; }}
h2 {{ font-size: 1.6rem !important; font-weight: 600 !important; }}
h3 {{ font-size: 1.3rem !important; }}
h4 {{ font-size: 1.15rem !important; color: {CHAMPAGNE} !important; }}

.stApp {{ background: radial-gradient(ellipse at top, #0D1B33 0%, {NAVY} 60%); }}
.block-container {{ padding-top: 4.5rem; max-width: 1350px; }}

[data-testid="stHeader"] {{ background: transparent; }}

[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #172B4A 0%, #10203A 100%);
    border-right: 2px solid {GOLD}; }}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color: {GOLD} !important;
    font-weight: 700; }}
[data-testid="stSidebar"] label p {{ font-size: .92rem !important; }}
.brand {{ font-family: Georgia, 'Times New Roman', serif; font-size: 1.5rem; color: {GOLD};
          letter-spacing: 1.5px; line-height: 1.1; margin-bottom: .3rem; }}
.brand-sub {{ font-size: .68rem; letter-spacing: 2px; text-transform: uppercase; color: {MUTED}; }}

.rp {{ position: relative; margin: .2rem 0 .4rem 0; }}
.rp::before {{ content: ""; position: absolute; left: 17.5px; top: 14px; bottom: 14px;
    border-left: 2px dashed rgba(201,165,76,.35); }}
.rp-item {{ position: relative; display: flex; align-items: center; gap: .75rem; padding: .32rem .4rem;
    border-radius: 6px; text-decoration: none !important; color: {IVORY} !important; font-size: .92rem; }}
.rp-item:hover {{ background: rgba(201,165,76,.10); }}
.rp-mark {{ width: 24px; height: 24px; flex: none; display: flex; align-items: center; justify-content: center; }}
.rp-dot {{ width: 11px; height: 11px; border-radius: 50%; border: 2px solid {GOLD}; background: #13294A; }}
.rp-dot.done {{ background: {GOLD}; }}
.rp-item:hover .rp-dot {{ background: {GOLD}; }}
.rp-code {{ font-size: .72rem; letter-spacing: 2px; color: {MUTED}; width: 2.4rem; }}
.rp-item.now {{ color: {GOLD} !important; font-weight: 700; }}
.rp-item.now .rp-code {{ color: {GOLD}; }}

.eyebrow {{ font-size: .75rem; letter-spacing: 2.5px; text-transform: uppercase; color: {GOLD};
            margin-bottom: -.4rem; }}
.gold-rule {{ height: 1px; background: linear-gradient(90deg, {GOLD}, transparent);
              margin: .4rem 0 1.4rem 0; border: none; }}

[data-testid="stMetric"] {{ background: {NAVY_LIGHT}; border: 1px solid rgba(201,165,76,.25);
    border-top: 3px solid {GOLD}; border-radius: 6px; padding: 1rem 1.2rem; }}
[data-testid="stMetricLabel"] p {{ font-size: .78rem !important; letter-spacing: 1.5px;
    text-transform: uppercase; color: {MUTED} !important; }}
[data-testid="stMetricValue"] {{ font-family: Georgia, 'Times New Roman', serif;
    font-size: 1.9rem !important; color: {IVORY}; }}

[data-testid="stVerticalBlockBorderWrapper"] {{ border-color: rgba(201,165,76,.3) !important;
    border-radius: 8px; }}

.stButton button, .stFormSubmitButton button {{ border-radius: 2px; letter-spacing: 1.5px;
    text-transform: uppercase; font-size: .8rem; padding: .5rem .9rem; border: 1px solid {GOLD}; }}
.stButton button[kind="primary"], .stFormSubmitButton button {{ background: {GOLD}; color: {NAVY};
    font-weight: 700; }}
.stButton button[kind="secondary"] {{ background: transparent; color: {CHAMPAGNE}; }}

[data-testid="stExpander"] summary p {{ font-size: 1rem; color: {CHAMPAGNE}; }}
.stTabs [data-baseweb="tab"] p {{ font-size: .95rem; }}

.verdict {{ border: 1px solid {GOLD}; border-radius: 8px; padding: 1.4rem 1.8rem;
            background: {NAVY_LIGHT}; }}
.verdict .label {{ font-size: .85rem; letter-spacing: 3px; text-transform: uppercase; color: {MUTED}; }}
.verdict .value {{ font-family: Georgia, 'Times New Roman', serif; font-size: 1.9rem; color: var(--vcolor); }}
.verdict .text {{ font-size: 1.15rem; color: {IVORY}; }}


.stApp::before {{ content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
    opacity: .55; background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='900' height='520' viewBox='0 0 900 520'><g fill='none' stroke='%23C9A54C' stroke-opacity='.22' stroke-width='1.4' stroke-dasharray='6 9'><path d='M40 470 Q 420 40 880 210'/><path d='M120 510 Q 520 160 900 380'/><path d='M260 20 Q 600 260 900 60'/></g><g fill='%23C9A54C' fill-opacity='.35'><circle cx='40' cy='470' r='4'/><circle cx='880' cy='210' r='4'/><circle cx='900' cy='380' r='4'/><circle cx='260' cy='20' r='4'/></g></svg>") no-repeat right 40px top 0; }}

.brand-row {{ display: flex; align-items: center; gap: .7rem; }}
.brand-row svg {{ flex: none; }}

.route {{ display: flex; align-items: flex-start; margin: .5rem 0 1.8rem 0; }}
.route .stop {{ display: flex; flex-direction: column; align-items: center; width: 46px; flex: none;
    text-decoration: none !important; cursor: pointer; }}
.route .dot {{ transition: transform .15s; }}
.route a.stop:hover .dot {{ background: {GOLD}; transform: scale(1.35); }}
.route a.stop:hover .code {{ color: {GOLD}; }}
.route .dot {{ width: 11px; height: 11px; border-radius: 50%; border: 2px solid {GOLD};
    background: {NAVY}; margin-top: 6px; }}
.route .dot.done {{ background: {GOLD}; }}
.route .code {{ font-size: .65rem; letter-spacing: 2px; color: {MUTED}; margin-top: .45rem; }}
.route .code.now {{ color: {GOLD}; font-weight: 700; }}
.route .leg {{ flex: 1; border-top: 2px dashed rgba(201,165,76,.35); margin-top: 11px; }}
.route .leg.done {{ border-top: 2px solid {GOLD}; }}

.bp {{ display: flex; border-radius: 12px; overflow: hidden; margin: .4rem 0 1.6rem 0;
    background: linear-gradient(135deg, #12274A, #0B1830); border: 1px solid rgba(201,165,76,.45);
    box-shadow: 0 10px 30px rgba(0,0,0,.35); }}
.bp-main {{ flex: 3; padding: 1rem 1.4rem; }}
.bp-stub {{ flex: 1.1; padding: 1rem 1.2rem; border-left: 2px dashed rgba(201,165,76,.55);
    background: rgba(201,165,76,.06); display: flex; flex-direction: column; justify-content: space-between; }}
.bp-top {{ display: flex; justify-content: space-between; align-items: center;
    border-bottom: 1px solid rgba(201,165,76,.3); padding-bottom: .7rem; margin-bottom: 1rem; }}
.bp-title {{ font-size: .72rem; letter-spacing: 3px; text-transform: uppercase; color: {GOLD}; }}
.bp-route {{ display: flex; align-items: center; gap: 1.2rem; margin-bottom: 1rem; }}
.bp-city {{ font-family: Georgia, 'Times New Roman', serif; font-size: 1.6rem; color: {IVORY}; line-height: 1; }}
.bp-city small {{ display: block; font-family: 'Segoe UI', Arial, sans-serif; font-size: .65rem;
    letter-spacing: 1.5px; text-transform: uppercase; color: {MUTED}; margin-top: .3rem; }}
.bp-path {{ flex: 1; display: flex; align-items: center; gap: .5rem; }}
.bp-path span {{ flex: 1; border-top: 2px dashed rgba(201,165,76,.5); }}
.bp-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: .9rem 1.2rem; }}
.bp-field .k {{ font-size: .65rem; letter-spacing: 1.5px; text-transform: uppercase; color: {MUTED}; }}
.bp-field .v {{ font-size: .95rem; color: {IVORY}; font-weight: 600; }}
.bp-big {{ font-family: Georgia, 'Times New Roman', serif; font-size: 1.7rem; line-height: 1.1; }}
.bp-field .v.bp-big {{ font-size: 1.7rem; font-weight: 400; }}
.barcode {{ height: 46px; margin-top: .8rem; opacity: .8;
    background: repeating-linear-gradient(90deg, {IVORY} 0 2px, transparent 2px 4px, {IVORY} 4px 5px,
                transparent 5px 9px, {IVORY} 9px 12px, transparent 12px 14px); }}

/* mobil */
@media (max-width: 640px) {{
    .block-container {{ padding: 3.6rem 1rem 2rem 1rem !important; }}
    h1 {{ font-size: 1.55rem !important; }}
    h2 {{ font-size: 1.3rem !important; }}
    h3 {{ font-size: 1.12rem !important; }}
    h4 {{ font-size: 1.05rem !important; }}
    .stApp::before {{ display: none; }}
    
    .route {{ overflow-x: auto; padding-bottom: .3rem; }}
    .route .stop {{ width: 34px; }}
    .route .code {{ font-size: .56rem; letter-spacing: 1px; }}
    .route .leg {{ min-width: 6px; }}
    
    .bp {{ flex-direction: column; }}
    .bp-stub {{ border-left: none; border-top: 2px dashed rgba(201,165,76,.55); }}
    .bp-grid {{ grid-template-columns: repeat(2, 1fr); }}
    .bp-route {{ gap: .6rem; }}
    .bp-city {{ font-size: 1.2rem; }}
    .bp-city small {{ font-size: .55rem; }}
    .bp-big, .bp-field .v.bp-big {{ font-size: 1.4rem; }}
    
    [data-testid="stMetricValue"] {{ font-size: 1.5rem !important; }}
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{ flex-wrap: wrap !important;
        flex-direction: row !important; gap: .6rem !important; }}
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > div {{
        flex: 1 1 calc(50% - .6rem) !important; min-width: calc(50% - .6rem) !important; }}
    [data-testid="stMetric"] {{ padding: .7rem .8rem; }}
}}

#MainMenu, footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)

# gemensam stil för alla plotly-diagram
import plotly.io as pio
pio.templates["lyx"] = go.layout.Template(layout=dict(
    font=dict(family="Segoe UI, Arial, Helvetica, sans-serif", size=13, color=IVORY),
    title=dict(font=dict(family="Georgia, Times New Roman, serif", size=18, color=CHAMPAGNE)),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="rgba(255,255,255,.08)", zerolinecolor="rgba(255,255,255,.15)"),
    yaxis=dict(gridcolor="rgba(255,255,255,.08)", zerolinecolor="rgba(255,255,255,.15)"),
    colorway=PALETTE + [SLATE],
    hoverlabel=dict(font=dict(size=13, family="Segoe UI, Arial, sans-serif")),
))
pio.templates.default = "plotly_dark+lyx"

# --- variabler: (svenskt namn, grupp, förklaring) ---
VARIABLES = {
    # passageraren
    "Gender": ("Kön", "Om passageraren",
               "Passagerarens kön: Female (kvinna) eller Male (man)."),
    "Customer Type": ("Kundtyp", "Om passageraren",
                      "Loyal Customer = återkommande kund. disloyal Customer = inte lojal mot flygbolaget."),
    "Age": ("Ålder", "Om passageraren", "Passagerarens ålder i år."),
    # resan
    "Type of Travel": ("Resetyp", "Om resan",
                       "Syftet med resan: Business travel (affärsresa) eller Personal Travel (privatresa)."),
    "Class": ("Klass", "Om resan",
              "Reseklass: Business, Eco (ekonomi) eller Eco Plus (premium ekonomi)."),
    "Flight Distance": ("Flygavstånd", "Om resan", "Flygningens längd (i miles enligt datasetet)."),
    "Departure Delay in Minutes": ("Avgångsförsening", "Om resan",
                                   "Hur många minuter försenad avgången var."),
    "Arrival Delay in Minutes": ("Ankomstförsening", "Om resan",
                                 "Hur många minuter försenad ankomsten var."),
    # betyg 0-5
    "Inflight wifi service": ("Wifi ombord", "Betyg på tjänster", "Betyg på wifi ombord."),
    "Departure/Arrival time convenient": ("Lämpliga tider", "Betyg på tjänster",
                                          "Betyg på hur väl avgångs- och ankomsttiden passade."),
    "Ease of Online booking": ("Onlinebokning", "Betyg på tjänster",
                               "Betyg på hur enkelt det var att boka biljetten online."),
    "Gate location": ("Gatens läge", "Betyg på tjänster",
                      "Betyg på hur bekvämt gaten låg på flygplatsen."),
    "Food and drink": ("Mat och dryck", "Betyg på tjänster", "Betyg på mat och dryck ombord."),
    "Online boarding": ("Online boarding", "Betyg på tjänster",
                        "Betyg på incheckning och boardingkort online."),
    "Seat comfort": ("Sittkomfort", "Betyg på tjänster", "Betyg på hur bekväm stolen var."),
    "Inflight entertainment": ("Underhållning ombord", "Betyg på tjänster",
                               "Betyg på underhållning ombord, t.ex. filmer, musik och skärmar."),
    "On-board service": ("Service ombord (personal)", "Betyg på tjänster",
                         "Betyg på kabinpersonalens service ombord."),
    "Leg room service": ("Benutrymme", "Betyg på tjänster", "Betyg på utrymmet för benen."),
    "Baggage handling": ("Bagagehantering", "Betyg på tjänster",
                         "Betyg på hur bagaget hanterades."),
    "Checkin service": ("Incheckning på flygplatsen", "Betyg på tjänster",
                        "Betyg på incheckningsservicen på flygplatsen."),
    "Inflight service": ("Service under flygningen", "Betyg på tjänster",
                         "Betyg på den allmänna servicen under flygningen."),
    "Cleanliness": ("Renlighet", "Betyg på tjänster", "Betyg på hur rent flygplanet var."),
}
RATING_NOTE = "Skala 0–5: 1 = sämst, 5 = bäst, 0 = ej besvarad / ej aktuell."

def sv(var):
    """Svenskt namn för en variabel."""
    return VARIABLES.get(var, (var, "", ""))[0]

def explain(var):
    name, group, text = VARIABLES.get(var, (var, "", ""))
    return f"{text} {RATING_NOTE}" if group == "Betyg på tjänster" else text

# --- ladda det notebooken sparade ---
@st.cache_data
def load_json(name):
    return json.loads((MODEL_DIR / name).read_text(encoding="utf-8"))

@st.cache_resource
def load_model(fname):
    return joblib.load(MODEL_DIR / fname)

# notebooken måste ha körts först
if not (MODEL_DIR / "meta.json").exists():
    st.error("Hittar inte mappen `models/`. Kör notebooken `airline_satisfaction_analys.ipynb` "
             "från början till slut först – den tränar och sparar modellerna.")
    st.stop()

meta = load_json("meta.json")
results = load_json("results.json")
eda = load_json("eda.json")
imp = pd.read_csv(MODEL_DIR / "feature_importance.csv")
cv_df = pd.DataFrame(results["cv"])
test_df = pd.DataFrame(results["test"])
BEST = meta["best_model"]
best_row = test_df.set_index("modell").loc[BEST]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
METRIC_HELP = {
    "accuracy": "Andel rätt gissningar totalt.",
    "precision": "Av dem modellen kallar 'nöjd' – hur många är verkligen nöjda?",
    "recall": "Av alla som verkligen är nöjda – hur många hittar modellen?",
    "f1": "En balans mellan precision och recall.",
    "roc_auc": "Hur bra modellen rangordnar nöjda före missnöjda. 0,5 = slump, 1,0 = perfekt.",
}

imp["svenska"] = imp["variabel"].map(sv)
imp["grupp"] = imp["variabel"].map(lambda v: VARIABLES.get(v, ("", "", ""))[1])
imp["förklaring"] = imp["variabel"].map(explain)
imp["rang"] = range(1, len(imp) + 1)

# --- navigering ---
PAGES = ["Start", "Data", "Variabler", "Modelljämförelse", "Utvärdering",
         "Variabelbetydelse", "Testa en passagerare", "Slutsatser"]


def plane_svg(size=28, color=GOLD, rotate=0):
    """Flygplansikon som svg, rotate=90 -> pekar åt höger."""
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'style="transform: rotate({rotate}deg)"><path fill="{color}" d="M21 16v-2l-8-5V3.5a1.5 '
            '1.5 0 0 0-3 0V9l-8 5v2l8-2.5V19l-2 1.5V22l3.5-1 3.5 1v-1.5L13 19v-5.5z"/></svg>')

# flygplatskoder för sidorna (för flygtemat)
CODES = ["STA", "DAT", "VAR", "MOD", "UTV", "BET", "TST", "SLU"]

def route_html(current):
    """Flygrutten under rubriken, varje hållplats är en länk."""
    parts = []
    for i, code in enumerate(CODES):
        if i == current:
            marker = plane_svg(24, GOLD, 90)
        else:
            marker = f'<div class="dot{" done" if i < current else ""}"></div>'
        cls = "code now" if i == current else "code"
        parts.append(f'<a class="stop" href="?p={code}" target="_self" title="{PAGES[i]}">'
                     f'{marker}<div class="{cls}">{code}</div></a>')
        if i < len(CODES) - 1:
            parts.append(f'<div class="leg{" done" if i < current else ""}"></div>')
    return f'<div class="route">{"".join(parts)}</div>'

# sidan styrs via ?p=KOD i url:en så att länkarna i resplanen fungerar
code_now = st.query_params.get("p", "STA")
if code_now not in CODES:
    code_now = "STA"
page = PAGES[CODES.index(code_now)]
step = PAGES.index(page)

def go_to(page):
    st.query_params["p"] = CODES[PAGES.index(page)]

def resplan_html(current):
    """Resplanen i sidomenyn (samma länkar fast lodrätt)."""
    items = []
    for i, (code, name) in enumerate(zip(CODES, PAGES)):
        if i == current:
            mark = plane_svg(22, GOLD, 180)  # pekar nedåt
        else:
            mark = f'<span class="rp-dot{" done" if i < current else ""}"></span>'
        cls = "rp-item now" if i == current else "rp-item"
        items.append(f'<a class="{cls}" href="?p={code}" target="_self">'
                     f'<span class="rp-mark">{mark}</span><span class="rp-code">{code}</span>{name}</a>')
    return f'<div class="rp">{"".join(items)}</div>'

with st.sidebar:
    st.markdown(f'<div class="brand-row">{plane_svg(40, GOLD, 45)}'
                '<div class="brand">Passenger<br>Insights</div></div>'
                '<div class="brand-sub">Nöjdhetsanalys · Maskininlärning</div>', unsafe_allow_html=True)
    st.markdown('<hr class="gold-rule">', unsafe_allow_html=True)
    st.caption("RESPLAN")
    st.markdown(resplan_html(step), unsafe_allow_html=True)
    st.divider()
    st.caption("Bästa modell")
    st.markdown(f"**{BEST}**")
    st.markdown(f"Accuracy **{best_row['accuracy']:.1%}** · AUC **{best_row['roc_auc']:.3f}**")
    st.divider()
    st.caption("Kaggle: Airline Passenger Satisfaction · "
               f"{meta['n_train'] + meta['n_test']:,} passagerare".replace(",", " "))


def header(title, intro):
    st.markdown(f'<div class="eyebrow">Flight PI-26 · Gate {step + 1:02d} av {len(PAGES):02d}</div>',
                unsafe_allow_html=True)
    st.title(title)
    st.markdown(route_html(step), unsafe_allow_html=True)
    st.markdown(intro)
    st.write("")

def footer():
    st.divider()
    left, _, right = st.columns([1.2, 1, 1.4])
    if step > 0:
        left.button(f"‹  Tillbaka: {PAGES[step - 1]}", on_click=go_to, args=(PAGES[step - 1],),
                    use_container_width=True)
    if step < len(PAGES) - 1:
        right.button(f"Nästa destination: {PAGES[step + 1]}  ›", on_click=go_to, args=(PAGES[step + 1],),
                     type="primary", use_container_width=True)

# --- Start ---
if page == "Start":
    header("Flygpassagerarnas nöjdhet",
           "Kan vi förutsäga om en flygpassagerare blir **nöjd** eller **neutral/missnöjd** – "
           "och vad är det som avgör det? Appen visar svaret steg för steg.")

    # boardingkortet
    n_pass = f"{meta['n_train'] + meta['n_test']:,}".replace(",", " ")
    st.markdown(f"""
<div class="bp">
  <div class="bp-main">
    <div class="bp-top"><div class="bp-title">Boarding Pass · Passenger Insights</div>{plane_svg(26, GOLD, 90)}</div>
    <div class="bp-route">
      <div class="bp-city">DATA<small>Enkätsvar</small></div>
      <div class="bp-path"><span></span>{plane_svg(26, GOLD, 90)}<span></span></div>
      <div class="bp-city">INSIKT<small>Vad gör passagerare nöjda?</small></div>
    </div>
    <div class="bp-grid">
      <div class="bp-field"><div class="k">Passagerare</div><div class="v">{n_pass}</div></div>
      <div class="bp-field"><div class="k">Klass</div><div class="v">{BEST}</div></div>
      <div class="bp-field"><div class="k">Flight</div><div class="v">PI-26</div></div>
      <div class="bp-field"><div class="k">Gate</div><div class="v">01 av 08</div></div>
    </div>
  </div>
  <div class="bp-stub">
    <div>
      <div class="bp-field"><div class="k">Träffsäkerhet</div>
        <div class="v bp-big" style="color:{GOLD}">{best_row['accuracy']:.1%}</div></div>
      <div class="bp-field" style="margin-top:.6rem"><div class="k">Datakälla</div><div class="v">Kaggle</div></div>
    </div>
    <div class="barcode"></div>
  </div>
</div>""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Passagerare", f"{meta['n_train'] + meta['n_test']:,}".replace(",", " "))
    c2.metric("Andel nöjda", f"{meta['class_balance']:.0%}")
    c3.metric("Träffsäkerhet", f"{best_row['accuracy']:.1%}", help=METRIC_HELP["accuracy"])
    c4.metric("Variabler", len(meta["feature_order"]))

    st.subheader("Det viktigaste i korthet")
    top = imp.head(3)
    k1, k2, k3 = st.columns(3)
    with k1.container(border=True):
        st.markdown("#### Bästa modell")
        st.markdown(f"**{BEST}** gissar rätt för **{best_row['accuracy']:.1%}** av passagerarna "
                    "i testdatan, som den aldrig sett tidigare.")
    with k2.container(border=True):
        st.markdown("#### Viktigaste faktorer")
        for _, r in top.iterrows():
            st.markdown(f"{r['rang']}. **{r['svenska']}**")
    with k3.container(border=True):
        st.markdown("#### Minst nöjda grupper")
        st.markdown("Privatresenärer, passagerare i **Eco/Eco Plus** och kunder som inte är lojala.")

    st.subheader("Så går du igenom appen")
    guide = pd.DataFrame({
        "Sida": PAGES[1:],
        "Vad du får se": [
            "Vilka grupper är mest och minst nöjda, och vilka tjänster skiljer mest?",
            "Förklaring av alla 22 variabler i datan.",
            "Hur bra sju olika modeller är jämfört med varandra.",
            "Detaljer om rätt och fel för varje modell.",
            "Vilka variabler modellen förlitar sig mest på – med förklaringar.",
            "Fyll i en påhittad passagerare och se modellens gissning.",
            "Svar på frågeställningen och rekommendationer till flygbolaget.",
        ],
    })
    st.dataframe(guide, hide_index=True, use_container_width=True)
    footer()

# --- Data ---
elif page == "Data":
    header("Vad säger datan?",
           "Innan vi bygger modeller tittar vi på datan med egna ögon: vilka grupper är nöjda "
           "och vilka tjänster skiljer nöjda från missnöjda?")

    rows = [{"Variabel": sv(cat), "Grupp": grp, "Andel nöjda": val}
            for cat, vals in eda["satisfaction_by_cat"].items() for grp, val in vals.items()]
    groups = pd.DataFrame(rows).sort_values("Andel nöjda")

    st.subheader("Andel nöjda per grupp")
    st.caption("Hur stor andel av passagerarna i varje grupp som var nöjda. Rosa = under genomsnittet, guld = över. Prickad linje = genomsnittet.")
    avg = meta["class_balance"]
    # 2x2, annars blir texten för trång
    grid = st.columns(2) + st.columns(2)
    for col, (cat, vals) in zip(grid, eda["satisfaction_by_cat"].items()):
        d = pd.DataFrame({"grupp": list(vals.keys()), "andel nöjda": list(vals.values())})
        d["färg"] = d["andel nöjda"].map(lambda v: "under" if v < avg else "över")
        fig = px.bar(d, x="grupp", y="andel nöjda", title=sv(cat), range_y=[0, 1], text_auto=".0%",
                     color="färg", color_discrete_map={"under": ROSE, "över": GOLD})
        fig.add_hline(y=avg, line_dash="dot", line_color="gray")
        fig.update_traces(textposition="outside", textfont_size=13)
        fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
        fig.update_layout(height=360, margin=dict(t=50, b=10), xaxis_title=None,
                          yaxis_title=None, showlegend=False, bargap=0.45)
        col.plotly_chart(fig, use_container_width=True, theme=None)

    with st.container(border=True):
        st.markdown("#### De tre minst nöjda grupperna")
        for _, r in groups.head(3).iterrows():
            st.markdown(f"- **{r['Variabel']}: {r['Grupp']}** – bara {r['Andel nöjda']:.0%} är nöjda")

    st.subheader("Vilka tjänster skiljer nöjda från missnöjda?")
    st.caption("Skillnad i medelbetyg mellan nöjda och missnöjda. Lång stapel = tjänsten hänger "
               "starkt ihop med nöjdhet.")
    d = pd.DataFrame({"variabel": list(eda["rating_diff"].keys()),
                      "skillnad": list(eda["rating_diff"].values())})
    d["tjänst"] = d["variabel"].map(sv)
    d["förklaring"] = d["variabel"].map(explain)
    d = d.sort_values("skillnad")
    fig = px.bar(d, x="skillnad", y="tjänst", orientation="h", hover_data={"förklaring": True},
                 color_discrete_sequence=[STEEL])
    fig.update_layout(height=480, yaxis_title=None, xaxis_title="skillnad i betygspoäng")
    st.plotly_chart(fig, use_container_width=True, theme=None)
    footer()

# --- Variabler ---
elif page == "Variabler":
    header("Vad betyder variablerna?",
           f"Modellen använder **{len(meta['feature_order'])} variabler** om varje passagerare. "
           "De delas in i tre grupper. " + RATING_NOTE)

    search = st.text_input("Sök variabel", placeholder="t.ex. wifi, försening, klass")

    group_names = ["Om passageraren", "Om resan", "Betyg på tjänster"]
    tabs = st.tabs([f"{g} ({sum(v[1] == g for v in VARIABLES.values())})" for g in group_names])
    for tab, g in zip(tabs, group_names):
        with tab:
            rows = [{"Variabel i datan": var, "Svenska": name, "Förklaring": text,
                     "Rang i betydelse": int(imp.set_index("variabel").loc[var, "rang"])}
                    for var, (name, grp, text) in VARIABLES.items() if grp == g]
            d = pd.DataFrame(rows)
            if search:
                mask = d.astype(str).apply(lambda c: c.str.contains(search, case=False)).any(axis=1)
                d = d[mask]
            st.dataframe(d, hide_index=True, use_container_width=True,
                         column_config={"Förklaring": st.column_config.TextColumn(width="large"),
                                        "Rang i betydelse": st.column_config.NumberColumn(
                                            help="1 = viktigast för modellen (se sidan Variabelbetydelse)")})
    footer()

# --- Modelljämförelse ---
elif page == "Modelljämförelse":
    header("Vilken modell är bäst?",
           "Vi har jämfört sju olika metoder (plus en baslinje som alltid gissar 'inte nöjd'). "
           "Guldfärgad stapel = bästa modellen.")

    a, b = st.columns(2)
    source = a.radio("Resultat från", ["Testdata", "Korsvalidering (träningsdata)"], horizontal=True,
                     help="Testdata = det slutliga provet på data modellerna aldrig sett.")
    metric = b.selectbox("Mått", METRICS, index=METRICS.index("accuracy"),
                         format_func=lambda m: f"{m} – {METRIC_HELP[m]}")
    df = test_df if source == "Testdata" else cv_df

    d = df.sort_values(metric)
    fig = px.bar(d, x=metric, y="modell", orientation="h", text_auto=".3f",
                 color=d["modell"].eq(BEST).map({True: "bästa", False: "övriga"}),
                 color_discrete_map={"bästa": GOLD, "övriga": SLATE})
    fig.update_yaxes(categoryorder="array", categoryarray=d["modell"].tolist())
    # zooma in x-axeln, annars ser alla staplar lika långa ut
    lo = max(0, d[metric][d["modell"] != "Baslinje (Dummy)"].min() - 0.05)
    fig.update_yaxes(ticksuffix="   ")
    fig.update_layout(height=440, showlegend=False, yaxis_title=None, xaxis_range=[lo, 1])
    st.plotly_chart(fig, use_container_width=True, theme=None)

    st.markdown("**Tolkning:** Modeller som bygger många beslutsträd (LightGBM, XGBoost, "
            "HistGradientBoosting, Random Forest) är bäst med ca 96 % rätt. Logistisk regression "
            "är klart sämre (ca 87 %), vilket visar att sambanden inte är enkla raka linjer.")

    with st.expander("Alla siffror i en tabell"):
        show_cols = ["modell"] + METRICS + (["tid_s"] if "tid_s" in df else [])
        st.dataframe(df[show_cols].style.format({m: "{:.4f}" for m in METRICS} | {"tid_s": "{:.1f}"}),
                     use_container_width=True, hide_index=True)

    with st.expander("Prestanda mot träningstid"):
        st.caption("Uppe till vänster = bra och snabb.")
        d = cv_df[cv_df["modell"] != "Baslinje (Dummy)"]
        fig = px.scatter(d, x="tid_s", y="roc_auc", text="modell", log_x=True, color="modell")
        fig.update_traces(marker_size=14)
        fig.update_layout(showlegend=False)
        fig.update_traces(textposition="top center")
        fig.update_layout(xaxis_title="tid för 5-faldig korsvalidering (sekunder, log-skala)",
                          yaxis_title="ROC AUC")
        st.plotly_chart(fig, use_container_width=True, theme=None)

    with st.expander("Bästa inställningar för LightGBM"):
        st.json(results["best_params"])

    with st.expander("Vad betyder modellernas namn?"):
        st.markdown("""
- **Logistisk regression** – ger varje variabel en vikt och summerar, som en poängräkning.
- **KNN** – letar upp de mest lika passagerarna och låter dem "rösta".
- **Beslutsträd** – en serie ja/nej-frågor ("Wifi-betyg över 3? Affärsresa?").
- **Random Forest** – hundratals beslutsträd som röstar tillsammans.
- **HistGradientBoosting / XGBoost / LightGBM** – träd som byggs ett i taget, där varje nytt
  träd rättar de tidigare trädens misstag.
- **Baslinje (Dummy)** – gissar alltid "inte nöjd". Alla riktiga modeller måste slå den.
""")
    footer()

# --- Utvärdering ---
elif page == "Utvärdering":
    header("Hur ofta gissar modellen rätt och fel?",
           "Här ser du detaljerna för en modell i taget, mätt på testdatan.")

    model_names = list(results["confusion"].keys())
    cm_model = st.selectbox("Välj modell", model_names, index=model_names.index(BEST))
    row = test_df.set_index("modell").loc[cm_model]

    cols = st.columns(len(METRICS))
    for col, m in zip(cols, METRICS):
        col.metric(m, f"{row[m]:.3f}", help=METRIC_HELP[m])

    left, right = st.columns(2)
    with left:
        st.subheader("Förväxlingsmatris")
        st.caption("Diagonalen (övre vänster och nedre höger) = rätt gissningar. Övriga rutor = fel.")
        labels = ["neutral/missnöjd", "nöjd"]
        cm = results["confusion"][cm_model]
        fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale=[NAVY_LIGHT, STEEL, GOLD],
                        labels=dict(x="Modellens gissning", y="Verkligt svar"))
        fig.update_layout(height=380, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True, theme=None)
        total = sum(map(sum, cm))
        st.markdown(f"Av **{total:,}** testpassagerare gissade modellen fel på "
                    f"**{cm[0][1] + cm[1][0]:,}** ({(cm[0][1] + cm[1][0]) / total:.1%}).".replace(",", " "))
    with right:
        st.subheader("ROC-kurva")
        st.caption("Ju närmare övre vänstra hörnet, desto bättre. Streckad linje = slumpen.")
        compare = st.multiselect("Jämför med", [m for m in model_names if m != cm_model],
                                 default=["Logistisk regression"] if cm_model != "Logistisk regression" else [])
        fig = go.Figure()
        for name in [cm_model] + compare:
            r = results["roc"][name]
            auc = test_df.set_index("modell").loc[name, "roc_auc"]
            fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], mode="lines", name=f"{name} ({auc:.3f})"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                 line=dict(dash="dash", color="gray"), showlegend=False))
        fig.update_layout(height=380, xaxis_title="Falsk positiv-andel", yaxis_title="Sann positiv-andel",
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, use_container_width=True, theme=None)
    footer()

# --- Variabelbetydelse ---
elif page == "Variabelbetydelse":
    header("Vad påverkar nöjdheten mest?",
           f"Vi blandar om värdena i en variabel i taget och mäter hur mycket sämre modellen "
           f"(**{BEST}**) blir. Blir den mycket sämre är variabeln viktig.")

    n = st.slider("Antal variabler att visa", 5, len(imp), 10)

    d = imp.head(n).iloc[::-1]
    fig = px.bar(d, x="betydelse", y="svenska", orientation="h", error_x="std",
                 hover_data={"variabel": True, "förklaring": True, "svenska": False},
                 color="grupp", color_discrete_map={"Om passageraren": STEEL, "Om resan": CHAMPAGNE,
                                                    "Betyg på tjänster": GOLD})
    # håll ordningen, plotly sorterar annars per färggrupp
    fig.update_yaxes(categoryorder="array", categoryarray=d["svenska"].tolist(), ticksuffix="   ")
    fig.update_layout(height=34 * n + 150, yaxis_title=None, xaxis_title="minskning i ROC AUC",
                      legend=dict(title=None, orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True, theme=None)
    st.caption("Håll musen över en stapel för att se förklaringen.")

    st.subheader("Alla variabler med förklaring")
    table = imp[["rang", "svenska", "variabel", "grupp", "förklaring", "betydelse"]].rename(columns={
        "rang": "Rang", "svenska": "Variabel", "variabel": "Namn i datan", "grupp": "Grupp",
        "förklaring": "Förklaring", "betydelse": "Betydelse"})
    st.dataframe(table, hide_index=True, use_container_width=True, height=420,
                 column_config={
                     "Förklaring": st.column_config.TextColumn(width="large"),
                     "Betydelse": st.column_config.ProgressColumn(
                         format="%.4f", min_value=0, max_value=float(imp["betydelse"].max()),
                         help="Minskning i ROC AUC när variabeln blandas om"),
                 })

    with st.container(border=True):
        st.markdown("""
**Så läser du resultatet**
- **Wifi ombord** och **resetyp** är överlägset viktigast. Efter de första nio variablerna
  tillför varje ny variabel mycket lite.
- Ett lågt värde betyder inte alltid att faktorn är oviktig för passagerarna.
  *Avgångsförsening* får lågt värde delvis för att den nästan exakt följer *ankomstförseningen*,
  så modellen får samma information från den.
- Resultatet visar vad **modellen** använder för att gissa – inte vad som **orsakar** nöjdhet.
""")
    footer()

# --- Testa en passagerare ---
elif page == "Testa en passagerare":
    header("Testa en passagerare",
           "Fyll i uppgifter om en påhittad passagerare och tryck på knappen. "
           "Håll musen över frågetecknet vid varje fält för att se vad det betyder.")

    model_name = st.selectbox("Modell", list(meta["model_files"].keys()),
                              help="Den första i listan är den bästa modellen.")
    model = load_model(meta["model_files"][model_name])
    cats, r = meta["categories"], meta["ranges"]

    # form -> inget körs förrän man trycker på knappen
    with st.form("passagerare"):
        st.markdown("##### 1. Om passageraren och resan")
        a, b, c, d_ = st.columns(4)
        gender = a.selectbox(sv("Gender"), cats["Gender"], help=explain("Gender"))
        ctype = b.selectbox(sv("Customer Type"), cats["Customer Type"], help=explain("Customer Type"))
        ttype = c.selectbox(sv("Type of Travel"), cats["Type of Travel"], help=explain("Type of Travel"))
        klass = d_.selectbox(sv("Class"), cats["Class"], help=explain("Class"))

        a, b, c, d_ = st.columns(4)
        age = a.number_input(sv("Age"), int(r["Age"][0]), int(r["Age"][1]), int(r["Age"][2]),
                             help=explain("Age"))
        dist = b.number_input(sv("Flight Distance"), int(r["Flight Distance"][0]),
                              int(r["Flight Distance"][1]), int(r["Flight Distance"][2]),
                              help=explain("Flight Distance"))
        dep = c.number_input(sv("Departure Delay in Minutes"), 0,
                             int(r["Departure Delay in Minutes"][1]), 0,
                             help=explain("Departure Delay in Minutes"))
        arr = d_.number_input(sv("Arrival Delay in Minutes"), 0,
                              int(r["Arrival Delay in Minutes"][1]), 0,
                              help=explain("Arrival Delay in Minutes"))

        st.markdown("##### 2. Passagerarens betyg på tjänsterna")
        st.caption(RATING_NOTE)
        ratings = {}
        rc = st.columns(4)
        for i, col in enumerate(meta["rating_cols"]):
            ratings[col] = rc[i % 4].slider(sv(col), 0, 5, 3, help=explain(col))
        submitted = st.form_submit_button("Förutsäg nöjdhet", type="primary", use_container_width=True)

    if submitted:
        row = {"Gender": gender, "Customer Type": ctype, "Age": age, "Type of Travel": ttype,
               "Class": klass, "Flight Distance": dist, **ratings,
               "Departure Delay in Minutes": dep, "Arrival Delay in Minutes": float(arr)}
        X = pd.DataFrame([row])[meta["feature_order"]]  # samma ordning som vid träningen
        p = float(model.predict_proba(X)[0, 1])

        verdict = "Nöjd" if p >= 0.5 else "Neutral eller missnöjd"
        text = (f"{model_name} bedömer att passageraren blir <b>nöjd</b>." if p >= 0.5 else
                f"{model_name} bedömer att passageraren <b>inte</b> blir nöjd.")
        color = GOLD if p >= 0.5 else ROSE
        # resultatet som ett boardingkort
        st.markdown(f"""
<div class="bp" style="border-color:{color}">
  <div class="bp-main">
    <div class="bp-top"><div class="bp-title">Modellens bedömning</div>{plane_svg(26, color, 90)}</div>
    <div class="bp-big" style="color:{color}">{verdict}</div>
    <div style="margin:.5rem 0 1rem 0">{text}</div>
    <div class="bp-grid">
      <div class="bp-field"><div class="k">Resetyp</div><div class="v">{ttype}</div></div>
      <div class="bp-field"><div class="k">Klass</div><div class="v">{klass}</div></div>
      <div class="bp-field"><div class="k">Kundtyp</div><div class="v">{ctype}</div></div>
      <div class="bp-field"><div class="k">Flygavstånd</div><div class="v">{dist} miles</div></div>
    </div>
  </div>
  <div class="bp-stub">
    <div class="bp-field"><div class="k">Sannolikhet nöjd</div>
      <div class="v bp-big" style="color:{color}">{p:.0%}</div></div>
    <div class="barcode"></div>
  </div>
</div>""", unsafe_allow_html=True)
        st.write("")
        st.progress(p)
        st.caption("Tips: ändra wifi-betyget eller resetypen och tryck igen – de påverkar mest.")
    footer()

# --- Slutsatser ---
elif page == "Slutsatser":
    header("Slutsatser och rekommendationer",
           "Svaren på projektets frågor och vad flygbolaget kan göra med resultatet.")

    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown(f"""
#### 1. Kan vi förutsäga nöjdhet?
**Ja.** {BEST} gissar rätt för **{best_row['accuracy']:.1%}** av passagerarna i testdatan.
Resultatet på testdatan och i korsvalideringen är nästan identiskt, så modellen har inte
"lärt sig utantill".
""")
    with c2.container(border=True):
        top5 = ", ".join(f"**{s}**" for s in imp["svenska"].head(5))
        st.markdown(f"""
#### 2. Vad skiljer nöjda från missnöjda?
De fem viktigaste faktorerna är {top5}.
""")
    c3, c4 = st.columns(2)
    with c3.container(border=True):
        st.markdown("""
#### 3. Vilka grupper är minst nöjda?
- **Privatresenärer** (jämfört med affärsresenärer)
- Passagerare i **Eco** och **Eco Plus**
- Kunder som **inte är lojala**
""")
    with c4.container(border=True):
        st.markdown("""
#### 4. Vad bör bolaget prioritera?
1. **Förbättra wifi ombord** – den enskilt viktigaste faktorn.
2. **Gör online boarding smidigare.**
3. **Satsa på privatresenärer i ekonomiklass** – den största missnöjda gruppen.
4. Se över **bagagehantering, incheckning och sittkomfort**.
""")

    with st.expander("Begränsningar"):
        st.markdown("""
- Datan kommer från en enkät; vi vet inte hur urvalet gjorts eller vilket flygbolag det gäller.
- Betyget 0 (ej besvarat) behandlas som ett vanligt värde.
- Variabelbetydelsen visar vad modellen använder, inte orsakssamband.
- "Neutral" och "missnöjd" är ihopslagna, så modellen kan inte skilja dem åt.
""")
    footer()
