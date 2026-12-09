"""
Bioinformatics II - Lab 2: Pairwise Sequence Alignment
Student: Tan Hui Shan
Institution: Universiti Teknologi Malaysia (UTM)

This is the all-in-one standalone script for Lab 2.
Everything needed to run the application (styling, dynamic programming algorithms,
traceback logic, and interactive Streamlit UI) is contained directly in this file.

Run with:
    streamlit run lab2.py
"""

import html
from dataclasses import dataclass, field
import pandas as pd
import streamlit as st

# =============================================================================
# 1. PAGE CONFIGURATION
# Purpose: Configures the browser tab metadata (page title, favicon, wide layout).
# =============================================================================
# (Invoked when run standalone; guarded so it does not conflict when imported by app.py)


# =============================================================================
# 2. CUSTOM THEME & CSS STYLING
# Purpose: Injects custom CSS for the dark biotech aesthetic, glowing borders,
#          custom buttons, responsive DP matrix grid, and pure-CSS hover tooltips.
# =============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

/* ---------- chrome ------------------------------------------------------ */
#MainMenu, header[data-testid="stHeader"], footer {visibility: hidden; height: 0;}
.stDeployButton {display: none;}
section[data-testid="stSidebar"] {display: none !important;}
.block-container {padding-top: 2.4rem !important; padding-bottom: 3rem !important; max-width: 1500px;}

/* ---------- canvas ------------------------------------------------------ */
.stApp {
    background: radial-gradient(circle at 12% 8%, #0d1a2e 0%, #070a13 48%, #04060a 100%) !important;
    color: #F8FAFC !important;
    font-family: 'Inter', sans-serif;
}
.stApp::before {
    content: "";
    position: fixed; inset: 0; pointer-events: none; z-index: 0;
    background:
        radial-gradient(420px 420px at 82% 12%, rgba(0, 255, 204, 0.07), transparent 70%),
        radial-gradient(520px 520px at 8% 78%, rgba(56, 189, 248, 0.06), transparent 70%);
    animation: drift 18s ease-in-out infinite alternate;
}
@keyframes drift {
    from {transform: translate3d(0, 0, 0) scale(1);}
    to   {transform: translate3d(-18px, 14px, 0) scale(1.04);}
}
@keyframes floaty {
    0%, 100% {transform: translateY(0);}
    50%      {transform: translateY(-4px);}
}
@keyframes rise {
    from {opacity: 0; transform: translateY(10px);}
    to   {opacity: 1; transform: translateY(0);}
}

/* ---------- brand ------------------------------------------------------- */
.brand-row {display: flex; align-items: center; gap: 16px; margin: 0 0 22px 0; animation: rise .5s ease both;}
.dna-badge {
    width: 48px; height: 48px; border-radius: 14px; flex: 0 0 48px;
    display: grid; place-items: center; font-size: 1.45rem;
    background: linear-gradient(135deg, rgba(0,255,204,.20), rgba(56,189,248,.06));
    border: 1px solid rgba(0,255,204,.42);
    box-shadow: 0 0 26px rgba(0,255,204,.22), inset 0 0 14px rgba(0,255,204,.08);
    animation: floaty 6s ease-in-out infinite;
}
.brand-title {font-size: 1.75rem; font-weight: 800; letter-spacing: -0.6px; color: #FFFFFF; line-height: 1.15;}
.brand-title em {font-style: normal; color: #00FFCC; text-shadow: 0 0 22px rgba(0,255,204,.5);}
.brand-sub {color: #8FA0B8; font-size: 0.72rem; letter-spacing: 0.22em; text-transform: uppercase; margin-top: 2px;}
.brand-right {margin-left: auto; text-align: right; color: #8FA0B8; font-size: 0.78rem; line-height: 1.6;}
.brand-right b {color: #E2E8F0; font-weight: 600;}

/* ---------- top navigation (stateful lab switcher) ---------------------- */
.st-key-lab_nav {
    position: sticky; top: 8px; z-index: 1000;
    width: fit-content; max-width: 100%;
    padding: 5px 6px; border-radius: 999px;
    background: rgba(9, 16, 30, 0.92);
    border: 1px solid rgba(0, 255, 204, 0.32);
    box-shadow: 0 12px 34px rgba(0,0,0,.55), inset 0 0 18px rgba(0,255,204,.05);
    backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
    margin-bottom: 14px;
}
.st-key-lab_nav div[data-testid="stButtonGroup"] div[role="radiogroup"] {
    background: transparent !important; border: none !important;
    padding: 0 !important; gap: 4px;
}
.st-key-lab_nav div[data-testid="stButtonGroup"] button[data-variant="segmented_control"] {
    padding: 9px 22px !important; font-size: 0.9rem !important;
}

/* ---------- typography -------------------------------------------------- */
.biotech-title {
    font-size: 1.9rem; font-weight: 800; color: #FFFFFF !important;
    letter-spacing: -0.5px; margin-bottom: 2px;
    text-shadow: 0 0 18px rgba(0, 255, 204, 0.28);
}
.biotech-subtitle {font-size: 0.95rem; color: #A9B8CC !important; margin-bottom: 22px;}
.section-heading {
    display: flex; align-items: center; gap: 10px;
    color: #00FFCC !important; font-size: 1.12rem; font-weight: 700;
    letter-spacing: 0.04em; margin: 26px 0 14px 0;
    text-shadow: 0 0 10px rgba(0, 255, 204, 0.25);
}
.section-heading::before {
    content: ""; width: 4px; height: 18px; border-radius: 2px;
    background: linear-gradient(180deg, #00FFCC, rgba(0,255,204,0));
    box-shadow: 0 0 12px rgba(0,255,204,.7);
}
.hint {color: #8FA0B8; font-size: .82rem; line-height: 1.55;}
.mono {font-family: 'JetBrains Mono', monospace;}

/* ---------- glass surfaces (Lab 1 record card) --------------------------- */
.glass-card {
    background: linear-gradient(150deg, rgba(15, 26, 44, 0.86), rgba(8, 14, 26, 0.9));
    backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(0, 255, 204, 0.24);
    border-radius: 16px; padding: 22px;
    box-shadow: 0 18px 44px rgba(0, 0, 0, 0.5), inset 0 0 18px rgba(0, 255, 204, 0.035);
    margin-bottom: 20px;
}
.field-label {
    color: #E2E8F0 !important; font-size: 0.72rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.12em; display: block; margin-bottom: 5px;
}

/* ---------- stat cards --------------------------------------------------- */
.stat-card {
    position: relative;
    background: linear-gradient(150deg, rgba(17, 30, 50, 0.9), rgba(9, 16, 30, 0.94));
    border: 1px solid rgba(0, 255, 204, 0.3);
    border-radius: 16px; padding: 20px 18px; height: 100%;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.42), inset 0 0 14px rgba(0, 255, 204, 0.04);
    transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
    animation: rise .5s ease both;
}
.stat-card:hover {
    transform: translateY(-4px);
    border-color: rgba(0, 255, 204, 0.75);
    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.5), 0 0 26px rgba(0, 255, 204, 0.2);
}
.stat-label {
    color: #E2E8F0 !important; font-size: 0.72rem !important; font-weight: 700 !important;
    text-transform: uppercase !important; letter-spacing: 0.12em !important;
    margin-bottom: 8px !important; display: flex; align-items: center; gap: 6px;
}
.stat-value {
    color: #00FFCC !important; font-family: 'JetBrains Mono', monospace !important;
    font-size: 2rem !important; font-weight: 700 !important;
    text-shadow: 0 0 16px rgba(0, 255, 204, 0.4) !important; line-height: 1.15 !important;
}
.stat-value.small {font-size: 1.55rem !important;}
.stat-sub {color: #93A4BB !important; font-size: 0.78rem !important; margin-top: 6px !important;}

/* ---------- hover bubbles ------------------------------------------------ */
.hb {position: relative; display: inline-flex; align-items: center;}
.info-dot {
    display: inline-grid; place-items: center;
    width: 15px; height: 15px; border-radius: 50%;
    border: 1px solid rgba(0, 255, 204, 0.5);
    color: #00FFCC; font-size: 0.6rem; font-weight: 800; font-style: normal;
    font-family: 'Inter', sans-serif; cursor: help; line-height: 1;
    background: rgba(0, 255, 204, 0.08);
    transition: all .18s ease;
}
.hb:hover .info-dot {
    background: #00FFCC; color: #041014;
    box-shadow: 0 0 12px rgba(0, 255, 204, 0.7);
}
.bubble {
    position: absolute; bottom: calc(100% + 12px); left: 50%;
    transform: translate(-50%, 8px) scale(0.98);
    width: max-content; min-width: 150px; max-width: 330px;
    padding: 12px 14px; border-radius: 12px;
    background: linear-gradient(160deg, rgba(13, 24, 40, 0.98), rgba(6, 11, 20, 0.99));
    border: 1px solid rgba(0, 255, 204, 0.45);
    box-shadow: 0 22px 50px rgba(0, 0, 0, 0.7), 0 0 26px rgba(0, 255, 204, 0.14);
    backdrop-filter: blur(18px);
    color: #DCE5F0; font-family: 'Inter', sans-serif;
    font-size: 0.76rem; font-weight: 400; line-height: 1.55;
    letter-spacing: 0; text-transform: none; text-align: left;
    white-space: normal; overflow-wrap: anywhere;
    opacity: 0; visibility: hidden; pointer-events: none;
    transition: opacity .18s ease, transform .18s ease;
    z-index: 9999;
}
.bubble::after {
    content: ""; position: absolute; top: 100%; left: 50%;
    width: 9px; height: 9px; margin-left: -5px; margin-top: -5px;
    background: #08111f; border-right: 1px solid rgba(0, 255, 204, 0.45);
    border-bottom: 1px solid rgba(0, 255, 204, 0.45);
    transform: rotate(45deg);
}
.hb:hover > .bubble {opacity: 1; visibility: visible; transform: translate(-50%, 0) scale(1);}

/* popovers that open downwards */
.bubble.below {bottom: auto; top: calc(100% + 10px); transform: translate(-50%, -8px) scale(0.98);}
.bubble.below::after {
    top: auto; bottom: 100%; margin-top: 0; margin-bottom: -5px;
    border-right: none; border-bottom: none;
    border-left: 1px solid rgba(0, 255, 204, 0.45);
    border-top: 1px solid rgba(0, 255, 204, 0.45);
}
.hb:hover > .bubble.below {transform: translate(-50%, 0) scale(1);}

.bubble.left {left: 0; transform: translate(0, 8px) scale(0.98);}
.bubble.left::after {left: 18px;}
.hb:hover > .bubble.left {transform: translate(0, 0) scale(1);}
.bubble.right {left: auto; right: 0; transform: translate(0, 8px) scale(0.98);}
.bubble.right::after {left: auto; right: 10px; margin-right: 0;}
.hb:hover > .bubble.right {transform: translate(0, 0) scale(1);}
.bubble.below.left, .bubble.below.right {transform: translate(0, -8px) scale(0.98);}
.hb:hover > .bubble.below.left, .hb:hover > .bubble.below.right {transform: translate(0, 0) scale(1);}
.bubble .bt {
    display: block; color: #00FFCC; font-weight: 800; font-size: 0.72rem;
    letter-spacing: 0.1em; text-transform: uppercase; margin-bottom: 6px;
}
.bubble .kv {display: flex; gap: 6px; justify-content: space-between; font-family: 'JetBrains Mono', monospace; font-size: 0.72rem;}
.bubble .kv span:last-child {color: #FFFFFF;}
.bubble .ok {color: #00FFCC; font-weight: 700;}
.bubble .warn {color: #FFC46B; font-weight: 700;}
.bubble .bad {color: #FF7A9C; font-weight: 700;}
.bubble .sep {height: 1px; background: rgba(148, 163, 184, 0.18); margin: 7px 0;}

/* ---------- DP matrix ---------------------------------------------------- */
.dp-legend {display: flex; flex-wrap: wrap; gap: 16px; margin: 4px 0 2px; font-size: .78rem; color: #A9B8CC;}
.dp-legend span {display: inline-flex; align-items: center; gap: 7px;}
.dot {width: 11px; height: 11px; border-radius: 3px; display: inline-block;}
.dp-scroll {overflow: auto; max-width: 100%; padding: 6px 160px 14px 160px; margin: 0 0 4px 0; border-radius: 16px;}
.dp-wrap {overflow: visible; padding: 6px 4px 10px; margin-bottom: 4px;}
table.dp {border-collapse: separate; border-spacing: 4px; margin: 0;}
.dp th {
    color: #93A4BB; font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem; font-weight: 700; padding: 2px 4px;
    text-align: center; min-width: 44px;
}
.dp th.rowhead {text-align: right; padding-right: 8px; color: #C8D5E5;}
.dp th .hdx {display: block; color: #5D7089; font-size: 0.56rem; font-weight: 500;}
.dp th.gaphead {color: #FFC46B;}
.dp td {padding: 0;}
.dp-cell {
    position: relative; display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    width: 46px; height: 46px; border-radius: 9px;
    background: rgba(14, 25, 42, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.16);
    font-family: 'JetBrains Mono', monospace; font-size: 0.82rem;
    color: #DCE5F0; transition: all .15s ease; cursor: default; user-select: none;
}
.dp-cell:hover {
    border-color: #00FFCC; transform: translateY(-2px);
    box-shadow: 0 0 18px rgba(0, 255, 204, 0.35); z-index: 5;
}
.dp-cell.border-cell {background: rgba(9, 16, 28, 0.96); color: #7C8CA4; border-color: rgba(148,163,184,.1);}
.dp-cell.path-cell {
    background: linear-gradient(135deg, rgba(0, 255, 204, 0.24), rgba(0, 150, 130, 0.1));
    border-color: rgba(0, 255, 204, 0.75); color: #FFFFFF;
    box-shadow: 0 0 16px rgba(0, 255, 204, 0.22);
}
.dp-cell.max-cell {
    background: linear-gradient(135deg, rgba(255, 77, 141, 0.3), rgba(0, 255, 204, 0.16));
    border-color: #FF4D8D; box-shadow: 0 0 22px rgba(255, 77, 141, 0.4);
}
.dp-val {font-weight: 700; line-height: 1.1;}
.dp-dir {font-size: 0.55rem; line-height: 1.1; color: rgba(226, 232, 240, 0.72); height: 8px;}
.dp-cell.path-cell .dp-dir {color: #00FFCC;}
.dp-cell .bubble {width: 292px; max-width: 292px; z-index: 9999;}

/* Compact matrix for long sequences (no hover tips, path still coloured) */
.dp-compact .dp-cell {width: 30px; height: 30px; border-radius: 5px; font-size: 0.6rem;}
.dp-compact .dp-dir {font-size: 0.45rem; height: 6px;}
.dp-compact th {min-width: 30px; font-size: 0.58rem; padding: 1px;}
.dp-compact th .hdx {display: none;}

/* ---------- scoring chips ------------------------------------------------ */
.chiprow {display: flex; flex-wrap: wrap; gap: 10px; margin-top: 6px;}
.chip {
    position: relative; align-items: center; gap: 8px;
    background: rgba(9, 16, 30, 0.88);
    border: 1px solid rgba(0, 255, 204, 0.22);
    border-radius: 999px; padding: 7px 14px;
    font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #DCE5F0;
    transition: all .2s ease;
}
.chip:hover {
    border-color: rgba(0, 255, 204, 0.6); transform: translateY(-1px);
    box-shadow: 0 0 18px rgba(0, 255, 204, 0.18);
}
.chip-dot {width: 8px; height: 8px; border-radius: 50%; display: inline-block;}
.chip .bubble {bottom: calc(100% + 11px);}

/* ---------- aligned sequence strip --------------------------------------- */
.align-shell {
    background: rgba(8, 14, 26, 0.82);
    border: 1px solid rgba(0, 255, 204, 0.2);
    border-radius: 14px; padding: 16px 18px 18px; margin-top: 0;
    overflow: visible;
}
.align-strip {
    display: flex; flex-wrap: wrap; row-gap: 8px;
    font-family: 'JetBrains Mono', monospace; font-size: 1.02rem;
    line-height: 1.45; width: 100%;
}
.acol {
    position: relative; display: flex; flex-direction: column;
    align-items: center; width: 1.62em; padding: 3px 0;
    border-radius: 5px; cursor: default;
    transition: background .15s ease, box-shadow .15s ease;
}
.acol:hover {background: rgba(0, 255, 204, 0.14); box-shadow: inset 0 0 0 1px rgba(0, 255, 204, 0.35);}
.acol .r1 {color: #F1F5F9;}
.acol .rm {color: #00FFCC;}
.acol .r2 {color: #7DD3FC;}
.acol.gapcol .r1, .acol.gapcol .r2 {color: #FFC46B;}
.acol.mm .rm {color: #FF7A9C;}
.acol .bubble {width: 258px; max-width: 258px;}

/* ---------- form controls ------------------------------------------------ */
div[data-testid="stTextInput"] label p, div[data-testid="stTextInput"] label {
    color: #FFFFFF !important; font-size: 0.98rem !important;
    font-weight: 700 !important; letter-spacing: 0.04em !important;
}
div[data-baseweb="input"] {
    background-color: rgba(9, 14, 26, 0.92) !important;
    border: 1px solid rgba(0, 255, 204, 0.32) !important;
    border-radius: 8px !important;
    transition: border-color .2s ease, box-shadow .2s ease;
}
div[data-baseweb="input"]:focus-within {
    border-color: #00FFCC !important;
    box-shadow: 0 0 16px rgba(0, 255, 204, 0.4) !important;
}
div[data-baseweb="input"] input {
    color: #FFFFFF !important; font-family: 'JetBrains Mono', monospace !important;
    font-size: 1rem !important; font-weight: 600 !important; letter-spacing: 0.04em;
}

.stButton > button {
    background: linear-gradient(135deg, rgba(0, 255, 204, 0.2), rgba(0, 255, 204, 0.06)) !important;
    color: #00FFCC !important;
    border: 1px solid rgba(0, 255, 204, 0.85) !important;
    border-radius: 9px !important;
    font-weight: 700 !important; font-size: 0.92rem !important;
    letter-spacing: 0.04em !important;
    box-shadow: 0 0 16px rgba(0, 255, 204, 0.18) !important;
    transition: all 0.22s ease-in-out !important;
    padding: 0.5rem 1.1rem !important;
}
.stButton > button:hover {
    background: #00FFCC !important; color: #050811 !important;
    box-shadow: 0 0 28px rgba(0, 255, 204, 0.6) !important;
    transform: translateY(-1px);
}
.stButton > button:focus:not(:active) {
    border-color: #00FFCC !important;
    box-shadow: 0 0 18px rgba(0, 255, 204, 0.35) !important;
}

div[data-testid="stButtonGroup"] div[role="radiogroup"] {
    background: rgba(9, 16, 30, 0.8); border: 1px solid rgba(0, 255, 204, 0.22);
    border-radius: 999px; padding: 4px; gap: 4px; width: fit-content;
}
div[data-testid="stButtonGroup"] button[data-variant="segmented_control"] {
    border-radius: 999px !important; border: none !important;
    color: #A9B8CC !important; background: transparent !important;
    font-weight: 600 !important; transition: all .18s ease;
    padding: 6px 16px !important;
}
div[data-testid="stButtonGroup"] button[data-variant="segmented_control"]:hover {
    color: #FFFFFF !important; background: rgba(0, 255, 204, 0.07) !important;
}
div[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] {
    background: linear-gradient(135deg, rgba(0,255,204,.92), rgba(0,201,167,.92)) !important;
    color: #041014 !important;
    box-shadow: 0 0 18px rgba(0, 255, 204, 0.35);
}
div[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] p {
    color: #041014 !important; font-weight: 800 !important;
}

div[data-testid="stSlider"] [role="slider"] {
    background: #00FFCC !important; border-color: #00FFCC !important;
    box-shadow: 0 0 12px rgba(0, 255, 204, 0.6) !important;
}
div[data-testid="stSlider"] label p {color: #E2E8F0 !important; font-weight: 600 !important;}

div[data-testid="stExpander"] details {
    background: rgba(13, 22, 38, 0.72) !important;
    border: 1px solid rgba(0, 255, 204, 0.22) !important;
    border-radius: 12px !important; margin-bottom: 14px !important;
}
div[data-testid="stExpander"] summary {color: #FFFFFF !important; font-weight: 600 !important;}
div[data-testid="stExpander"] summary:hover {color: #00FFCC !important;}
div[data-testid="stExpander"] p, div[data-testid="stExpander"] li {color: #C8D5E5;}

pre, code, div[data-testid="stExpander"] pre, div[data-testid="stExpander"] code {
    font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
    background-color: #070B14 !important; color: #38BDF8 !important;
    border: 1px solid rgba(56, 189, 248, 0.28) !important;
    border-radius: 8px !important;
    white-space: pre-wrap !important; word-break: break-all !important;
    line-height: 1.65 !important;
}

div[data-testid="stDataFrame"] {border: 1px solid rgba(0,255,204,.18); border-radius: 12px; overflow: hidden;}
div[data-testid="stAlert"] {
    background: rgba(9, 18, 32, 0.9) !important;
    border: 1px solid rgba(0, 255, 204, 0.3) !important;
    color: #E2E8F0 !important; border-radius: 12px !important;
}
div[data-testid="stAlert"] p {color: #E2E8F0 !important;}

hr {border-color: rgba(0, 255, 204, 0.16) !important; margin: 22px 0 !important;}
.legend-note {color: #7F90A8; font-size: .76rem; margin-top: 8px;}

/* ---------- narrow screens ---------------------------------------------- */
@media (max-width: 760px) {
    .block-container {padding-left: 1rem !important; padding-right: 1rem !important;}
    .brand-right {display: none;}
    .brand-title {font-size: 1.35rem;}
    .biotech-title {font-size: 1.55rem;}
    .stat-value {font-size: 1.7rem !important;}
    .dp-cell {width: 40px; height: 40px; font-size: 0.75rem;}
    .dp-cell .bubble, .acol .bubble {width: 220px; max-width: 220px;}
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# =============================================================================
# 3. ALGORITHM CONSTANTS & DATA STRUCTURES
# Purpose: Defines backtrack directions, glyph symbols, mode choices, presets,
#          and the AlignmentResult dataclass that packages all run results.
# =============================================================================
DIAGONAL = "D"
UP = "U"
LEFT = "L"
STOP = "S"     # Local alignment traceback terminates here
BASE = "B"     # Border / origin cells created by initialization
MOVE_ORDER = (DIAGONAL, UP, LEFT)

MOVE_GLYPH = {DIAGONAL: "↖", UP: "↑", LEFT: "←", STOP: "·", BASE: ""}
MOVE_NAME = {
    DIAGONAL: "Diagonal",
    UP: "Up (gap in S2)",
    LEFT: "Left (gap in S1)",
    STOP: "Reset to 0",
    BASE: "Border cell",
}
MODE_LABELS = {
    "Global · Needleman-Wunsch": "global",
    "Local · Smith-Waterman": "local",
}
MAX_CELLS = 2_000_000
MAX_MATRIX_SIDE = 60

PRESETS = [
    ("DNA · GATTACA / GCATGCU", "GATTACA", "GCATGCU"),
    ("DNA · AGTACGCA / TATGC", "AGTACGCA", "TATGC"),
    ("Protein · HEAGAWGHEE / PAWHEAE", "HEAGAWGHEE", "PAWHEAE"),
]


@dataclass
class AlignmentResult:
    """Stores all calculation outputs: score, matrix, traceback path, and derived metrics."""
    mode: str                       # "global" or "local"
    seq1: str
    seq2: str
    match: int
    mismatch: int
    gap: int
    score: int
    matrix: list                    # (n+1) x (m+1) integer DP matrix
    moves: list                     # (n+1) x (m+1) chosen move codes
    candidates: list                # per cell: (diag, up, left) raw candidates
    path: list                      # cells on the optimal path, start -> end
    aligned1: str = ""
    aligned2: str = ""
    start: tuple = (0, 0)
    end: tuple = (0, 0)
    path_set: set = field(default_factory=set)

    @property
    def alignment_length(self):
        """Total alignment columns (including indels)."""
        return len(self.aligned1)

    @property
    def matches(self):
        """Count of identical aligned residue pairs."""
        return sum(1 for x, y in zip(self.aligned1, self.aligned2)
                   if x != "-" and x == y)

    @property
    def mismatches(self):
        """Count of differing aligned residue pairs."""
        return sum(1 for x, y in zip(self.aligned1, self.aligned2)
                   if x != "-" and y != "-" and x != y)

    @property
    def gaps(self):
        """Count of gap columns (indels)."""
        return sum(1 for x, y in zip(self.aligned1, self.aligned2)
                   if x == "-" or y == "-")

    @property
    def identity(self):
        """Percentage of identity: (matches / alignment_length) * 100."""
        if self.alignment_length == 0:
            return 0.0
        return 100.0 * self.matches / self.alignment_length

    def midline(self):
        """Visual midline: '|' for match, ':' for mismatch, ' ' for gap."""
        out = []
        for x, y in zip(self.aligned1, self.aligned2):
            if x == "-" or y == "-":
                out.append(" ")
            elif x == y:
                out.append("|")
            else:
                out.append(":")
        return "".join(out)

    def column_score(self, index):
        """Returns the score contribution of an aligned column."""
        x, y = self.aligned1[index], self.aligned2[index]
        if x == "-" or y == "-":
            return self.gap
        return self.match if x == y else self.mismatch


# =============================================================================
# 4. SEQUENCE CLEANING & VALIDATION
# Purpose: Preprocesses raw user input by removing whitespace and stripping
#          leading FASTA header lines ('>header') if pasted by the user.
# =============================================================================
def clean_sequence(raw):
    """Uppercase a sequence, strip FASTA headers if present, and remove all whitespace."""
    if not raw:
        return ""
    text = str(raw).strip()
    lines = text.splitlines()
    if lines and lines[0].startswith(">"):
        lines = lines[1:]
    return "".join("".join(lines).split()).upper()


# =============================================================================
# 5. CORE DYNAMIC PROGRAMMING ENGINE (FROM SCRATCH)
# Purpose: Needleman-Wunsch (global) and Smith-Waterman (local) alignment engines.
#          Implemented purely in standard Python (no Biopython or C extensions).
# =============================================================================
def align(seq1, seq2, mode="global", match=2, mismatch=-1, gap=-2):
    """
    Computes DP matrix and traceback from scratch.

    Parameters:
        seq1, seq2 : input biological sequences
        mode       : 'global' (Needleman-Wunsch) or 'local' (Smith-Waterman)
        match      : positive reward for matching characters
        mismatch   : penalty for substitutions
        gap        : linear indel penalty
    """
    if mode not in ("global", "local"):
        raise ValueError("mode must be 'global' or 'local'")

    a = clean_sequence(seq1)
    b = clean_sequence(seq2)
    n, m = len(a), len(b)

    # Allocate matrices: (n+1) rows by (m+1) columns
    F = [[0] * (m + 1) for _ in range(n + 1)]
    M = [[""] * (m + 1) for _ in range(n + 1)]
    C = [[(None, None, None)] * (m + 1) for _ in range(n + 1)]

    # Boundary conditions
    if mode == "global":
        for i in range(1, n + 1):
            F[i][0] = i * gap
            M[i][0] = UP
        for j in range(1, m + 1):
            F[0][j] = j * gap
            M[0][j] = LEFT
        M[0][0] = BASE
        best_cell, best_score = (n, m), F[n][m]
    else:
        for j in range(1, m + 1):
            M[0][j] = BASE
        for i in range(1, n + 1):
            M[i][0] = BASE
        M[0][0] = BASE
        best_cell, best_score = (0, 0), 0

    # Fill DP matrix according to recurrence relations
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = match if a[i - 1] == b[j - 1] else mismatch
            diag = F[i - 1][j - 1] + sub
            up = F[i - 1][j] + gap
            left = F[i][j - 1] + gap
            C[i][j] = (diag, up, left)

            if mode == "global":
                best = max(diag, up, left)
                F[i][j] = best
                # Deterministic tie-breaking order: Diagonal -> Up -> Left
                if diag == best:
                    M[i][j] = DIAGONAL
                elif up == best:
                    M[i][j] = UP
                else:
                    M[i][j] = LEFT
            else:
                best = max(0, diag, up, left)
                F[i][j] = best
                if best == 0:
                    M[i][j] = STOP
                elif diag == best:
                    M[i][j] = DIAGONAL
                elif up == best:
                    M[i][j] = UP
                else:
                    M[i][j] = LEFT

            # Track global maximum cell for Smith-Waterman local alignment
            if mode == "local" and F[i][j] > best_score:
                best_cell, best_score = (i, j), F[i][j]

    score = F[best_cell[0]][best_cell[1]]

    # Traceback optimal alignment path
    i, j = best_cell
    path = [(i, j)]
    s1_rev, s2_rev = [], []

    while True:
        move = M[i][j]
        if mode == "global":
            if i == 0 and j == 0:
                break
        else:
            if move in (STOP, BASE) or F[i][j] == 0:
                break

        if move == DIAGONAL:
            s1_rev.append(a[i - 1])
            s2_rev.append(b[j - 1])
            i, j = i - 1, j - 1
        elif move == UP:
            s1_rev.append(a[i - 1])
            s2_rev.append("-")
            i -= 1
        elif move == LEFT:
            s1_rev.append("-")
            s2_rev.append(b[j - 1])
            j -= 1
        else:
            break
        path.append((i, j))

    aligned1 = "".join(reversed(s1_rev))
    aligned2 = "".join(reversed(s2_rev))

    # Fallback for empty/zero alignment cases
    if mode == "global" and n + m > 0 and not aligned1:
        aligned1 = a + "-" * m
        aligned2 = "-" * n + b
        path = [(0, 0)]
        for idx in range(1, n + 1):
            path.append((idx, 0))
        for jdx in range(1, m + 1):
            path.append((n, jdx))

    path.reverse()  # Orient from start to end
    return AlignmentResult(
        mode=mode,
        seq1=a,
        seq2=b,
        match=match,
        mismatch=mismatch,
        gap=gap,
        score=score,
        matrix=F,
        moves=M,
        candidates=C,
        path=path,
        aligned1=aligned1,
        aligned2=aligned2,
        start=path[0] if path else (0, 0),
        end=path[-1] if path else (0, 0),
        path_set=set(path),
    )


# =============================================================================
# 6. HTML GENERATORS FOR INTERACTIVE UI & HOVER BUBBLES
# Purpose: Formats the results into interactive HTML components:
#          - Stat cards (Alignment score, identity %, aligned length, gaps)
#          - Aligned sequence strip with per-column score breakdowns
#          - Full DP Matrix with coordinate, calculation, and move arrows
# =============================================================================
def esc(value):
    """HTML escape helper."""
    return html.escape(str(value))


def _stat_card(label, value, sub, tip_title, tip_body, small=False):
    """Renders a biotech glass card with hover tooltip."""
    value_class = "stat-value small" if small else "stat-value"
    return f"""
    <div class="stat-card">
        <div class="stat-label">{label}
            <span class="hb"><span class="info-dot">i</span>
                <span class="bubble"><span class="bt">{tip_title}</span>{tip_body}</span>
            </span>
        </div>
        <div class="{value_class}">{value}</div>
        <div class="stat-sub">{sub}</div>
    </div>
    """


def _cell_bubble(res, i, j):
    """Constructs detailed hover popup contents for any cell in the DP matrix."""
    a, b, F = res.seq1, res.seq2, res.matrix
    value = F[i][j]
    parts = [f'<span class="bt">Cell ({i}, {j})</span>']
    on_path = (i, j) in res.path_set
    is_end = (i, j) == res.end

    if i == 0 and j == 0:
        parts.append("Origin: both sequences start here, so no bases have been consumed.")
        parts.append('<div class="sep"></div><div class="kv"><span>Value</span><span class="ok">0</span></div>')
        if on_path:
            parts.append('<div class="ok" style="margin-top:6px">✓ on optimal path</div>')
        return "".join(parts)

    if i == 0 or j == 0:
        steps = max(i, j)
        shown = a[i - 1] if i else "–"
        shown_b = b[j - 1] if j else "–"
        parts.append(f'<div class="mono" style="color:#93A4BB;font-size:.71rem">'
                     f'S1[{i}] {esc(shown)} ↔ S2[{j}] {esc(shown_b)}</div>')
        parts.append('<div class="sep"></div>'
                     f'<div class="kv"><span>Gap steps</span><span>{steps} × {res.gap:+d}</span></div>'
                     f'<div class="kv"><span>Value</span><span>{value}</span></div>')
        parts.append("Initialisation: a run of gaps along the border.")
        if on_path:
            parts.append('<div class="ok" style="margin-top:6px">✓ on optimal path</div>')
        return "".join(parts)

    diag_prev, up_prev, left_prev = F[i - 1][j - 1], F[i - 1][j], F[i][j - 1]
    ci, cj = a[i - 1], b[j - 1]
    sub = res.match if ci == cj else res.mismatch
    diag, up, left = diag_prev + sub, up_prev + res.gap, left_prev + res.gap

    sub_label = "match" if ci == cj else "mismatch"
    sub_colour = "ok" if ci == cj else "bad"

    parts.append(f'<div class="mono" style="font-size:.74rem;color:#93A4BB">'
                 f'S1[{i}] {esc(ci)} ↔ S2[{j}] {esc(cj)}</div>')
    parts.append('<div class="sep"></div>')
    parts.append(f'<div class="kv"><span>Diagonal {diag_prev} {sub:+d} ({sub_label})</span><span>{diag}</span></div>')
    parts.append(f'<div class="kv"><span>Up {up_prev} {res.gap:+d} (gap)</span><span>{up}</span></div>')
    parts.append(f'<div class="kv"><span>Left {left_prev} {res.gap:+d} (gap)</span><span>{left}</span></div>')

    move = res.moves[i][j]
    parts.append('<div class="sep"></div>')
    if res.mode == "local" and move == STOP:
        parts.append('<div class="kv"><span>Chosen</span><span class="warn">reset to 0</span></div>'
                     '<div class="warn">No positive predecessor, local alignment restarts here.</div>')
    else:
        parts.append(f'<div class="kv"><span>Chosen: {MOVE_NAME[move]}</span><span class="ok">= {value}</span></div>')
    parts.append(f'<div class="kv"><span>Diagonal pair</span><span class="{sub_colour}">{sub_label}</span></div>')

    if on_path:
        parts.append('<div class="ok" style="margin-top:6px">✓ part of optimal backtrace</div>')
    else:
        parts.append('<div style="margin-top:6px;color:#7F90A8">not on optimal path</div>')
    if is_end:
        parts.append('<div class="ok">◉ alignment end point, score read from here</div>')
    return "".join(parts)


def _base_bubble(k, x, y, status, contribution, pos1, pos2):
    """Constructs hover tooltip for each column in the aligned sequence strip."""
    colour = {"match": "ok", "mismatch": "bad", "gap": "warn"}[status]
    parts = [f'<span class="bt">Aligned column {k + 1}</span>']
    parts.append(f'<div class="mono" style="font-size:.9rem;color:#FFFFFF;margin-bottom:6px">{esc(x)} {esc(y)}</div>')
    parts.append(f'<div class="kv"><span>Position in S1</span><span>{pos1}</span></div>')
    parts.append(f'<div class="kv"><span>Position in S2</span><span>{pos2}</span></div>')
    parts.append(f'<div class="kv"><span>Status</span><span class="{colour}">{status}</span></div>')
    parts.append(f'<div class="kv"><span>Score contribution</span><span>{contribution:+d}</span></div>')
    if status == "gap":
        parts.append('<div style="margin-top:6px;color:#8FA0B8">Indel: residue aligned against a gap.</div>')
    elif status == "match":
        parts.append('<div style="margin-top:6px;color:#8FA0B8">Identical residues at this position.</div>')
    else:
        parts.append('<div style="margin-top:6px;color:#8FA0B8">Substitution: penalized by mismatch score.</div>')
    return "".join(parts)


def _matrix_html(res, compact=False):
    """Renders the complete DP matrix table with headers, values, move arrows, and backtrace."""
    a, b = res.seq1, res.seq2
    n, m = len(a), len(b)

    legend = """
    <div class="dp-legend">
        <span><i class="dot" style="background:rgba(14,25,42,.9);border:1px solid rgba(148,163,184,.35)"></i>computed cell</span>
        <span><i class="dot" style="background:rgba(9,16,28,.96);border:1px solid rgba(148,163,184,.15)"></i>initialised border</span>
        <span><i class="dot" style="background:linear-gradient(135deg,rgba(0,255,204,.55),rgba(0,150,130,.25));border:1px solid rgba(0,255,204,.75)"></i>optimal backtrace path</span>
        <span><i class="dot" style="background:linear-gradient(135deg,rgba(255,77,141,.6),rgba(0,255,204,.25));border:1px solid #FF4D8D"></i>alignment end / max cell</span>
        <span style="color:#93A4BB">arrows point to the predecessor chosen for each cell</span>
    </div>
    """

    head = ['<tr><th class="rowhead"></th>']
    head.append('<th class="gaphead">–<span class="hdx">j=0</span></th>')
    for j, ch in enumerate(b, start=1):
        head.append(f'<th>{esc(ch)}<span class="hdx">j={j}</span></th>')
    head.append('</tr>')

    rows = []
    for i in range(n + 1):
        row = ['<tr>']
        row_label = "–" if i == 0 else esc(a[i - 1])
        row.append(f'<th class="rowhead">{row_label}<span class="hdx">i={i}</span></th>')
        for j in range(m + 1):
            classes = ["dp-cell", "hb"]
            if i == 0 or j == 0:
                classes.append("border-cell")
            if (i, j) in res.path_set:
                classes.append("path-cell")
            if (i, j) == res.end:
                classes.append("max-cell")
            move = res.moves[i][j]
            glyph = MOVE_GLYPH.get(move, "")
            tip_html = ""
            if not compact:
                tip = "bubble below" if i < n else "bubble"
                if j <= 1:
                    tip += " left"
                elif j >= m - 1 and m > 3:
                    tip += " right"
                tip_html = f'<span class="{tip}">{_cell_bubble(res, i, j)}</span>'
            row.append(
                f'<td><div class="{" ".join(classes)}">'
                f'<span class="dp-val">{res.matrix[i][j]}</span>'
                f'<span class="dp-dir">{glyph}</span>'
                f'{tip_html}'
                f'</div></td>'
            )
        row.append('</tr>')
        rows.append("".join(row))

    wrapper = "dp-scroll" if compact else ("dp-wrap" if (m + 2) * 54 <= 980 else "dp-scroll")
    extra = " dp-compact" if compact else ""
    return (legend + f'<div class="{wrapper}{extra}"><table class="dp">'
            + "".join(head) + "".join(rows) + "</table></div>")


def _alignment_html(res):
    """Builds the graphical alignment ribbon showing matches, indels, and substitutions."""
    columns = []
    pos1 = pos2 = 0
    total = res.alignment_length

    for k in range(total):
        x, y = res.aligned1[k], res.aligned2[k]
        if x != "-":
            pos1 += 1
        if y != "-":
            pos2 += 1

        if x == "-" or y == "-":
            status, cls = "gap", "gapcol"
        elif x == y:
            status, cls = "match", "match"
        else:
            status, cls = "mismatch", "mm"

        mid = "|" if status == "match" else (":" if status == "mismatch" else " ")
        contribution = res.column_score(k)

        tip_class = "bubble below"
        if k < 2:
            tip_class += " left"
        elif k >= total - 2 and total > 4:
            tip_class += " right"

        columns.append(
            f'<div class="acol hb {cls}">'
            f'<span class="r1">{esc(x)}</span>'
            f'<span class="rm">{mid}</span>'
            f'<span class="r2">{esc(y)}</span>'
            f'<span class="{tip_class}">{_base_bubble(k, x, y, status, contribution, pos1, pos2)}</span>'
            f'</div>'
        )

    return ('<div class="align-shell">'
            + '<div class="legend-note" style="margin:0 0 12px 0">Hover any column for its index, '
              'pair status and score contribution.</div>'
            + '<div class="align-strip">' + "".join(columns) + '</div>'
            + '</div>')


# =============================================================================
# 7. TRACEBACK DATA TABLE
# Purpose: Formulates a pandas DataFrame detailing each coordinate step taken
#          from start to end of the traceback path, including move & score changes.
# =============================================================================
def _traceback_frame(res):
    rows = []
    cumulative = res.matrix[res.start[0]][res.start[1]]
    for step, ((i1, j1), (i2, j2)) in enumerate(zip(res.path, res.path[1:]), start=1):
        if i2 - i1 == 1 and j2 - j1 == 1:
            move, x, y = "Diagonal", res.seq1[i2 - 1], res.seq2[j2 - 1]
            contribution = res.match if x == y else res.mismatch
            pair = f"{x} ↔ {y}"
        elif i2 - i1 == 1:
            move, pair = "Up", f"{res.seq1[i2 - 1]} ↔ –"
            contribution = res.gap
        else:
            move, pair = "Left", f"– ↔ {res.seq2[j2 - 1]}"
            contribution = res.gap
        cumulative = res.matrix[i2][j2]
        rows.append({
            "Step": step,
            "From": f"({i1}, {j1})",
            "To": f"({i2}, {j2})",
            "Move": move,
            "Pair": pair,
            "Contribution": contribution,
            "Cell score": cumulative,
        })
    return pd.DataFrame(rows)


# =============================================================================
# 8. STREAMLIT APPLICATION VIEW & CONTROLS
# Purpose: Main user interface composing input widgets, preset buttons,
#          algorithm execution, statistical output, expanders, and download options.
# =============================================================================
def render_app(standalone=True):
    if standalone:
        st.markdown(CSS, unsafe_allow_html=True)
        # Brand row
        st.markdown("""
        <div class="brand-row">
            <div class="dna-badge">🧬</div>
            <div>
                <div class="brand-title">Bioinformatics <em>II</em></div>
                <div class="brand-sub">Lab 2 · Sequence analysis workbench</div>
            </div>
            <div class="brand-right">
                <b>Tan Hui Shan</b><br>
                Universiti Teknologi Malaysia
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="biotech-title">Pairwise Sequence Alignment</div>', unsafe_allow_html=True)
    st.markdown('<div class="biotech-subtitle">Lab 2 · Needleman-Wunsch global and Smith-Waterman local alignment, '
                'implemented from scratch in pure Python</div>', unsafe_allow_html=True)

    # Preset / Clear button callback (runs before widget re-instantiation)
    def _apply_preset(p1, p2):
        st.session_state["lab2_seq1"] = p1
        st.session_state["lab2_seq2"] = p2

    # Initialize session state (BLANK by default)
    st.session_state.setdefault("lab2_seq1", "")
    st.session_state.setdefault("lab2_seq2", "")
    st.session_state.setdefault("lab2_mode", list(MODE_LABELS.keys())[0])
    st.session_state.setdefault("lab2_match", 2)
    st.session_state.setdefault("lab2_mismatch", -1)
    st.session_state.setdefault("lab2_gap", -2)

    # Sequence Input Section
    st.markdown('<div class="section-heading">Sequence Input</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        s1_raw = st.text_input(
            "Sequence 1 (DNA / RNA / Protein)",
            key="lab2_seq1",
            placeholder="Type or paste Sequence 1 (e.g. GATTACA)",
        )
    with col2:
        s2_raw = st.text_input(
            "Sequence 2 (DNA / RNA / Protein)",
            key="lab2_seq2",
            placeholder="Type or paste Sequence 2 (e.g. GCATGCU)",
        )

    # Preset Buttons and Clear Button
    st.markdown('<div style="font-size: 0.85rem; color: #8FA0B8; margin-top: 4px; margin-bottom: 6px;">'
                '💡 Quick presets (click to load example pairs, or click Clear to empty):</div>',
                unsafe_allow_html=True)
    pre_cols = st.columns([1, 1, 1, 0.5])
    for idx, (label, p1, p2) in enumerate(PRESETS):
        with pre_cols[idx]:
            st.button(label, key=f"btn_preset_{idx}", on_click=_apply_preset, args=(p1, p2), use_container_width=True)
    with pre_cols[3]:
        st.button("🗑️ Clear", key="btn_clear", on_click=_apply_preset, args=("", ""), use_container_width=True)

    # Scoring Scheme Controls
    st.markdown('<div class="section-heading">Scoring Scheme</div>', unsafe_allow_html=True)

    mode_label = st.segmented_control(
        "Alignment mode",
        options=list(MODE_LABELS.keys()),
        key="lab2_mode",
        label_visibility="collapsed",
    )
    mode = MODE_LABELS.get(mode_label or list(MODE_LABELS.keys())[0], "global")

    c_match, c_mismatch, c_gap = st.columns(3)
    with c_match:
        match = st.slider("Match score", 1, 10, step=1, key="lab2_match")
    with c_mismatch:
        mismatch = st.slider("Mismatch penalty", -10, -1, step=1, key="lab2_mismatch")
    with c_gap:
        gap = st.slider("Gap penalty", -10, -1, step=1, key="lab2_gap")

    st.markdown(f"""
    <div class="chiprow">
        <span class="hb chip"><span class="chip-dot" style="background:#00FFCC"></span>Match {match:+d}
            <span class="bubble left"><span class="bt">Match score</span>
            Reward added when two aligned residues are identical. Higher values favour long
            stretches of exact agreement.</span></span>
        <span class="hb chip"><span class="chip-dot" style="background:#FF7A9C"></span>Mismatch {mismatch:+d}
            <span class="bubble"><span class="bt">Mismatch penalty</span>
            Cost of aligning two different residues. A substitution is still allowed, it simply
            loses score.</span></span>
        <span class="hb chip"><span class="chip-dot" style="background:#FFC46B"></span>Gap {gap:+d}
            <span class="bubble"><span class="bt">Gap penalty</span>
            Cost of an indel column. This implementation uses a linear gap model, so every gap
            column costs {gap:+d} regardless of run length.</span></span>
    </div>
    """, unsafe_allow_html=True)

    # Clean input sequences
    seq1, seq2 = clean_sequence(s1_raw), clean_sequence(s2_raw)

    # Display friendly prompt when inputs are empty
    if not seq1 or not seq2:
        st.info("👆 **Get Started:** Please enter both **Sequence 1** and **Sequence 2** above, "
                "or click one of the example pair buttons above to view the alignment.")
        if standalone:
            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown(
                '<div class="legend-note" style="text-align:center">Streamlit · from-scratch '
                'Needleman-Wunsch and Smith-Waterman engines · Plotly</div>',
                unsafe_allow_html=True,
            )
        return

    # Check cell budget limit to prevent browser freezing
    cells = (len(seq1) + 1) * (len(seq2) + 1)
    if cells > MAX_CELLS:
        st.warning(
            f"This pair needs {cells:,} matrix cells, above the {MAX_CELLS:,} cell budget for the "
            "interactive view. Shorten the sequences and try again."
        )
        return

    # Compute alignment
    res = align(seq1, seq2, mode, match, mismatch, gap)
    algorithm = "Needleman-Wunsch" if mode == "global" else "Smith-Waterman"

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(f'<div class="section-heading">Alignment Result · {algorithm}</div>', unsafe_allow_html=True)

    # Metric Cards
    cards = st.columns(4)
    with cards[0]:
        st.markdown(_stat_card(
            "Alignment Score", f"{res.score:+d}", "sum of every column contribution",
            "How the score is built",
            f"<span class='mono'>({res.matches} × {match:+d}) + "
            f"({res.mismatches} × {mismatch:+d}) + ({res.gaps} × {gap:+d}) = {res.score:+d}</span>",
        ), unsafe_allow_html=True)
    with cards[1]:
        st.markdown(_stat_card(
            "Aligned Length", f"{res.alignment_length}", "columns including gaps",
            "Aligned length",
            "Number of columns in the alignment, gaps included. This is the sequence length after "
            "insertions and deletions are placed.",
        ), unsafe_allow_html=True)
    with cards[2]:
        st.markdown(_stat_card(
            "Identity", f"{res.identity:.1f}%", f"{res.matches} of {res.alignment_length} columns match",
            "Percent identity",
            "<span class='mono'>matches ÷ aligned length × 100</span>. Gap columns count in the "
            "denominator, so indels lower identity.",
        ), unsafe_allow_html=True)
    with cards[3]:
        st.markdown(_stat_card(
            "Gaps &amp; Mismatches", f"{res.gaps} / {res.mismatches}", "gap columns / substitutions",
            "Gaps and mismatches",
            "Gap columns are indels introduced to keep the best alignment. Mismatches are aligned "
            "columns with two different residues.",
        ), unsafe_allow_html=True)

    if mode == "local":
        s1_left, s1_right = res.start[0], len(res.seq1) - res.end[0]
        s2_left, s2_right = res.start[1], len(res.seq2) - res.end[1]
        st.markdown(
            f'<div class="hint" style="margin-top:10px">Local alignment starts at ({res.start[0]}, {res.start[1]}) '
            f'and ends at the highest-scoring cell ({res.end[0]}, {res.end[1]}), restarting wherever a score '
            f'would drop below zero. Outside the alignment: {s1_left} + {s1_right} residues of S1 and '
            f'{s2_left} + {s2_right} residues of S2 are left unaligned.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="hint" style="margin-top:10px">Global alignment consumes both sequences end to end, '
            f'so it always starts at (0, 0) and finishes at ({len(res.seq1)}, {len(res.seq2)}).</div>',
            unsafe_allow_html=True,
        )

    # Graphical Alignment Strip
    st.markdown('<div class="section-heading">Aligned Sequences</div>', unsafe_allow_html=True)
    st.markdown(_alignment_html(res), unsafe_allow_html=True)

    # Dynamic Programming Scoring Matrix
    st.markdown('<div class="section-heading">DP Scoring Matrix &amp; Backtrace Path</div>', unsafe_allow_html=True)
    if len(seq1) <= MAX_MATRIX_SIDE and len(seq2) <= MAX_MATRIX_SIDE:
        st.markdown('<div class="legend-note" style="margin:0 0 10px 0">Hover any cell for its coordinates, '
                    'the three candidate scores and the move taken.</div>', unsafe_allow_html=True)
        st.markdown(_matrix_html(res), unsafe_allow_html=True)
    elif len(seq1) <= 150 and len(seq2) <= 150:
        st.markdown('<div class="legend-note" style="margin:0 0 10px 0">Large input: compact matrix, '
                    'optimal backtrace cells still highlighted.</div>', unsafe_allow_html=True)
        st.markdown(_matrix_html(res, compact=True), unsafe_allow_html=True)
    else:
        st.info("This pair is too large to draw as a grid; download the matrix CSV below for the full values.")

    # Expanders
    with st.expander("Traceback path, step by step", expanded=False):
        df_path = _traceback_frame(res)
        st.dataframe(df_path, use_container_width=True, hide_index=True, height=300)
        st.markdown(
            f'<div class="hint">The path runs from {res.start} to {res.end}: '
            f'{len(df_path)} moves, re-scoring to {res.score:+d}.</div>',
            unsafe_allow_html=True,
        )

    with st.expander("Aligned sequences as text (with midline)",
                     expanded=res.alignment_length <= 120):
        wrapped = []
        for start in range(0, res.alignment_length, 60):
            block = slice(start, start + 60)
            wrapped.append(res.aligned1[block])
            wrapped.append(res.midline()[block])
            wrapped.append(res.aligned2[block])
            wrapped.append("")
        st.code("\n".join(wrapped) if wrapped else "(empty alignment)", language="text")

    with st.expander("How the algorithm works", expanded=False):
        if mode == "global":
            st.markdown("""
**Needleman-Wunsch (global) recurrence**

```
F(0, j) = j * gap            F(i, 0) = i * gap
F(i, j) = max( F(i-1, j-1) + s(a_i, b_j),
               F(i-1, j)   + gap,
               F(i,   j-1) + gap )
```

Traceback runs from `(n, m)` back to `(0, 0)`, following the stored choice for every cell.
Ties resolve diagonal, then up, then left, so results are deterministic.
            """)
        else:
            st.markdown("""
**Smith-Waterman (local) recurrence**

```
F(0, j) = 0                  F(i, 0) = 0
F(i, j) = max( 0,
               F(i-1, j-1) + s(a_i, b_j),
               F(i-1, j)   + gap,
               F(i,   j-1) + gap )
```

Traceback starts at the highest cell in the matrix and stops as soon as it reaches a zero,
so only the best matching region is reported.
            """)
        st.markdown(f"""
Both matrices are `(n+1) x (m+1)` and computed in `O(n · m)` time and space.
This run: `{len(seq1)} × {len(seq2)}` bases, `{cells:,}` cells, no alignment library involved.
        """)

    with st.expander("Download matrix and alignment", expanded=False):
        df_matrix = pd.DataFrame(
            res.matrix,
            index=["–"] + list(res.seq1),
            columns=["–"] + list(res.seq2),
        )
        st.download_button(
            "Download DP matrix (CSV)",
            data=df_matrix.to_csv().encode("utf-8"),
            file_name=f"dp_matrix_{mode}_{len(seq1)}x{len(seq2)}.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download alignment (FASTA)",
            data=(f">seq1\n{res.aligned1}\n>seq2\n{res.aligned2}\n").encode("utf-8"),
            file_name=f"alignment_{mode}.fasta",
            mime="text/plain",
        )

    if standalone:
        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown(
            '<div class="legend-note" style="text-align:center">Streamlit · from-scratch '
            'Needleman-Wunsch and Smith-Waterman engines · Plotly</div>',
            unsafe_allow_html=True,
        )


# =============================================================================
# 9. APPLICATION ENTRY POINT
# Purpose: Main entry function invoked when running `streamlit run lab2.py`.
# =============================================================================
if __name__ == "__main__":
    st.set_page_config(
        page_title="Bioinformatics II · Lab 2",
        page_icon="🧬",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    render_app(standalone=True)
