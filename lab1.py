"""
Bioinformatics II - Lab 1: Retrieval and Basic Analysis of Protein Sequence
Student: Tan Hui Shan
Institution: Universiti Teknologi Malaysia (UTM)

Pair this file with lab2.py for the two-lab portfolio: run lab1.py and the top bar
switches between Lab 1 and Lab 2. If lab2.py is not present, Lab 1 still runs on its own.

Run with:
    streamlit run lab1.py
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from Bio import Entrez, SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis

try:
    import lab2
    HAS_LAB2 = True
except ImportError:  # Lab 1 can still run without lab2.py beside it
    lab2 = None
    HAS_LAB2 = False

# =============================================================================
# 1. PAGE CONFIGURATION
# Purpose: Configures the browser tab metadata (page title, wide layout, sidebar).
# =============================================================================
# (Invoked when run standalone; guarded so it does not conflict when imported by app.py)


# =============================================================================
# 2. CUSTOM THEME & CSS STYLING
# Purpose: Injects custom CSS for the dark biotech aesthetic, glassmorphic cards,
#          monospace code formatting, and neon cyan interactive elements.
# =============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

/* Hide default Streamlit chrome */
#MainMenu {visibility: hidden;}
header {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}

/* Global Dark Biotech Canvas */
.stApp {
    background: radial-gradient(circle at 15% 20%, #0d1527 0%, #070a13 55%, #04060a 100%) !important;
    color: #F8FAFC !important;
    font-family: 'Inter', sans-serif;
}

/* Glassmorphism Card Containers */
.glass-card {
    background: rgba(13, 22, 38, 0.75);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(0, 255, 204, 0.28);
    border-radius: 12px;
    padding: 22px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.5), inset 0 0 12px rgba(0, 255, 204, 0.04);
    margin-bottom: 22px;
}

/* Typography */
.biotech-title {
    font-size: 2.2rem;
    font-weight: 700;
    color: #FFFFFF !important;
    letter-spacing: -0.5px;
    margin-bottom: 4px;
    text-shadow: 0 0 16px rgba(0, 255, 204, 0.35);
}
.biotech-subtitle {
    font-size: 1rem;
    color: #E2E8F0 !important;
    margin-bottom: 24px;
    letter-spacing: 0.2px;
}

/* Brand header (standalone mode) */
.brand-row {
    display: flex; align-items: center; gap: 16px;
    margin: 0 0 22px 0;
}
.dna-badge {
    width: 48px; height: 48px; border-radius: 14px; flex: 0 0 48px;
    display: grid; place-items: center; font-size: 1.45rem;
    background: linear-gradient(135deg, rgba(0, 255, 204, 0.20), rgba(56, 189, 248, 0.06));
    border: 1px solid rgba(0, 255, 204, 0.42);
    box-shadow: 0 0 26px rgba(0, 255, 204, 0.22);
}
.brand-title {
    font-size: 1.6rem; font-weight: 800; letter-spacing: -0.5px;
    color: #FFFFFF; line-height: 1.15;
}
.brand-title em {font-style: normal; color: #00FFCC;}
.brand-sub {
    color: #8FA0B8; font-size: 0.72rem; letter-spacing: 0.2em;
    text-transform: uppercase; margin-top: 2px;
}
.brand-right {
    margin-left: auto; text-align: right; color: #8FA0B8;
    font-size: 0.78rem; line-height: 1.6;
}
.brand-right b {color: #E2E8F0; font-weight: 600;}
.section-heading {
    color: #00FFCC !important;
    font-size: 1.25rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-top: 18px;
    margin-bottom: 14px;
    text-shadow: 0 0 10px rgba(0, 255, 204, 0.3);
}
.field-label {
    color: #E2E8F0 !important;
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    display: block;
    margin-bottom: 4px;
}

/* Text Input Styling */
div[data-testid="stTextInput"] label p,
div[data-testid="stTextInput"] label {
    color: #FFFFFF !important;
    font-size: 1.05rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px !important;
}
div[data-baseweb="input"] {
    background-color: rgba(9, 14, 26, 0.9) !important;
    border: 1px solid rgba(0, 255, 204, 0.35) !important;
    border-radius: 6px !important;
}
div[data-baseweb="input"]:focus-within {
    border-color: #00FFCC !important;
    box-shadow: 0 0 14px rgba(0, 255, 204, 0.45) !important;
}
div[data-baseweb="input"] input {
    color: #FFFFFF !important;
    font-size: 1.05rem !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 600 !important;
}

/* Neon Primary Button */
.stButton>button {
    background: linear-gradient(135deg, rgba(0, 255, 204, 0.22), rgba(0, 255, 204, 0.08)) !important;
    color: #00FFCC !important;
    border: 1px solid #00FFCC !important;
    border-radius: 6px !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.5px !important;
    box-shadow: 0 0 16px rgba(0, 255, 204, 0.22) !important;
    transition: all 0.25s ease-in-out !important;
    margin-top: 4px;
}
.stButton>button:hover {
    background: #00FFCC !important;
    color: #050811 !important;
    box-shadow: 0 0 28px rgba(0, 255, 204, 0.65) !important;
    border-color: #00FFCC !important;
    transform: translateY(-1px);
}

/* Stat Cards */
.stat-card {
    background: linear-gradient(135deg, rgba(16, 28, 48, 0.85), rgba(9, 16, 30, 0.9));
    border: 1px solid rgba(0, 255, 204, 0.38);
    border-radius: 12px;
    padding: 18px 16px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4), inset 0 0 12px rgba(0, 255, 204, 0.05);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}
.stat-card:hover {
    border-color: #00FFCC;
    transform: translateY(-2px);
    box-shadow: 0 0 24px rgba(0, 255, 204, 0.25);
}
.stat-label {
    color: #FFFFFF !important;
    font-size: 0.88rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 1px !important;
    margin-bottom: 8px !important;
}
.stat-value {
    color: #00FFCC !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 2.1rem !important;
    font-weight: 700 !important;
    text-shadow: 0 0 16px rgba(0, 255, 204, 0.45) !important;
    line-height: 1.2 !important;
}
.stat-sub {
    color: #CBD5E1 !important;
    font-size: 0.82rem !important;
    margin-top: 6px !important;
    font-weight: 500 !important;
}

/* FASTA Code Box Line-Wrapping */
div[data-testid="stExpander"] pre,
div[data-testid="stExpander"] code,
pre, code {
    font-family: 'JetBrains Mono', 'Fira Code', 'Courier New', monospace !important;
    background-color: #070B14 !important;
    color: #38BDF8 !important;
    border: 1px solid rgba(56, 189, 248, 0.32) !important;
    border-radius: 6px !important;
    white-space: pre-wrap !important;
    word-break: break-all !important;
    overflow-x: hidden !important;
    line-height: 1.65 !important;
    font-size: 0.95rem !important;
}
details {
    background: rgba(13, 22, 38, 0.7) !important;
    border: 1px solid rgba(0, 255, 204, 0.25) !important;
    border-radius: 8px !important;
    color: #FFFFFF !important;
    margin-bottom: 14px !important;
}
summary {
    color: #FFFFFF !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 8px 12px !important;
}
</style>
"""


# =============================================================================
# 3. NCBI ENTREZ RETRIEVAL & PROTEIN ANALYSIS FUNCTIONS
# Purpose: Connects to NCBI Entrez database over HTTP to fetch FASTA records
#          and performs physicochemical calculations with Biopython ProtParam.
# =============================================================================
def retrieve_data(accession_id):
    """
    Retrieve protein sequence data from NCBI Entrez database based on given ID.
    
    Parameters:
        accession_id (str): Uniprot ID / Accession Number (e.g., P04637)
        
    Returns:
        SeqRecord: Biopython SeqRecord object containing sequence and metadata.
    """
    Entrez.email = "tanhuishan@graduate.utm.my"
    clean_id = accession_id.strip()
    handle = Entrez.efetch(db="protein", id=clean_id, rettype="fasta", retmode="text")
    record = SeqIO.read(handle, "fasta")
    handle.close()
    return record


def get_basic_analysis(sequence):
    """
    Analyze given protein sequence to calculate basic physicochemical properties.
    
    Parameters:
        sequence (str or Seq): Protein amino acid sequence.
        
    Returns:
        tuple: (seq_length, aa_composition, molecular_weight, isoelectric_point)
    """
    clean_seq = str(sequence).strip().replace("\n", "").replace(" ", "").upper()
    seq_analysis = ProteinAnalysis(clean_seq)
    
    seq_length = len(clean_seq)
    aa_composition = seq_analysis.count_amino_acids()
    mol_weight = seq_analysis.molecular_weight()
    isoelectric_pt = seq_analysis.isoelectric_point()
    
    return seq_length, aa_composition, mol_weight, isoelectric_pt


# =============================================================================
# 4. AMINO ACID LOOKUP DATA
# Purpose: Dictionary mapping single-letter amino acid codes to full names.
# =============================================================================
AA_NAMES = {
    "A": "Alanine (Ala)", "C": "Cysteine (Cys)", "D": "Aspartic Acid (Asp)",
    "E": "Glutamic Acid (Glu)", "F": "Phenylalanine (Phe)", "G": "Glycine (Gly)",
    "H": "Histidine (His)", "I": "Isoleucine (Ile)", "K": "Lysine (Lys)",
    "L": "Leucine (Leu)", "M": "Methionine (Met)", "N": "Asparagine (Asn)",
    "P": "Proline (Pro)", "Q": "Glutamine (Gln)", "R": "Arginine (Arg)",
    "S": "Serine (Ser)", "T": "Threonine (Thr)", "V": "Valine (Val)",
    "W": "Tryptophan (Trp)", "Y": "Tyrosine (Tyr)"
}


# =============================================================================
# 5. STREAMLIT APPLICATION VIEW & CONTROLS
# Purpose: Renders search input, metadata card, sequence expander, metric cards,
#          interactive Plotly frequency chart, and amino acid composition table.
# =============================================================================
def _render_record(data):
    """Renders a retrieved protein record and its analysis, from session state."""
    st.success("Sequence successfully retrieved and analyzed from database.")

    # SECTION 1: Protein Record Information
    st.markdown('<div class="section-heading">1. Protein Record Information</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="glass-card">
        <div style="display: grid; grid-template-columns: 1fr 2fr; gap: 20px;">
            <div>
                <span class="field-label">Record Identifier</span>
                <div style="font-size: 1.15rem; color: #00FFCC; font-weight: 700; margin-top: 4px; font-family: monospace;">{data['id']}</div>
                <span class="field-label" style="margin-top: 14px;">Record Name</span>
                <div style="font-size: 1rem; color: #FFFFFF; margin-top: 4px; font-family: monospace;">{data['name']}</div>
            </div>
            <div>
                <span class="field-label">Description</span>
                <div style="font-size: 0.95rem; color: #FFFFFF; line-height: 1.55; margin-top: 4px; background: rgba(5, 8, 17, 0.7); padding: 14px; border-radius: 6px; border: 1px solid rgba(0, 255, 204, 0.22);">{data['description']}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # SECTION 2: Genetic Sequence Data
    st.markdown('<div class="section-heading">2. Genetic Sequence Data</div>', unsafe_allow_html=True)
    seq_raw = data["sequence"]
    wrapped_sequence = "\n".join([seq_raw[i:i + 60] for i in range(0, len(seq_raw), 60)])

    with st.expander("View Full Sequence & FASTA Record", expanded=False):
        st.markdown(f'<div style="padding: 6px 0; color: #00FFCC; font-weight: 700; font-family: monospace;">>{data["description"]}</div>', unsafe_allow_html=True)
        st.code(wrapped_sequence, language="text")

    with st.expander("View Raw Biopython Record Object", expanded=False):
        st.code(data["raw"], language="text")

    # SECTION 3: Basic Protein Analysis
    st.markdown('<div class="section-heading">3. Basic Protein Analysis</div>', unsafe_allow_html=True)
    seq_len = data["length"]
    mol_wt = data["molecular_weight"]
    pi_val = data["isoelectric_point"]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Sequence Length</div>
            <div class="stat-value">{seq_len} aa</div>
            <div class="stat-sub">Total amino acid residues</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Molecular Weight</div>
            <div class="stat-value">{mol_wt:,.2f} Da</div>
            <div class="stat-sub">{(mol_wt / 1000):,.2f} kDa (Kilodaltons)</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Isoelectric Point</div>
            <div class="stat-value">{pi_val:.3f} pI</div>
            <div class="stat-sub">pH at net electrical neutrality</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Composition Breakdown
    df_composition = pd.DataFrame([
        {
            "Code": aa,
            "Residue": AA_NAMES.get(aa, f"Residue {aa}"),
            "Count": count,
            "Percentage (%)": round((count / seq_len) * 100, 2)
        }
        for aa, count in sorted(data["composition"].items())
    ])

    chart_col, table_col = st.columns([3, 2])
    with chart_col:
        st.markdown('<div style="color: #00FFCC; font-size: 1.05rem; font-weight: 700; margin-bottom: 10px;">Residue Frequency Distribution</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=df_composition["Code"],
            y=df_composition["Count"],
            text=df_composition["Count"],
            textposition="outside",
            textfont=dict(color="#FFFFFF", size=11),
            marker=dict(
                color=df_composition["Count"],
                colorscale=[[0, "#00A389"], [0.5, "#00FFCC"], [1.0, "#38BDF8"]],
                line=dict(color="#00FFCC", width=1.5),
            ),
            hovertemplate="<b>Residue:</b> %{x}<br><b>Frequency:</b> %{y}<extra></extra>",
        ))
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(6, 10, 20, 0.7)",
            xaxis=dict(
                title=dict(text="Amino Acid Code", font=dict(color="#FFFFFF", size=13)),
                gridcolor="rgba(0, 255, 204, 0.12)",
                tickfont=dict(color="#FFFFFF", size=11),
            ),
            yaxis=dict(
                title=dict(text="Abundance Count", font=dict(color="#FFFFFF", size=13)),
                gridcolor="rgba(0, 255, 204, 0.12)",
                tickfont=dict(color="#FFFFFF", size=11),
            ),
            margin=dict(l=45, r=20, t=25, b=45),
            height=360,
        )
        st.plotly_chart(fig, use_container_width=True)

    with table_col:
        st.markdown('<div style="color: #00FFCC; font-size: 1.05rem; font-weight: 700; margin-bottom: 10px;">Detailed Abundance Table</div>', unsafe_allow_html=True)
        st.dataframe(
            df_composition,
            use_container_width=True,
            hide_index=True,
            height=360,
        )


def render_app(standalone=True):
    if standalone:
        st.markdown(CSS, unsafe_allow_html=True)
        st.markdown("""
        <div class="brand-row">
            <div class="dna-badge">🔬</div>
            <div>
                <div class="brand-title">Bioinformatics <em>II</em></div>
                <div class="brand-sub">Lab 1 · Protein Retrieval & Analysis</div>
            </div>
            <div class="brand-right">
                <b>Tan Hui Shan</b><br>
                Universiti Teknologi Malaysia
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Header Section
    st.markdown('<div class="biotech-title">Lab 1 · Protein Retrieval & Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="biotech-subtitle">Retrieval and Physicochemical Analysis of Protein Sequences via NCBI Entrez</div>', unsafe_allow_html=True)

    # Initialize session state for input
    st.session_state.setdefault("protein_id", "")

    # Query Input Section
    st.markdown('<div class="section-heading" style="margin-top: 0;">Query Parameters</div>', unsafe_allow_html=True)
    col_input, col_preset = st.columns([2, 1])
    with col_input:
        protein_id = st.text_input(
            "Enter Uniprot ID / Accession Number",
            key="protein_id",
            placeholder="e.g. P04637 (Tumor Protein p53), P69905, P01308",
        )
    with col_preset:
        st.markdown('<div style="font-size:0.85rem; color:#8FA0B8; margin-top:28px;">Examples: <code>P04637</code>, <code>P69905</code>, <code>P01308</code></div>', unsafe_allow_html=True)

    retrieve = st.button("Retrieve & Analyze Sequence", type="primary")
    st.markdown("<hr style='border-color: rgba(0, 255, 204, 0.28); margin: 20px 0;'>", unsafe_allow_html=True)

    # Execution flow: fetch on click, then render from session state so the
    # record survives switching to Lab 2 and back.
    if retrieve:
        query_id = protein_id.strip()
        if not query_id:
            st.warning("Please enter a valid Uniprot ID")
        else:
            try:
                with st.spinner(f"Accessing NCBI Entrez repository for accession '{query_id}'..."):
                    record = retrieve_data(query_id)
                    seq_len, aa_comp, mol_wt, pi_val = get_basic_analysis(record.seq)
                st.session_state["lab1_record"] = {
                    "id": record.id,
                    "name": record.name,
                    "description": record.description,
                    "sequence": str(record.seq),
                    "raw": str(record),
                    "length": seq_len,
                    "composition": aa_comp,
                    "molecular_weight": mol_wt,
                    "isoelectric_point": pi_val,
                }
                st.session_state.pop("lab1_error", None)
            except Exception as e:
                st.session_state["lab1_record"] = None
                st.session_state["lab1_error"] = (
                    f"Error accessing database or computing sequence analysis: {e}"
                )

    if st.session_state.get("lab1_error"):
        st.error(st.session_state["lab1_error"])
        st.info("Please verify the Uniprot ID and ensure internet connectivity to NCBI Entrez.")

    data = st.session_state.get("lab1_record")
    if data:
        _render_record(data)


# =============================================================================
# 6. APPLICATION ENTRY POINT
# Purpose: Main entry function invoked when running `streamlit run lab1.py`.
# =============================================================================
if __name__ == "__main__":
    if HAS_LAB2:
        # Two-file portfolio: lab1.py is the entry point, lab2.py is the second page.
        st.set_page_config(
            page_title="Bioinformatics II · Lab Portfolio",
            page_icon="🧬",
            layout="wide",
            initial_sidebar_state="collapsed",
        )
        st.markdown(lab2.CSS, unsafe_allow_html=True)

        st.markdown("""
        <div class="brand-row">
            <div class="dna-badge">🧬</div>
            <div>
                <div class="brand-title">Bioinformatics <em>II</em> Lab Portfolio</div>
                <div class="brand-sub">Sequence analysis workbench</div>
            </div>
            <div class="brand-right">
                <b>Tan Hui Shan</b><br>
                Universiti Teknologi Malaysia
            </div>
        </div>
        """, unsafe_allow_html=True)

        lab_options = [
            "Lab 1 · Protein Retrieval & Analysis",
            "Lab 2 · Pairwise Sequence Alignment",
            "Assignment 1 · Network & Conservation",
        ]
        st.session_state.setdefault("active_lab", lab_options[0])
        with st.container(key="lab_nav"):
            active_lab = st.segmented_control(
                "Lab",
                options=lab_options,
                key="active_lab",
                label_visibility="collapsed",
            )
        selected = active_lab or lab_options[0]
        if selected.startswith("Lab 2"):
            lab2.render_app(standalone=False)
        elif selected.startswith("Assignment 1"):
            import assignment1_view
            assignment1_view.render_app(standalone=False)
        else:
            render_app(standalone=False)

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown(
            '<div class="legend-note" style="text-align:center">Streamlit · Biopython (Lab 1 retrieval) · '
            'from-scratch Needleman-Wunsch &amp; Smith-Waterman engines (Lab 2) · Plotly</div>',
            unsafe_allow_html=True,
        )
    else:
        st.set_page_config(
            page_title="Bioinformatics II · Lab 1",
            page_icon="🔬",
            layout="wide",
            initial_sidebar_state="collapsed",
        )
        render_app(standalone=True)
