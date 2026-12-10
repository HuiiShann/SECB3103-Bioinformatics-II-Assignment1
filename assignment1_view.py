"""
SECB3103 Assignment 1 - Task 5: Streamlit App Page
"Are well-connected proteins well conserved?"
Runs 100% offline from cached STRING/UniProt data and precomputed MSAs.
"""

import html
import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import spearmanr

from assignment1_data import load_cached_data
from assignment1_msa import load_cached_msa, run_and_cache_all_msa
from assignment1_network import generate_network, get_centralities

CENTRALITY_COLS = ["Degree", "Betweenness", "Closeness", "Eigenvector", "PageRank"]

# Calm, eye-friendly palette inspired by the teaching network screenshot
PALETTE = {
    "teal": "#22A699",
    "violet": "#9D8DF1",
    "coral": "#F26B5B",
    "amber": "#E5B869",
    "slate_blue": "#60A5FA",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
}

A1_CSS = """
<style>
.a1-title {
    font-size: 1.9rem; font-weight: 800; color: #F1F5F9;
    letter-spacing: -0.4px; margin-bottom: 4px;
}
.a1-subtitle {
    font-size: 0.95rem; color: #94A3B8; margin-bottom: 20px;
}
.a1-heading {
    display: flex; align-items: center; gap: 10px;
    color: #E2E8F0; font-size: 1.12rem; font-weight: 700;
    letter-spacing: 0.02em; margin: 26px 0 14px 0;
}
.a1-heading::before {
    content: ""; width: 4px; height: 18px; border-radius: 2px;
    background: linear-gradient(180deg, #9D8DF1, #22A699);
}
.a1-card {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 14px; padding: 18px 16px; height: 100%;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.32);
    transition: transform .2s ease, border-color .2s ease;
}
.a1-card:hover {
    transform: translateY(-2px);
    border-color: rgba(157, 141, 241, 0.55);
}
.a1-card-label {
    color: #CBD5E1; font-size: 0.72rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 6px;
}
.a1-card-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.9rem; font-weight: 700; line-height: 1.15;
}
.a1-card-sub {
    color: #94A3B8; font-size: 0.78rem; margin-top: 6px;
}
.a1-box {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(157, 141, 241, 0.28);
    border-radius: 14px; padding: 18px 20px; margin-top: 12px;
}
</style>
"""

CENTRALITY_HELP = {
    "Degree": "Fraction of other proteins in the network this protein directly connects to (hubs have high degree).",
    "Betweenness": "How often this protein sits on the shortest path between two other proteins (acts as a bridge/connector).",
    "Closeness": "How close this protein is to all others in the network (can transmit signals quickly).",
    "Eigenvector": "High if the protein is connected to other well-connected hub proteins.",
    "PageRank": "Measures overall importance based on both the number and importance of its neighbours.",
}


def _stat_card(label, value, sub, accent="#22A699"):
    return f"""
    <div class="a1-card">
        <div class="a1-card-label">{html.escape(str(label))}</div>
        <div class="a1-card-value" style="color: {accent};">{html.escape(str(value))}</div>
        <div class="a1-card-sub">{html.escape(str(sub))}</div>
    </div>
    """


@st.cache_data
def _load_data_cached(seed):
    return load_cached_data(seed)


@st.cache_data
def _load_msa_cached(seed):
    return load_cached_msa(seed)


@st.cache_data
def _build_graph_and_metrics(seed):
    data_payload = _load_data_cached(seed)
    msa_payload = _load_msa_cached(seed)
    if data_payload is None or msa_payload is None:
        return None, None, None, None
    net_df = pd.DataFrame(data_payload["network_interactions"])
    proteins_21 = data_payload["proteins_21"]
    G = generate_network(net_df, all_proteins=proteins_21)
    cent_df = get_centralities(G)
    cons_rows = [
        {
            "Protein": gene,
            "Species": msa_payload[gene]["num_sequences"],
            "MSA_Length": msa_payload[gene]["alignment_length"],
            "SP_Score": msa_payload[gene]["sp_score"],
            "Conservation": msa_payload[gene]["conservation_score"],
        }
        for gene in proteins_21
    ]
    merged_df = pd.merge(cent_df, pd.DataFrame(cons_rows), on="Protein", how="inner")
    return net_df, G, merged_df, nx.spring_layout(G, seed=42, k=0.65)


def _plot_network(G, merged_df, seed_protein, pos=None):
    """Draw the PPI network interactively using Plotly and NetworkX spring layout."""
    if pos is None:
        pos = nx.spring_layout(G, seed=42, k=0.65)
    cons_map = dict(zip(merged_df["Protein"], merged_df["Conservation"]))
    deg_map = dict(zip(merged_df["Protein"], merged_df["Degree"]))

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=1.1, color="rgba(148, 163, 184, 0.35)"),
        hoverinfo="none",
        mode="lines",
    )

    node_x, node_y, node_text, node_color, node_size, node_labels = [], [], [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        deg_cnt = G.degree(node)
        cons_val = cons_map.get(node, 0.0)
        is_seed = (node == seed_protein)
        node_labels.append(node)
        node_size.append(28 if is_seed else 14 + deg_cnt * 1.1)
        node_color.append("#FF4D8D" if is_seed else cons_val)
        node_text.append(
            f"<b>{node}</b>{' (Seed)' if is_seed else ''}<br>"
            f"Partners (Degree): {deg_cnt}<br>"
            f"Degree Centrality: {deg_map.get(node, 0.0):.3f}<br>"
            f"Conservation: {cons_val:.3f} bits"
        )

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        text=node_labels,
        textposition="top center",
        textfont=dict(color="#F8FAFC", size=10),
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(
            showscale=True,
            colorscale=[[0, "#60A5FA"], [0.5, "#22A699"], [1.0, "#9D8DF1"]],
            color=[cons_map.get(n, 0.0) for n in G.nodes()],
            size=node_size,
            line=dict(
                width=[3 if n == seed_protein else 1.5 for n in G.nodes()],
                color=["#F26B5B" if n == seed_protein else "#0F172A" for n in G.nodes()],
            ),
            colorbar=dict(title="Conservation", thickness=12, tickfont=dict(color="#CBD5E1")),
        ),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(6, 10, 20, 0.72)",
        showlegend=False,
        hovermode="closest",
        margin=dict(l=10, r=10, t=20, b=10),
        height=480,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


def _alignment_block_html(labels, aligned_seqs, max_preview=90):
    """Render an aligned family block in monospace with colour-coded gaps."""
    rows = []
    for lbl, seq in zip(labels, aligned_seqs):
        short_lbl = lbl.split("(")[0].strip()[:18]
        shown = seq[:max_preview] + ("..." if len(seq) > max_preview else "")
        rows.append(f"{short_lbl:18s}  {html.escape(shown)}")
    return "\n".join(rows)


def render_app(standalone=True):
    if standalone:
        import lab2
        st.markdown(lab2.CSS, unsafe_allow_html=True)
    st.markdown(A1_CSS, unsafe_allow_html=True)

    st.markdown('<div class="a1-title">Are Well-Connected Proteins Well Conserved?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="a1-subtitle">SECB3103 Assignment 1 · PPI network connectivity vs. multi-species evolutionary conservation</div>',
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("a1_seed_active", "RAD51")
    in_col, btn_col = st.columns([3, 1])
    with in_col:
        seed_input = st.text_input(
            "Seed Protein (Matric last digit 7 → RAD51)",
            value=st.session_state["a1_seed_active"],
            placeholder="e.g. RAD51",
            key="a1_seed_box",
        )
    with btn_col:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if st.button("Load Seed Pipeline", use_container_width=True):
            st.session_state["a1_seed_active"] = (seed_input or "RAD51").strip().upper()

    seed = (seed_input or st.session_state["a1_seed_active"] or "RAD51").strip().upper()
    st.session_state["a1_seed_active"] = seed

    data_payload = _load_data_cached(seed)
    if data_payload is None:
        st.warning(f"No offline cache found for `{seed}` (`data/{seed}_data.json`).")
        if st.button(f"Fetch & Cache `{seed}` from STRING & UniProt (Requires Internet)"):
            from assignment1_data import fetch_and_save_all
            with st.spinner(f"Retrieving `{seed}` partners and UniProt families..."):
                fetch_and_save_all(seed, max_partners=20)
                run_and_cache_all_msa(seed)
            st.cache_data.clear()
            st.rerun()
        return

    msa_payload = _load_msa_cached(seed)
    if msa_payload is None:
        with st.spinner("Computing and caching 21 family MSAs for the first time..."):
            msa_payload = run_and_cache_all_msa(seed, data_payload)
            st.cache_data.clear()
            msa_payload = _load_msa_cached(seed)

    # Build network & centralities (cached in memory for instant tab switches)
    proteins_21 = data_payload["proteins_21"]
    net_df, G, merged_df, net_pos = _build_graph_and_metrics(seed)

    st.info(
        f"**Offline Cache Active** · Seed: **{seed}** | Qualified Proteins: **{len(proteins_21)}** (Seed + 20 partners) | "
        f"Retrieved & Saved: **{data_payload['retrieval_date']}** (runs without internet access)."
    )

    with st.expander(f"View Retrieved 21 Protein Families & Task 1 Filtering Summary ({seed})", expanded=False):
        seed_fam = data_payload["families"][seed]
        seed_human = seed_fam["9606"]
        fam_summary = [{
            "Rank": "Seed",
            "Gene": seed,
            "STRING Score w/ Seed": 1.000,
            "Human UniProt ID": seed_human["accession"],
            "Human Length (≤1000 aa)": seed_human["length"],
            "Reviewed Species (≥3 of 8)": len(seed_fam),
        }]
        for idx, p in enumerate(data_payload["selected_partners"], start=1):
            fam_summary.append({
                "Rank": str(idx),
                "Gene": p["gene"],
                "STRING Score w/ Seed": p["string_score"],
                "Human UniProt ID": p["human_accession"],
                "Human Length (≤1000 aa)": p["human_length"],
                "Reviewed Species (≥3 of 8)": p["species_count"],
            })
        st.dataframe(
            pd.DataFrame(fam_summary).style.format({"STRING Score w/ Seed": "{:.3f}"}),
            use_container_width=True,
            hide_index=True,
            height=300,
        )
        skipped = data_payload.get("skipped_partners", [])
        if skipped:
            skipped_preview = ", ".join(f"{g} ({reason})" for g, reason in skipped[:6])
            st.caption(f"Examples of higher-ranked STRING partners skipped by Task 1 rules: {skipped_preview}")

    # =========================================================================
    # SECTION 1: PPI DATA INFORMATION
    # =========================================================================
    st.markdown('<div class="a1-heading">1. PPI Network Information (STRING, Score ≥ 0.70)</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(_stat_card("Nodes (Proteins)", G.number_of_nodes(), "Seed RAD51 + 20 partners", accent=PALETTE["teal"]), unsafe_allow_html=True)
    with c2:
        st.markdown(_stat_card("Edges (Interactions)", G.number_of_edges(), "Combined score ≥ 0.70", accent=PALETTE["violet"]), unsafe_allow_html=True)
    with c3:
        density = nx.density(G)
        st.markdown(_stat_card("Network Density", f"{density:.3f}", "Fraction of possible links", accent=PALETTE["slate_blue"]), unsafe_allow_html=True)
    with c4:
        avg_deg = sum(dict(G.degree()).values()) / max(G.number_of_nodes(), 1)
        st.markdown(_stat_card("Average Partners", f"{avg_deg:.1f}", "Mean connections per protein", accent=PALETTE["coral"]), unsafe_allow_html=True)

    st.plotly_chart(_plot_network(G, merged_df, seed, pos=net_pos), use_container_width=True)

    st.markdown('<div class="hint" style="margin:8px 0 8px 0"><b>Interaction Table</b> (all links among the 21 proteins, showing combined score and all 7 STRING evidence channels)</div>', unsafe_allow_html=True)
    display_cols = [
        c for c in [
            "preferredName_A", "preferredName_B",
            "score", "escore", "dscore", "tscore", "ascore", "pscore", "nscore", "fscore",
        ]
        if c in net_df.columns
    ]
    st.dataframe(
        net_df[display_cols].sort_values(by="score", ascending=False).reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
        height=340,
    )

    # =========================================================================
    # SECTION 2: CENTRALITY MEASURES
    # =========================================================================
    st.markdown('<div class="a1-heading">2. Network Centrality Measures</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hint" style="margin-bottom:10px">'
        'Each centrality measure captures a different meaning of "well-connected" inside the RAD51 network:'
        '</div>',
        unsafe_allow_html=True,
    )

    cent_display = merged_df[["Protein", "Degree_Count", "Degree", "Betweenness", "Closeness", "Eigenvector", "PageRank", "Conservation"]].copy()
    st.dataframe(
        cent_display.style.format({
            "Degree": "{:.4f}",
            "Betweenness": "{:.4f}",
            "Closeness": "{:.4f}",
            "Eigenvector": "{:.4f}",
            "PageRank": "{:.4f}",
            "Conservation": "{:.4f}",
        }),
        use_container_width=True,
        hide_index=True,
        height=360,
    )

    with st.expander("How to interpret the five centrality measures", expanded=False):
        for name, desc in CENTRALITY_HELP.items():
            top_row = merged_df.sort_values(by=name, ascending=False).iloc[0]
            st.markdown(f"- **{name}** (Highest: `{top_row['Protein']}` = `{top_row[name]:.4f}`): {desc}")

    # =========================================================================
    # SECTION 3: CONSERVATION & MULTIPLE SEQUENCE ALIGNMENT
    # =========================================================================
    st.markdown('<div class="a1-heading">3. Multiple Sequence Alignment &amp; Conservation</div>', unsafe_allow_html=True)

    chosen_protein = st.selectbox(
        "Choose a protein family to inspect its alignment and per-column conservation:",
        options=proteins_21,
        index=0,
        key="a1_chosen_protein",
    )
    fam_msa = msa_payload[chosen_protein]
    col_df = pd.DataFrame(fam_msa["column_stats"])

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(_stat_card("Species Aligned", f"{fam_msa['num_sequences']} / 8", "Reviewed UniProt entries", accent=PALETTE["violet"]), unsafe_allow_html=True)
    with m2:
        st.markdown(_stat_card("Alignment Length", f"{fam_msa['alignment_length']} aa", "Centre-Star MSA columns", accent=PALETTE["slate_blue"]), unsafe_allow_html=True)
    with m3:
        st.markdown(_stat_card("Sum-of-Pairs Score", f"{fam_msa['sp_score']:,}", "Match +2, Mismatch −1, Gap −2", accent=PALETTE["teal"]), unsafe_allow_html=True)
    with m4:
        st.markdown(_stat_card("Conservation Score", f"{fam_msa['conservation_score']:.3f}", "Mean (log₂20 − H), ≤50% gaps", accent=PALETTE["amber"]), unsafe_allow_html=True)

    # Per-column conservation area/line chart (much clearer than 300+ cramped bars)
    fig_cons = go.Figure()
    custom_data = list(zip(col_df["entropy_bits"], col_df["gap_fraction"] * 100))
    fig_cons.add_trace(go.Scatter(
        x=col_df["column"],
        y=col_df["conservation"],
        mode="lines",
        name="≤50% gaps (included)",
        line=dict(color="#22A699", width=1.8),
        fill="tozeroy",
        fillcolor="rgba(34, 166, 153, 0.18)",
        customdata=custom_data,
        hovertemplate=(
            "<b>Column:</b> %{x}<br>"
            "<b>Conservation:</b> %{y:.3f} bits<br>"
            "<b>Entropy:</b> %{customdata[0]:.3f} bits<br>"
            "<b>Gaps:</b> %{customdata[1]:.1f}%<extra></extra>"
        ),
    ))
    excluded_df = col_df[~col_df["included"]]
    if not excluded_df.empty:
        fig_cons.add_trace(go.Scatter(
            x=excluded_df["column"],
            y=excluded_df["conservation"],
            mode="markers",
            name=">50% gaps (excluded)",
            marker=dict(color="#F26B5B", size=6),
            customdata=list(zip(excluded_df["entropy_bits"], excluded_df["gap_fraction"] * 100)),
            hovertemplate=(
                "<b>Column %{x} (Excluded >50% gaps)</b><br>"
                "<b>Conservation:</b> %{y:.3f} bits<br>"
                "<b>Gaps:</b> %{customdata[1]:.1f}%<extra></extra>"
            ),
        ))
    fig_cons.add_hline(
        y=fam_msa["conservation_score"],
        line_dash="dash",
        line_color="#E5B869",
        annotation_text=f"Family Mean: {fam_msa['conservation_score']:.3f}",
        annotation_font_color="#E5B869",
    )
    fig_cons.update_layout(
        title=dict(text=f"{chosen_protein} · Per-Column Conservation (Max = log₂20 ≈ 4.322 bits; dips = amino acid differences)", font=dict(color="#E2E8F0", size=14)),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.65)",
        xaxis=dict(title="Alignment Column (Position along protein)", gridcolor="rgba(148,163,184,0.1)"),
        yaxis=dict(title="Conservation (log₂20 − Entropy)", range=[0, 4.6], gridcolor="rgba(148,163,184,0.12)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=340,
        margin=dict(l=45, r=20, t=55, b=40),
    )
    st.plotly_chart(fig_cons, use_container_width=True)

    with st.expander(f"View {chosen_protein} Multiple Sequence Alignment ({fam_msa['num_sequences']} species)", expanded=False):
        st.markdown("**Preview (first 90 columns):**")
        st.code(_alignment_block_html(fam_msa["species_labels"], fam_msa["aligned_sequences"], max_preview=90), language="text")
        full_fasta = "\n".join(
            f">{lbl}\n{seq}"
            for lbl, seq in zip(fam_msa["species_labels"], fam_msa["aligned_sequences"])
        )
        st.download_button(
            f"Download {chosen_protein} MSA (FASTA)",
            data=full_fasta.encode("utf-8"),
            file_name=f"{chosen_protein}_msa.fasta",
            mime="text/plain",
        )

    # =========================================================================
    # SECTION 4: ANALYSIS & INTERPRETATION
    # =========================================================================
    st.markdown('<div class="a1-heading">4. Analysis &amp; Interpretation</div>', unsafe_allow_html=True)

    # Compute Spearman correlation for all 5 centrality measures
    spearman_rows = []
    for c_name in CENTRALITY_COLS:
        rho, pval = spearmanr(merged_df[c_name], merged_df["Conservation"])
        spearman_rows.append({
            "Centrality": c_name,
            "Spearman ρ": float(rho),
            "p-value": float(pval),
            "p < 0.05": "Yes" if pval < 0.05 else "No",
        })
    spearman_df = pd.DataFrame(spearman_rows)

    selected_cent = st.selectbox(
        "Select centrality measure for the scatter plot:",
        options=CENTRALITY_COLS,
        index=0,
        key="a1_scatter_cent",
    )

    sc_col, sp_col = st.columns([1.45, 1], gap="medium")
    with sc_col:
        sel_row = spearman_df[spearman_df["Centrality"] == selected_cent].iloc[0]
        fig_sc = go.Figure()
        fig_sc.add_trace(go.Scatter(
            x=merged_df[selected_cent],
            y=merged_df["Conservation"],
            mode="markers+text",
            text=merged_df["Protein"],
            textposition="top center",
            textfont=dict(color="#E2E8F0", size=10),
            marker=dict(
                size=[16 if p == seed else 11 for p in merged_df["Protein"]],
                color=["#F26B5B" if p == seed else "#9D8DF1" for p in merged_df["Protein"]],
                line=dict(width=1.2, color="#0F172A"),
            ),
            hovertemplate=(
                "<b>%{text}</b><br>"
                f"{selected_cent}: %{{x:.4f}}<br>"
                "Conservation: %{y:.4f} bits<extra></extra>"
            ),
        ))
        fig_sc.update_layout(
            title=dict(
                text=f"Conservation vs {selected_cent} (Spearman ρ = {sel_row['Spearman ρ']:.3f}, p = {sel_row['p-value']:.4f})",
                font=dict(color="#E2E8F0", size=14),
            ),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.65)",
            xaxis=dict(title=f"{selected_cent} Centrality", gridcolor="rgba(148,163,184,0.12)"),
            yaxis=dict(title="Family Conservation (bits)", gridcolor="rgba(148,163,184,0.12)"),
            height=385,
            margin=dict(l=45, r=20, t=45, b=40),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    with sp_col:
        st.markdown(
            '<div class="hint" style="margin:6px 0 10px 0"><b>Spearman Rank Correlation (All 5 Centralities vs Conservation)</b></div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            spearman_df.style.format({"Spearman ρ": "{:+.4f}", "p-value": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
            height=215,
        )
        st.markdown(
            """
            <div style="background: rgba(15, 23, 42, 0.55); border: 1px solid rgba(148, 163, 184, 0.18); border-radius: 10px; padding: 12px 14px; margin-top: 8px; font-size: 0.82rem; color: #94A3B8; line-height: 1.55;">
                <b style="color:#CBD5E1;">How to read this table:</b><br>
                • <b>Spearman ρ</b> ranges from <code>−1</code> to <code>+1</code> (near <code>0</code> = weak/no rank relationship).<br>
                • <b>p-value &lt; 0.05</b> indicates statistical significance; here all five have <code>p &gt; 0.55</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    best_row = spearman_df.reindex(spearman_df["Spearman ρ"].abs().sort_values(ascending=False).index).iloc[0]
    any_sig = (spearman_df["p-value"] < 0.05).any()
    sig_text = (
        f"a statistically significant correlation (p < 0.05) for at least one measure (strongest: {best_row['Centrality']}, ρ = {best_row['Spearman ρ']:+.3f})"
        if any_sig
        else f"no statistically significant correlation (all p ≥ 0.05; strongest trend: {best_row['Centrality']}, ρ = {best_row['Spearman ρ']:+.3f}, p = {best_row['p-value']:.3f})"
    )

    st.markdown(
        f"""
        <div class="a1-box" style="margin-top: 10px;">
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 22px;">
                <div>
                    <div class="field-label" style="color:#22A699 !important;">Answer to the Biologist's Question</div>
                    <p style="color:#E2E8F0; font-size:0.92rem; line-height:1.65; margin:8px 0 0 0;">
                    In the 21-protein <b>RAD51</b> homologous-recombination network, we observe <b>{sig_text}</b>.
                    Although core DNA-repair hubs like RAD51 and its close partners are highly conserved across vertebrates and insects,
                    network centrality alone does not guarantee higher sequence conservation within this small sub-network.
                    </p>
                </div>
                <div>
                    <div class="field-label" style="color:#9D8DF1 !important;">Two Reasons This May Not Hold in General</div>
                    <ul style="color:#CBD5E1; font-size:0.88rem; line-height:1.6; padding-left:18px; margin:8px 0 0 0;">
                        <li style="margin-bottom:6px;"><b>Local sampling &amp; small size (n = 21):</b> All 20 partners were chosen specifically because they connect to RAD51, creating a star-like bias rather than a representative genome-wide PPI network.</li>
                        <li><b>Literature &amp; domain effects:</b> STRING scores depend on well-studied proteins, and a hub protein may conserve only a short binding domain while its disordered regions evolve rapidly, lowering its whole-sequence conservation.</li>
                    </ul>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
