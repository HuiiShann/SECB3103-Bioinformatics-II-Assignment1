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


def _plot_network(G, merged_df, seed_protein):
    """Draw the PPI network interactively using Plotly and NetworkX spring layout."""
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
        '<div class="a1-subtitle">SECB3103 Assignment 1 · Seed Protein: <b>RAD51</b> (DNA repair recombinase) '
        '· 21-protein PPI network &amp; multi-species conservation analysis</div>',
        unsafe_allow_html=True,
    )

    seed = "RAD51"
    data_payload = load_cached_data(seed)
    if data_payload is None:
        st.error(
            f"Cached data for `{seed}` was not found in `data/{seed}_data.json`. "
            "Run `python assignment1_data.py` once with internet access to populate the offline cache."
        )
        return

    msa_payload = load_cached_msa(seed)
    if msa_payload is None:
        with st.spinner("Computing and caching 21 family MSAs for the first time..."):
            msa_payload = run_and_cache_all_msa(seed, data_payload)

    # Build network & centralities (Task 3)
    net_df = pd.DataFrame(data_payload["network_interactions"])
    proteins_21 = data_payload["proteins_21"]
    G = generate_network(net_df, all_proteins=proteins_21)
    cent_df = get_centralities(G)

    # Merge centralities with conservation & SP scores (Task 2 + Task 3)
    cons_rows = []
    for gene in proteins_21:
        m = msa_payload[gene]
        cons_rows.append({
            "Protein": gene,
            "Species": m["num_sequences"],
            "MSA_Length": m["alignment_length"],
            "SP_Score": m["sp_score"],
            "Conservation": m["conservation_score"],
        })
    cons_df = pd.DataFrame(cons_rows)
    merged_df = pd.merge(cent_df, cons_df, on="Protein", how="inner")

    st.info(
        f"**Offline Cache Loaded** · Seed: **{seed}** | Proteins: **{len(proteins_21)}** | "
        f"Data Retrieved: **{data_payload['retrieval_date']}** (running without network access)."
    )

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

    st.plotly_chart(_plot_network(G, merged_df, seed), use_container_width=True)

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

    # Per-column conservation bar chart
    colors = ["#22A699" if inc else "rgba(242, 107, 91, 0.55)" for inc in col_df["included"]]
    fig_cons = go.Figure()
    fig_cons.add_trace(go.Bar(
        x=col_df["column"],
        y=col_df["conservation"],
        marker_color=colors,
        hovertemplate=(
            "<b>Column:</b> %{x}<br>"
            "<b>Conservation:</b> %{y:.3f} bits<br>"
            "<extra></extra>"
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
        title=dict(text=f"{chosen_protein} · Per-Column Conservation (Teal = ≤50% gaps, Coral = >50% gaps excluded)", font=dict(color="#E2E8F0", size=14)),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.65)",
        xaxis=dict(title="Alignment Column", gridcolor="rgba(148,163,184,0.1)"),
        yaxis=dict(title="Conservation (log₂20 − Entropy)", range=[0, 4.5], gridcolor="rgba(148,163,184,0.12)"),
        height=330,
        margin=dict(l=45, r=20, t=45, b=40),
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
            "Centrality Measure": c_name,
            "Spearman rho (ρ)": float(rho),
            "p-value": float(pval),
            "Significant (p < 0.05)": "Yes" if pval < 0.05 else "No",
        })
    spearman_df = pd.DataFrame(spearman_rows)

    selected_cent = st.selectbox(
        "Select centrality measure for the scatter plot:",
        options=CENTRALITY_COLS,
        index=0,
        key="a1_scatter_cent",
    )

    sc_col, sp_col = st.columns([3, 2])
    with sc_col:
        sel_row = spearman_df[spearman_df["Centrality Measure"] == selected_cent].iloc[0]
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
                text=f"Conservation vs {selected_cent} (Spearman ρ = {sel_row['Spearman rho (ρ)']:.3f}, p = {sel_row['p-value']:.4f})",
                font=dict(color="#E2E8F0", size=14),
            ),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.65)",
            xaxis=dict(title=f"{selected_cent} Centrality", gridcolor="rgba(148,163,184,0.12)"),
            yaxis=dict(title="Family Conservation (bits)", gridcolor="rgba(148,163,184,0.12)"),
            height=420,
            margin=dict(l=45, r=20, t=45, b=40),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    with sp_col:
        st.markdown('<div class="hint" style="margin-bottom:8px"><b>Spearman Rank Correlation (All 5 Centralities vs Conservation)</b></div>', unsafe_allow_html=True)
        st.dataframe(
            spearman_df.style.format({"Spearman rho (ρ)": "{:+.4f}", "p-value": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
            height=220,
        )

        best_row = spearman_df.reindex(spearman_df["Spearman rho (ρ)"].abs().sort_values(ascending=False).index).iloc[0]
        any_sig = (spearman_df["p-value"] < 0.05).any()
        sig_text = (
            f"a statistically significant correlation (p < 0.05) for at least one measure (strongest: {best_row['Centrality Measure']}, ρ = {best_row['Spearman rho (ρ)']:+.3f})"
            if any_sig
            else f"no statistically significant correlation (all p ≥ 0.05; strongest trend: {best_row['Centrality Measure']}, ρ = {best_row['Spearman rho (ρ)']:+.3f}, p = {best_row['p-value']:.3f})"
        )

        st.markdown(
            f"""
            <div class="a1-box">
                <div class="field-label" style="color:#9D8DF1 !important;">Answer to the Biologist's Question</div>
                <p style="color:#E2E8F0; font-size:0.9rem; line-height:1.6; margin-top:6px;">
                In the 21-protein <b>RAD51</b> homologous-recombination network, we observe <b>{sig_text}</b>.
                Although core DNA-repair hubs like RAD51 and its close partners are highly conserved across vertebrates and insects,
                network centrality alone does not guarantee higher sequence conservation within this small sub-network.
                </p>
                <div class="field-label" style="margin-top:10px">Two Reasons This May Not Hold in General</div>
                <ul style="color:#CBD5E1; font-size:0.86rem; line-height:1.55; padding-left:18px; margin-bottom:0;">
                    <li><b>Local sampling &amp; small size (n = 21):</b> All 20 partners were chosen specifically because they connect to RAD51, creating a star-like bias rather than a representative genome-wide PPI network.</li>
                    <li><b>Literature &amp; domain effects:</b> STRING scores depend on well-studied proteins, and a hub protein may conserve only a short binding domain while its disordered regions evolve rapidly, lowering its whole-sequence conservation.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
