# SECB3103 Bioinformatics II - Course App & Assignment 1

**Student Name:** Tan Hui Shan  
**Course:** SECB3103 Bioinformatics II  
**Seed Protein (Assignment 1):** `RAD51` (matric number last digit: `7`)  
**Technology Stack:** Python 3.14, Streamlit, Biopython, NetworkX, SciPy, Requests, Pandas, Plotly

`lab1.py` is the unified entry point for the main course app. Its top navigation bar switches seamlessly between:
1. **Lab 1 · Protein Retrieval & Analysis**
2. **Lab 2 · Pairwise Sequence Alignment**
3. **Assignment 1 · Network & Conservation**

---

## Lab 1: Retrieval and Basic Analysis of Protein Sequences

### Objective
Retrieve protein sequence data from NCBI Entrez / UniProt and analyse its basic physicochemical properties with Biopython's `ProteinAnalysis`.

### Features
- **NCBI Entrez integration:** fetches FASTA records and parses them into `SeqRecord` objects.
- **Physicochemical properties:** sequence length, molecular weight (Da and kDa), isoelectric point, amino acid composition and percentage.
- **Visualisation:** residue frequency bar chart and a detailed abundance table.
- **Hover bubbles:** each metric card explains its formula and biological meaning.
- **Lasting state:** a retrieved record survives tab switches.

---

## Lab 2: Pairwise Sequence Alignment

### Objective
Align two biological sequences with classic dynamic programming algorithms implemented from scratch, and explain every number in the result.

### Features
- **Two algorithms:** Needleman-Wunsch (global) and Smith-Waterman (local), selected from a segmented control.
- **Custom scoring:** Match score, mismatch penalty and linear gap penalty sliders, applied live to both algorithms.
- **From-scratch constraint honoured:** the alignment engine inside `lab2.py` uses only the Python standard library (no Biopython, `Bio.Align`, `pairwise2`, `parasail` or external alignment libraries).
- **Results & DP matrix:** Final score, aligned length, identity %, gap and mismatch counts, aligned block with visual midline, full `(n+1) x (m+1)` DP matrix with move arrows, optimal backtrace highlighting, interactive CSS hover popovers, step-by-step traceback table, and CSV / FASTA downloads.

### Verified Lab 2 results

| Case | Mode | Scoring | Expected | Result |
|------|------|---------|----------|--------|
| `GATTACA` vs `GCATGCU` | Global | +1 / -1 / -1 | 0 | 0 |
| `AGTACGCA` vs `TATGC` | Local | +1 / -1 / -1 | 3 | 3 |
| `GATTACA` vs `GCATGCU` | Global | +2 / -1 / -2 | 2 | 2 |

---

## Assignment 1: Are Well-Connected Proteins Well Conserved?

### Research Question & Seed Protein
In the interaction network of **`RAD51`** (human DNA-repair recombinase, chosen from matric last digit `7`), are proteins with higher network centrality also more evolutionarily conserved across species?

### Pipeline Design & Implemented Modules

1. **Task 1 · Data Retrieval & Offline Caching (`assignment1_data.py`)**
   - `retrieve_ppi_string(target_protein)`: queries STRING (`species=9606`, `required_score=700`, combined score ≥ `0.70`), ordered highest score first while preserving STRING tie order.
   - **Partner filtering:** scans down `RAD51`'s partners and keeps the first **20 partners** with a **reviewed UniProt (Swiss-Prot)** entry sharing the exact gene name in **at least 3 of 8 target species** (human, mouse, rat, bovine, chicken, African clawed frog *Xenopus laevis*, zebrafish, fruit fly) and a **human sequence ≤ 1,000 residues** (`RAD51` + 20 partners = **21 proteins**).
   - **Sub-network & family retrieval:** downloads reviewed sequences for all 21 families from UniProt and retrieves all STRING interactions among the 21 proteins at combined score ≥ `0.70` (**21 nodes, 104 edges**).
   - **Offline persistence:** saves all responses with the retrieval timestamp to `data/RAD51_data.json` so the Streamlit app runs **100% offline** afterwards.

2. **Task 2 · Multiple Sequence Alignment & Conservation (`assignment1_msa.py`)**
   - `build_msa(sequences)`: builds a Multiple Sequence Alignment for each protein family using the **Centre-Star** method powered directly by our own pure-Python Needleman-Wunsch global aligner (`align` from `lab2.py`, match `+2`, mismatch `-1`, gap `-2`).
   - `sp_score(alignment)`: computes the Sum-of-Pairs score (`gap-gap = 0`). Verified against the lecture exercise `GA-TT / GACTT / GA-TA` → **`14`**.
   - `column_entropy(column)`: computes Shannon entropy (in bits) per column, ignoring gaps. Verified against the lecture exercise `K, K, V, E` → **`1.5` bits**.
   - `conservation_score(alignment)`: computes the family conservation score as the mean of $\log_2(20) - H$ across all columns with **at most 50% gaps**.
   - Precomputed alignments and per-column metrics for all 21 families are cached to `data/RAD51_msa.json`.

3. **Task 3 · PPI Network & Centralities (`assignment1_network.py`)**
   - `generate_network(dataframe)`: constructs an undirected NetworkX graph weighted by STRING combined score.
   - `get_centralities(network_graph)`: computes all five Appendix B centrality measures for every protein: **Degree**, **Betweenness**, **Closeness**, **Eigenvector**, and **PageRank**.

4. **Task 5 · Interactive App Page (`assignment1_view.py`, merged into `lab1.py`)**
   - **PPI Network Information:** node/edge/density/average-partner cards, interactive Plotly network drawing (`RAD51` seed highlighted), and full STRING interaction table with combined `score` plus all 7 evidence channels (`escore`, `dscore`, `tscore`, `ascore`, `pscore`, `nscore`, `fscore`).
   - **Centrality Measures:** complete table of all 5 centralities alongside conservation scores and biological interpretations.
   - **MSA & Per-Column Conservation:** user-selectable protein dropdown displaying species count, alignment length, SP score, family conservation score, per-column conservation profile chart (marking >50% gap excluded columns), sequence alignment preview, and FASTA export.
   - **Analysis & Interpretation:** interactive scatter plot of conservation vs. any chosen centrality measure, Spearman rank correlation ($\rho$ and $p$-value) across all five measures, and a concise (<200 words) biological conclusion with two limitations explaining why the result may not generalize.

### Verified Assignment 1 Results (`RAD51` Network: 21 Nodes, 104 Edges)

| Centrality Measure | Spearman $\rho$ | $p$-value | Statistically Significant ($p < 0.05$) |
|--------------------|-----------------|-----------|----------------------------------------|
| Degree | `-0.1158` | `0.6172` | No |
| Betweenness | `-0.1371` | `0.5536` | No |
| Closeness | `-0.1158` | `0.6172` | No |
| Eigenvector | `-0.1111` | `0.6317` | No |
| PageRank | `-0.1065` | `0.6459` | No |

---

## Setup & Execution

### 1. Install dependencies
```bash
py -m pip install -r requirements.txt
```

### 2. Run the main integrated course app (Offline-ready)
Because `data/RAD51_data.json` and `data/RAD51_msa.json` are already saved on disk, the Assignment 1 page runs immediately **without internet access**:

```bash
py -m streamlit run lab1.py
```

Then open `http://localhost:8501` and use the top navigation bar to switch between **Lab 1**, **Lab 2**, and **Assignment 1**.

### 3. (Optional) Re-fetch data or re-verify Task 2 lecture exercises
```bash
# Verify lecture exercises (SP score = 14, Shannon entropy = 1.5 bits)
py assignment1_msa.py

# Re-download STRING & UniProt data (requires internet access)
py assignment1_data.py
```

---

## Project Structure

```text
lab1.py                  # Main course entry point (sticky nav bar for Lab 1, Lab 2 & Assignment 1) + Lab 1 page
lab2.py                  # Lab 2 page & pure-Python Needleman-Wunsch / Smith-Waterman engine + shared theme CSS
assignment1_data.py      # Task 1: STRING PPI + UniProt homolog retrieval & offline JSON caching
assignment1_msa.py       # Task 2: Centre-Star MSA (using lab2.align), SP score, Shannon entropy & conservation
assignment1_network.py   # Task 3: NetworkX PPI graph builder & 5 centrality measures
assignment1_view.py      # Task 5: Assignment 1 Streamlit UI, Plotly charts & Spearman correlation analysis
data/
  ├── RAD51_data.json    # Cached STRING interactions, 21 selected proteins, UniProt sequences & retrieval date
  └── RAD51_msa.json     # Cached 21 family MSAs, SP scores & per-column conservation statistics
requirements.txt         # Python package dependencies
README.md                # Project documentation and execution guide
```
