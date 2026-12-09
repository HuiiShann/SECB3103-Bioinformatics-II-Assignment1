# Bioinformatics II - Lab Portfolio

**Student Name:** Tan Hui Shan  
**Course:** Bioinformatics II  
**Technology Stack:** Python 3.14, Streamlit, Biopython, Pandas, Plotly

Two Python files, one per lab: `lab1.py` is the entry point (Lab 1 page plus the sticky bar
that switches to Lab 2), and `lab2.py` holds the Lab 2 page. Run `lab1.py` for both.

---

## Lab 1: Retrieval and Basic Analysis of Protein Sequences

### Objective
Retrieve protein sequence data from NCBI Entrez / UniProt and analyse its basic
physicochemical properties with Biopython's `ProteinAnalysis`.

### Features
- **NCBI Entrez integration:** fetches FASTA records and parses them into `SeqRecord` objects.
- **Physicochemical properties:** sequence length, molecular weight (Da and kDa), isoelectric point, amino acid composition and percentage.
- **Visualisation:** residue frequency bar chart and a detailed abundance table.
- **Hover bubbles:** each metric card explains its formula and biological meaning.
- **Lasting state:** a retrieved record survives tab switches.

---

## Lab 2: Pairwise Sequence Alignment

### Objective
Align two biological sequences with the classic dynamic programming algorithms,
implement both from scratch, and explain every number in the result.

## Features

- **Two algorithms:** Needleman-Wunsch (global) and Smith-Waterman (local), selected from a segmented control.
- **Custom scoring:** Match score, mismatch penalty and linear gap penalty sliders, applied live to both algorithms.
- **From-scratch constraint honoured:** the alignment engine inside `lab2.py` uses only the Python standard library. No Biopython, `Bio.Align`, `pairwise2`, `parasail` or any other alignment library is involved.
- **Results:** Final score, aligned length, identity %, gap and mismatch counts, plus the full aligned block with a visual midline.
- **DP matrix:** Full `(n+1) x (m+1)` matrix with residue-labelled headers, initialised gap row and column, chosen-move arrows, and the optimal backtrace highlighted.
- **Hover bubbles:**
  - DP cells show `(i, j)`, the two residues compared, the diagonal / up / left candidate scores, the chosen move and whether the cell lies on the optimal path.
  - Aligned columns show the column index, both positions, match / mismatch / gap status and the exact score contribution.
  - Metric cards and scoring chips explain their formulas and biological meaning.
- **Extras:** Step-by-step traceback table, copyable alignment text, pseudocode for the active algorithm, and CSV / FASTA downloads.
- **Presets:** GATTACA vs GCATGCU, AGTACGCA vs TATGC, and the protein pair HEAGAWGHEE vs PAWHEAE.

## Verified results

The engine was checked during development in three ways:

| Case | Mode | Scoring | Expected | Result |
|------|------|---------|----------|--------|
| GATTACA vs GCATGCU | Global | +1 / -1 / -1 | 0 | 0 |
| AGTACGCA vs TATGC | Local | +1 / -1 / -1 | 3 | 3 |
| GATTACA vs GCATGCU | Global | +2 / -1 / -2 | 2 | 2 |

The local expectation of 3 is hand-checkable: the best common order is T-A-G-C, and the
window TACGC vs TATGC gives four matches minus one mismatch. Five matches is impossible
because TATGC contains two T residues and AGTACGCA has no second T after its first A.

It was also checked with 400 randomised global and 400 randomised local alignments against an
independent exhaustive brute-force optimum, with every matrix cell verified against its
recurrence and every traceback path confirmed contiguous and re-scoring exactly to the
reported score.

## Setup & Execution

### 1. Install dependencies
```bash
py -m pip install -r requirements.txt
```

### 2. Run the app

```bash
py -m streamlit run lab1.py
```

Then open `http://localhost:8501`. The top bar switches between the two labs.

Lab 2 also runs on its own:

```bash
py -m streamlit run lab2.py
```

## Project structure

```
lab1.py              # Lab 1 page + entry point (brand, sticky Lab 1 / Lab 2 bar)
lab2.py              # Lab 2 page: alignment engine, traceback, matrix and hover UI
requirements.txt     # Python package requirements
README.md            # Documentation and instructions
```

## Algorithm notes

Global (Needleman-Wunsch):

```
F(0, j) = j * gap        F(i, 0) = i * gap
F(i, j) = max( F(i-1, j-1) + s(a_i, b_j),
               F(i-1, j)   + gap,
               F(i,   j-1) + gap )
```

Local (Smith-Waterman):

```
F(0, j) = 0              F(i, 0) = 0
F(i, j) = max( 0, F(i-1, j-1) + s(a_i, b_j),
               F(i-1, j)   + gap,
               F(i,   j-1) + gap )
```

Both run in `O(n * m)` time and space. Ties resolve diagonal, then up, then left, so results
are deterministic and reproducible.
