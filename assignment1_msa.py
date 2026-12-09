"""
SECB3103 Assignment 1 - Task 2: Multiple Sequence Alignment & Conservation
Implements Centre-Star MSA (using our own pure-Python Needleman-Wunsch pairwise
aligner from lab2.py), Sum-of-Pairs (SP) scoring, Shannon column entropy, and
family conservation scoring.
"""

import json
import math
import os
from collections import Counter

from lab2 import align

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _pairwise_score_and_align(seq_a, seq_b, match=2, mismatch=-1, gap=-2):
    """Run our own pure-Python Needleman-Wunsch global aligner from lab2.py."""
    res = align(seq_a, seq_b, mode="global", match=match, mismatch=mismatch, gap=gap)
    return res.score, res.aligned1, res.aligned2


def build_msa(sequences, match=2, mismatch=-1, gap=-2):
    """
    Centre-Star Multiple Sequence Alignment using our own Needleman-Wunsch aligner.

    Parameters
    ----------
    sequences : list[str]
        Unaligned protein sequences of one family.

    Returns
    -------
    list[str]
        Aligned sequences, all of equal length.
    """
    if not sequences:
        return []
    seqs = [str(s).strip().upper() for s in sequences]
    k = len(seqs)
    if k == 1:
        return list(seqs)

    # 1. Compute all-against-all pairwise global alignment scores
    pairwise = {}
    totals = [0] * k
    for i in range(k):
        for j in range(i + 1, k):
            score, aln_i, aln_j = _pairwise_score_and_align(seqs[i], seqs[j], match, mismatch, gap)
            pairwise[(i, j)] = (aln_i, aln_j)
            # Also store reverse orientation so any centre index can look up directly
            pairwise[(j, i)] = (aln_j, aln_i)
            totals[i] += score
            totals[j] += score

    # 2. Choose the centre sequence with the highest total pairwise score
    centre_idx = max(range(k), key=lambda idx: totals[idx])
    centre_seq = seqs[centre_idx]
    n_slots = len(centre_seq) + 1  # gap slots: before char 0, between chars, after last char

    # 3. Record gap counts in each slot of the centre sequence for every pairwise alignment
    slot_gaps_per_seq = {}
    max_slot_gaps = [0] * n_slots

    for j in range(k):
        if j == centre_idx:
            continue
        aln_c, aln_j = pairwise[(centre_idx, j)]
        slots = [[] for _ in range(n_slots)]
        slot_idx = 0
        for ch_c, ch_j in zip(aln_c, aln_j):
            if ch_c == "-":
                slots[slot_idx].append(ch_j)
            else:
                # Character in centre matched/mismatched with ch_j
                slots[slot_idx].append(("CHAR", ch_j))
                slot_idx += 1

        slot_gaps_per_seq[j] = slots
        for s_idx in range(n_slots):
            # Count how many gap insertions occurred in this slot before the residue
            gap_count = sum(1 for item in slots[s_idx] if not isinstance(item, tuple))
            if gap_count > max_slot_gaps[s_idx]:
                max_slot_gaps[s_idx] = gap_count

    # 4. Assemble the final MSA of equal length by padding each gap slot to max_slot_gaps
    aligned_all = [""] * k

    # Build centre sequence with max_slot_gaps
    centre_parts = []
    for s_idx in range(len(centre_seq)):
        centre_parts.append("-" * max_slot_gaps[s_idx])
        centre_parts.append(centre_seq[s_idx])
    centre_parts.append("-" * max_slot_gaps[len(centre_seq)])
    aligned_all[centre_idx] = "".join(centre_parts)

    # Build every other sequence aligned to the padded centre
    for j in range(k):
        if j == centre_idx:
            continue
        slots = slot_gaps_per_seq[j]
        parts = []
        for s_idx in range(n_slots):
            slot_items = slots[s_idx]
            inserted_chars = [item for item in slot_items if not isinstance(item, tuple)]
            char_items = [item[1] for item in slot_items if isinstance(item, tuple)]

            parts.extend(inserted_chars)
            pad_needed = max_slot_gaps[s_idx] - len(inserted_chars)
            if pad_needed > 0:
                parts.append("-" * pad_needed)
            parts.extend(char_items)
        aligned_all[j] = "".join(parts)

    return aligned_all


def sp_score(alignment, match=2, mismatch=-1, gap=-2):
    """
    Compute the Sum-of-Pairs (SP) score of a multiple sequence alignment.
    Pair of ('-', '-') contributes 0.
    """
    if not alignment or len(alignment) < 2:
        return 0
    length = len(alignment[0])
    n_seqs = len(alignment)
    total = 0

    for col in range(length):
        for i in range(n_seqs):
            a = alignment[i][col]
            for j in range(i + 1, n_seqs):
                b = alignment[j][col]
                if a == "-" and b == "-":
                    continue
                elif a == "-" or b == "-":
                    total += gap
                elif a == b:
                    total += match
                else:
                    total += mismatch
    return total


def column_entropy(column):
    """
    Compute Shannon entropy (in bits) of one alignment column, ignoring gaps ('-').
    Returns 0.0 if there are no non-gap residues.
    """
    residues = [ch for ch in column if ch != "-"]
    total = len(residues)
    if total == 0:
        return 0.0
    counts = Counter(residues)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def per_column_conservation(alignment):
    """
    Return a list of dicts with per-column gap fraction, entropy, and conservation
    (log2(20) - entropy) for every column in the alignment.
    """
    if not alignment:
        return []
    n_seqs = len(alignment)
    length = len(alignment[0])
    max_ent = math.log2(20)
    results = []

    for col_idx in range(length):
        col = [seq[col_idx] for seq in alignment]
        gap_frac = sum(1 for ch in col if ch == "-") / n_seqs
        ent = column_entropy(col)
        cons = max_ent - ent
        results.append({
            "column": col_idx + 1,
            "gap_fraction": gap_frac,
            "entropy_bits": ent,
            "conservation": cons,
            "included": gap_frac <= 0.5,
        })
    return results


def conservation_score(alignment):
    """
    Return one conservation value for the family:
    the mean of (log2(20) - entropy) over columns with at most 50% gaps.
    """
    if not alignment:
        return 0.0
    cols = per_column_conservation(alignment)
    valid = [c["conservation"] for c in cols if c["included"]]
    if not valid:
        return 0.0
    return sum(valid) / len(valid)


def msa_cache_path(seed_protein):
    os.makedirs(DATA_DIR, exist_ok=True)
    return os.path.join(DATA_DIR, f"{seed_protein.upper()}_msa.json")


def run_and_cache_all_msa(seed_protein="RAD51", data_payload=None):
    """
    Run build_msa, sp_score, and conservation_score for all 21 families
    and save the computed results to disk.
    """
    if data_payload is None:
        from assignment1_data import load_cached_data
        data_payload = load_cached_data(seed_protein)
        if data_payload is None:
            raise FileNotFoundError(f"No cached Task 1 data found for {seed_protein}")

    families = data_payload["families"]
    msa_results = {}

    for gene, species_map in families.items():
        # Order: human (9606) first, then remaining species sorted by taxon id
        ordered_tids = sorted(species_map.keys(), key=lambda t: (t != "9606", int(t)))
        labels = [species_map[tid]["species_label"] for tid in ordered_tids]
        seqs = [species_map[tid]["sequence"] for tid in ordered_tids]

        aligned = build_msa(seqs)
        sp = sp_score(aligned)
        cons = conservation_score(aligned)
        col_stats = per_column_conservation(aligned)

        msa_results[gene] = {
            "gene": gene,
            "num_sequences": len(seqs),
            "alignment_length": len(aligned[0]) if aligned else 0,
            "species_labels": labels,
            "taxon_ids": ordered_tids,
            "aligned_sequences": aligned,
            "sp_score": sp,
            "conservation_score": cons,
            "column_stats": col_stats,
        }
        print(f"  [MSA] {gene:10s} | seqs={len(seqs)} | len={len(aligned[0]):4d} | "
              f"SP={sp:8d} | conservation={cons:.4f}")

    out_path = msa_cache_path(seed_protein)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(msa_results, f, indent=2)
    print(f"[Task 2] Saved all 21 MSAs to {out_path}")
    return msa_results


def load_cached_msa(seed_protein="RAD51"):
    path = msa_cache_path(seed_protein)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    # Verify against lecture exercises
    ex_sp = sp_score(["GA-TT", "GACTT", "GA-TA"])
    print(f"Lecture SP exercise: {ex_sp} (expected 14)")
    assert ex_sp == 14, f"Expected 14, got {ex_sp}"

    ex_ent = column_entropy(["K", "K", "V", "E"])
    print(f"Lecture entropy exercise: {ex_ent} (expected 1.5)")
    assert abs(ex_ent - 1.5) < 1e-9, f"Expected 1.5, got {ex_ent}"

    print("Lecture exercises PASSED!")
