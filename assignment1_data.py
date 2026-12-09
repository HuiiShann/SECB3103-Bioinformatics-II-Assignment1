"""
SECB3103 Assignment 1 - Task 1: Data Retrieval & Local Caching
Retrieves protein-protein interaction (PPI) data from STRING and reviewed
homologous protein sequences from UniProt, then saves all responses to disk
with the retrieval date so the app can run completely offline.
"""

import json
import os
import time
from datetime import datetime
import pandas as pd
import requests

STRING_BASE = "https://string-db.org/api/json"
UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"
CALLER_ID = "secb3103_rad51_app"

# The 8 required species and their NCBI Taxonomy IDs
TARGET_SPECIES = {
    9606: "Human (Homo sapiens)",
    10090: "Mouse (Mus musculus)",
    10116: "Rat (Rattus norvegicus)",
    9913: "Bovine (Bos taurus)",
    9031: "Chicken (Gallus gallus)",
    8355: "African clawed frog (Xenopus laevis)",
    7955: "Zebrafish (Danio rerio)",
    7227: "Fruit fly (Drosophila melanogaster)",
}

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def retrieve_ppi_string(target_protein, required_score=700, limit=250):
    """
    Retrieve human interaction partners of target_protein from STRING
    with a combined score >= required_score / 1000, sorted highest score first.
    """
    params = {
        "identifiers": target_protein, #RAD51
        "species": 9606, #human taxonomy ID
        "required_score": required_score, #minimum combined score = 0.7
        "limit": limit, #max number of partners = 250
        "caller_identity": CALLER_ID, #any short string
    }
    resp = requests.get(f"{STRING_BASE}/interaction_partners", params=params, timeout=30)
    resp.raise_for_status()
    records = resp.json()
    time.sleep(1.0)  # Respect STRING API rate limit (1 request/sec)

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    # Keep STRING's original tie order while ensuring descending score
    if "score" in df.columns:
        df = df.sort_values(by="score", ascending=False, kind="mergesort").reset_index(drop=True)
    return df


def _fetch_uniprot_family(gene_name):
    """
    Query UniProt for reviewed (Swiss-Prot) entries matching exact gene_name
    across the 8 target species.
    Returns a dict: {taxon_id: {"accession": ..., "organism": ..., "gene": ..., "sequence": ...}}
    """
    taxon_filter = " OR ".join(f"taxonomy_id:{tid}" for tid in TARGET_SPECIES)
    query = f"(gene_exact:{gene_name}) AND (reviewed:true) AND ({taxon_filter})"
    params = {
        "query": query,
        "fields": "accession,gene_names,organism_id,organism_name,sequence",
        "format": "json",
        "size": 50,
    }
    resp = requests.get(UNIPROT_SEARCH, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    time.sleep(0.35)

    family = {}
    for entry in data.get("results", []):
        org = entry.get("organism", {})
        tid = org.get("taxonId")
        if tid not in TARGET_SPECIES or tid in family:
            continue

        # Verify primary gene name matches (case-insensitive)
        genes = entry.get("genes", [])
        primary_gene = ""
        if genes and "geneName" in genes[0]:
            primary_gene = genes[0]["geneName"].get("value", "")
        if primary_gene.upper() != gene_name.upper():
            continue

        seq = entry.get("sequence", {}).get("value", "")
        if not seq:
            continue

        family[tid] = {
            "taxon_id": tid,
            "species_label": TARGET_SPECIES[tid],
            "organism_name": org.get("scientificName", TARGET_SPECIES[tid]),
            "accession": entry.get("primaryAccession", ""),
            "gene": primary_gene,
            "sequence": seq,
            "length": len(seq),
        }
    return family


def retrieve_network_string(protein_list, required_score=700):
    """
    Retrieve all STRING interactions among the given list of proteins
    at the specified combined score cut-off (700 = 0.7).
    """
    identifiers = "%0d".join(protein_list)
    url = (
        f"{STRING_BASE}/network"
        f"?identifiers={identifiers}"
        f"&species=9606"
        f"&required_score={required_score}"
        f"&caller_identity={CALLER_ID}"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    records = resp.json()
    time.sleep(1.0)

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def cache_path(seed_protein):
    os.makedirs(DATA_DIR, exist_ok=True)
    return os.path.join(DATA_DIR, f"{seed_protein.upper()}_data.json")


def fetch_and_save_all(seed_protein="RAD51", max_partners=20):
    """
    Full Task 1 pipeline:
    1. Fetch interaction partners for seed_protein from STRING (score >= 0.7).
    2. Filter down the list to keep the first 20 partners with:
       - reviewed UniProt entry with the same gene name in >= 3 of the 8 species
       - human sequence length <= 1000 residues
    3. Fetch reviewed sequences for the seed + 20 partners (21 families).
    4. Fetch all STRING interactions among those 21 proteins.
    5. Save everything to disk with the retrieval date.
    """
    seed = seed_protein.strip().upper()
    print(f"[Task 1] Fetching STRING partners for seed protein: {seed}...")
    partners_df = retrieve_ppi_string(seed, required_score=700, limit=250)
    if partners_df.empty:
        raise RuntimeError(f"No STRING partners found for {seed}")

    print(f"[Task 1] Fetching UniProt family for seed: {seed}...")
    seed_family = _fetch_uniprot_family(seed)
    if 9606 not in seed_family:
        raise RuntimeError(f"Human reviewed UniProt entry not found for seed {seed}")

    families = {seed: seed_family}
    selected_partners = []
    skipped_log = []

    for _, row in partners_df.iterrows():
        if len(selected_partners) >= max_partners:
            break

        name_a = str(row.get("preferredName_A", "")).strip()
        name_b = str(row.get("preferredName_B", "")).strip()
        partner = name_b if name_a.upper() == seed else name_a
        if not partner or partner.upper() == seed or partner in families:
            continue

        fam = _fetch_uniprot_family(partner)
        human_entry = fam.get(9606)
        if human_entry is None:
            skipped_log.append((partner, "No reviewed human UniProt entry"))
            continue
        if human_entry["length"] > 1000:
            skipped_log.append((partner, f"Human length {human_entry['length']} > 1000 aa"))
            continue
        if len(fam) < 3:
            skipped_log.append((partner, f"Only {len(fam)} of 8 species found (< 3)"))
            continue

        families[partner] = fam
        selected_partners.append({
            "gene": partner,
            "string_score": float(row.get("score", 0.0)),
            "species_count": len(fam),
            "human_length": human_entry["length"],
            "human_accession": human_entry["accession"],
        })
        print(f"  + [{len(selected_partners):2d}/{max_partners}] {partner:10s} | "
              f"score={row.get('score'):.3f} | species={len(fam)}/8 | len={human_entry['length']} aa")

    if len(selected_partners) < max_partners:
        raise RuntimeError(
            f"Only found {len(selected_partners)} qualifying partners (needed {max_partners}). "
            f"Try increasing STRING limit."
        )

    proteins_21 = [seed] + [p["gene"] for p in selected_partners]
    print(f"[Task 1] Fetching STRING network among all {len(proteins_21)} proteins...")
    network_df = retrieve_network_string(proteins_21, required_score=700)

    payload = {
        "seed_protein": seed,
        "retrieval_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "proteins_21": proteins_21,
        "selected_partners": selected_partners,
        "skipped_partners": skipped_log,
        "partners_all_raw": partners_df.to_dict(orient="records"),
        "network_interactions": network_df.to_dict(orient="records"),
        "families": {
            gene: {str(tid): info for tid, info in fam.items()}
            for gene, fam in families.items()
        },
    }

    out_file = cache_path(seed)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[Task 1] Saved all data to {out_file} (date: {payload['retrieval_date']})")
    return payload


def load_cached_data(seed_protein="RAD51"):
    """Load saved Task 1 data from disk (no network access)."""
    path = cache_path(seed_protein)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    fetch_and_save_all("RAD51", max_partners=20)
