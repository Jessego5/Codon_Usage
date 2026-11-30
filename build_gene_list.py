"""Build the full FoldX gene list (all genes, no sampling).

Scope (agreed with Gustavo, Nov 2026): every gene in data/genes_info_clean.csv.gz with
  pdb_count > 0, an X-ray or cryo-EM structure listed in `methods`, and 50-500 aa.
Membrane status and expression are recorded as columns, not used as filters.

For each gene, PDBe (SIFTS best_structures) is asked for its structures, and the
X-ray/cryo-EM chain with the highest coverage of the UniProt sequence (then the
best resolution) is chosen as the FoldX input. Coverage and resolution are
columns, not cutoffs. Genes with no X-ray/cryo-EM chain in PDBe are kept with
structure_found = False.

batch_order is a random permutation (seed 2026): run genes in increasing
batch_order, so every batch is a random subset of the whole list.

Outputs
  data/foldx_all_genes.csv
  data/pdbe_cache/    cached API responses (shared with select_foldx_genes.py)
"""
import csv
import gzip
import os
import random
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor

from select_foldx_genes import CACHE, OUR_GENES, fetch_json, API, to_float

csv.field_size_limit(sys.maxsize)

SRC = "data/genes_info_clean.csv.gz"
OUT = "data/foldx_all_genes.csv"
BATCH_SEED = 2026
MIN_AA, MAX_AA = 50, 500
MEMBRANE_GO = ("GO:0016021", "GO:0005886")

STOPS = {"TAA", "TAG", "TGA"}
BASES = "TCAG"
AA_TABLE = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TO_AA = {a + b + c: AA_TABLE[16 * i + 4 * j + k]
               for i, a in enumerate(BASES) for j, b in enumerate(BASES) for k, c in enumerate(BASES)}
AA_TO_CODONS = {}
for codon, aa in CODON_TO_AA.items():
    AA_TO_CODONS.setdefault(aa, []).append(codon)


def reachable(aa0):
    """amino acids reachable by one nt change from any synonymous codon of aa0
    (same definition as stability/mutations.py)"""
    out = set()
    for c in AA_TO_CODONS[aa0]:
        for p in range(3):
            for b in "ACGT":
                if b != c[p]:
                    aa = CODON_TO_AA[c[:p] + b + c[p + 1:]]
                    if aa not in ("*", aa0):
                        out.add(aa)
    return len(out)


N_REACH = {aa: reachable(aa) for aa in AA_TO_CODONS if aa != "*"}


def best_chain(uniprot):
    data = fetch_json(f"{API}/mappings/best_structures/{uniprot}", f"best_{uniprot}.json")
    hits = [s for s in data.get(uniprot, [])
            if s.get("experimental_method", "").lower().startswith(("x-ray", "electron"))]
    if not hits:
        return None
    # unknown resolution sorts last
    return sorted(hits, key=lambda s: (-s.get("coverage", 0), s.get("resolution") or 99))[0]


def n_protein_entities(pdb_id):
    data = fetch_json(f"{API}/pdb/entry/molecules/{pdb_id}", f"mol_{pdb_id}.json")
    return sum(1 for m in data.get(pdb_id, []) if m.get("molecule_type", "").startswith("polypeptide"))


def evaluate(g):
    h = best_chain(g["uniprotswissprot"])
    return g, h, (n_protein_entities(h["pdb_id"]) if h else None)


def main():
    os.makedirs(CACHE, exist_ok=True)
    with gzip.open(SRC, "rt", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        rows = list(reader)
    tissues = cols[cols.index("cds") + 1:]

    pool = []
    for g in rows:
        aa = len(g["cds"]) // 3 - 1
        if not ((to_float(g["pdb_count"]) or 0) > 0
                and ("X-ray" in g["methods"] or "Electron" in g["methods"])
                and MIN_AA <= aa <= MAX_AA and g["uniprotswissprot"]):
            continue
        vals = [v for v in (to_float(g[t]) for t in tissues) if v is not None]
        g["aa_length"] = aa
        g["protein"] = "".join(CODON_TO_AA[g["cds"][i:i + 3]] for i in range(0, len(g["cds"]) - 3, 3))
        g["median_tpm"] = statistics.median(vals) if vals else None
        g["max_tpm"] = max(vals) if vals else None
        g["membrane_go"] = any(t in g["go_ids"] for t in MEMBRANE_GO)
        pool.append(g)
    print(f"{len(pool)} genes in scope; querying PDBe (cached responses are reused)")

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(evaluate, pool))

    order = list(range(1, len(pool) + 1))
    random.Random(BATCH_SEED).shuffle(order)

    fields = ["batch_order", "uniprot", "gene_label", "ensembl_gene_id", "ensembl_transcript_id",
              "aa_length", "median_tpm", "max_tpm", "membrane_go", "pdb_count", "structure_found",
              "pdb_id", "chain_id", "method", "resolution", "coverage", "unp_start", "unp_end",
              "n_protein_entities", "n_mutations_all", "n_mutations_covered", "earlier_gene"]
    out = []
    for (g, h, n), rank in zip(results, order):
        prot = g["protein"]
        covered = prot[h["unp_start"] - 1:h["unp_end"]] if h else ""
        out.append({
            "batch_order": rank,
            "uniprot": g["uniprotswissprot"],
            "gene_label": OUR_GENES.get(g["uniprotswissprot"], ""),
            "ensembl_gene_id": g["ensembl_gene_id"],
            "ensembl_transcript_id": g["ensembl_transcript_id"],
            "aa_length": g["aa_length"],
            "median_tpm": round(g["median_tpm"], 3) if g["median_tpm"] is not None else "",
            "max_tpm": round(g["max_tpm"], 3) if g["max_tpm"] is not None else "",
            "membrane_go": g["membrane_go"],
            "pdb_count": int(to_float(g["pdb_count"])),
            "structure_found": h is not None,
            "pdb_id": h["pdb_id"] if h else "",
            "chain_id": h["chain_id"] if h else "",
            "method": h["experimental_method"] if h else "",
            "resolution": h.get("resolution", "") if h else "",
            "coverage": h.get("coverage", "") if h else "",
            "unp_start": h["unp_start"] if h else "",
            "unp_end": h["unp_end"] if h else "",
            "n_protein_entities": n if n is not None else "",
            "n_mutations_all": sum(N_REACH[a] for a in prot),
            "n_mutations_covered": sum(N_REACH[a] for a in covered),
            "earlier_gene": g["uniprotswissprot"] in OUR_GENES,
        })
    out.sort(key=lambda r: r["batch_order"])
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)

    found = [r for r in out if r["structure_found"]]
    print(f"wrote {len(out)} genes to {OUT}")
    print(f"structure found: {len(found)}; none in PDBe: {len(out) - len(found)}")
    print(f"membrane_go TRUE: {sum(r['membrane_go'] for r in out)}")
    print(f"mutations, all positions: {sum(r['n_mutations_all'] for r in out):,}; "
          f"covered positions: {sum(r['n_mutations_covered'] for r in found):,}")


if __name__ == "__main__":
    main()
