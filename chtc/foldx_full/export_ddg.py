#!/usr/bin/env python3
"""Pack the per-gene FoldX results into one table per batch, small enough for GitHub.

  python3 export_ddg.py [--src DIR] [--out DIR]

--src: folder with genes/<uniprot>/{ddg.csv,gene.json} and batches/batch_<k>.json
       (default: this folder on ap2001; on the Mac, results/ after unpacking)
--out: default <src>/export

Writes, for every batch whose genes all have ddg.csv:
  ddg_batch_<k>.csv.gz  one row per mutation: uniprot, mutation (UniProt numbering),
                        uniprot_position, structure_position, wt_aa, mut_aa,
                        ddg and sd (kcal/mol; mean and SD over BuildModel runs)
  structures.csv        one row per gene: structure actually used (may be a fallback),
                        residues kept/removed, identity to UniProt, mutation and chunk counts
"""
import argparse
import csv
import gzip
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
STRUCT_FIELDS = ["uniprot", "batch", "pdb_id", "chain_id", "fallback_structure", "structure_residues",
                 "residues_removed", "identity", "n_mutations", "n_chunks", "chunk_size"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=HERE)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or os.path.join(a.src, "export")
    os.makedirs(out, exist_ok=True)
    structs = []
    k = 1
    while os.path.exists(os.path.join(a.src, "batches", f"batch_{k}.json")):
        genes = json.load(open(os.path.join(a.src, "batches", f"batch_{k}.json")))["genes"]
        done = [u for u in genes if os.path.exists(os.path.join(a.src, "genes", u, "ddg.csv"))]
        if len(done) < len(genes):
            print(f"batch {k}: {len(done)}/{len(genes)} genes collected; skipped (not checked yet)")
            k += 1
            continue
        n = 0
        path = os.path.join(out, f"ddg_batch_{k}.csv.gz")
        with gzip.open(path, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["uniprot", "mutation", "uniprot_position", "structure_position", "wt_aa", "mut_aa",
                        "ddg", "sd"])
            for u in sorted(done):
                for r in csv.DictReader(open(os.path.join(a.src, "genes", u, "ddg.csv"))):
                    w.writerow([u, r["mutation"], r["uniprot_position"], r["structure_position"], r["wt_aa"],
                                r["mut_aa"], r["ddg"], r["sd"]])
                    n += 1
                info = json.load(open(os.path.join(a.src, "genes", u, "gene.json")))
                info["batch"] = k
                structs.append({f: info.get(f, "") for f in STRUCT_FIELDS})
        print(f"batch {k}: {len(done)} genes, {n:,} mutations -> {path} "
              f"({os.path.getsize(path) / 1e6:.1f} MB)")
        k += 1
    with open(os.path.join(out, "structures.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=STRUCT_FIELDS)
        w.writeheader()
        w.writerows(structs)
    print(f"{len(structs)} genes -> {os.path.join(out, 'structures.csv')}")


if __name__ == "__main__":
    main()
