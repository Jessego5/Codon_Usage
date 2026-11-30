#!/usr/bin/env python3
"""Run on the Mac from the project root before copying foldx_full to CHTC:
  python3 chtc/foldx_full/make_inputs.py

Writes chtc/foldx_full/inputs/:
  foldx_all_genes.csv  data/foldx_all_genes.csv plus pdb_start (SIFTS start of the chosen chain)
  proteins.tsv         uniprot <tab> protein sequence (translated CDS, no stop)
  pilot_genes.csv      the 3 pilot genes from chtc/foldx_pilot/pilot_genes.csv
"""
import csv
import gzip
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "chtc", "foldx_full", "inputs")
sys.path.insert(0, ROOT)
from build_gene_list import CODON_TO_AA  # noqa: E402

csv.field_size_limit(sys.maxsize)
os.makedirs(OUT, exist_ok=True)

rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "foldx_all_genes.csv"))))
for r in rows:
    hits = json.load(open(os.path.join(ROOT, "data", "pdbe_cache", f"best_{r['uniprot']}.json")))[r["uniprot"]]
    h = [x for x in hits if x["pdb_id"] == r["pdb_id"] and x["chain_id"] == r["chain_id"]
         and str(x["unp_start"]) == r["unp_start"]][0]
    r["pdb_start"] = h["start"]
with open(os.path.join(OUT, "foldx_all_genes.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

# up to 5 X-ray/cryo-EM chains per gene, best first (coverage, then resolution), so the run can
# fall back to the next structure when the best one is a fusion/chimera or doesn't line up
cands = {}
for r in rows:
    hits = json.load(open(os.path.join(ROOT, "data", "pdbe_cache", f"best_{r['uniprot']}.json")))[r["uniprot"]]
    hits = [h for h in hits if h.get("experimental_method", "").lower().startswith(("x-ray", "electron"))]
    hits.sort(key=lambda s: (-s.get("coverage", 0), s.get("resolution") or 99))
    seen, keep = set(), []
    for h in hits:
        if h["pdb_id"] in seen:  # one chain per entry; other chains are usually copies
            continue
        seen.add(h["pdb_id"])
        keep.append({k: h.get(k) for k in ("pdb_id", "chain_id", "unp_start", "unp_end", "start",
                                            "coverage", "resolution", "experimental_method")})
        if len(keep) == 5:
            break
    cands[r["uniprot"]] = keep
json.dump(cands, open(os.path.join(OUT, "candidates.json"), "w"))

wanted = {r["uniprot"] for r in rows}
n = 0
with gzip.open(os.path.join(ROOT, "data", "genes_info_clean.csv.gz"), "rt", newline="") as fin, \
        open(os.path.join(OUT, "proteins.tsv"), "w") as fout:
    for r in csv.DictReader(fin):
        if r["uniprotswissprot"] in wanted:
            s = r["cds"]
            fout.write(r["uniprotswissprot"] + "\t" +
                       "".join(CODON_TO_AA[s[i:i + 3]] for i in range(0, len(s) - 3, 3)) + "\n")
            n += 1
shutil.copy2(os.path.join(ROOT, "chtc", "foldx_pilot", "pilot_genes.csv"), OUT)
print(f"wrote {len(rows)} genes, {n} proteins, pilot list to {OUT}")
