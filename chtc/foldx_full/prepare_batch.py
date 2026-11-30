#!/usr/bin/env python3
"""DAG PRE script for BATCH_<k>:   prepare_batch.py <k> [--force]

Takes genes with batch_order in ((k-1)*GENES_PER_BATCH, k*GENES_PER_BATCH], downloads and
cleans each structure, writes its mutation lists (chunk size from plan.json, i.e. from the
pilot timing), and writes batch_<k>.dag. Genes whose structure can't be prepared are
skipped and listed in batches/batch_<k>_skipped.csv (check.py counts them).

Already prepared batches are left alone (so a resumed DAG doesn't redo them) unless --force.
"""
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import config as C
import foldx_lib as F


def main():
    k = int(sys.argv[1])
    force = "--force" in sys.argv
    T = C.TOP
    done = os.path.join(T, "batches", f"batch_{k}.json")
    if os.path.exists(done) and not force:
        print(f"batch {k} already prepared")
        return 0
    plan = json.load(open(os.path.join(T, "plan.json")))
    lo, hi = (k - 1) * C.GENES_PER_BATCH, k * C.GENES_PER_BATCH
    genes = [g for g in F.read_genes() if lo < int(g["batch_order"]) <= hi]
    prot = F.read_proteins()

    def one(g):
        try:
            info = F.prepare_gene(g, prot[g["uniprot"]], os.path.join(T, "genes", g["uniprot"]),
                                  lambda n: F.chunk_size_for(n, plan))
            return info, None
        except Exception as e:  # recorded, not fatal
            return None, f"{type(e).__name__}: {e}"

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=C.PREP_THREADS) as ex:
        results = list(ex.map(one, genes))
    infos = [i for i, _ in results if i]
    skipped = [(g["uniprot"], g["pdb_id"], err) for g, (i, err) in zip(genes, results) if err]
    with open(os.path.join(T, "batches", f"batch_{k}_skipped.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uniprot", "pdb_id", "reason"])
        w.writerows(skipped)
    F.write_batch_dag(os.path.join(T, f"batch_{k}.dag"), infos, f"batch {k}")
    jobs = sum(1 + i["n_chunks"] for i in infos)
    muts = sum(i["n_mutations"] for i in infos)
    json.dump({"batch": k, "genes": [i["uniprot"] for i in infos], "n_skipped": len(skipped),
               "n_jobs": jobs, "n_mutations": muts, "prepared": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(done, "w"), indent=1)
    print(f"batch {k}: {len(infos)} genes prepared, {len(skipped)} skipped, {muts} mutations, "
          f"{jobs} jobs ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
