#!/usr/bin/env python3
"""Progress overview, safe to run any time on ap2001:   python3 status.py"""
import glob
import json
import os

import config as C

T = C.TOP
print("check history (reports/summary.txt):")
s = os.path.join(T, "reports", "summary.txt")
print(open(s).read().rstrip() if os.path.exists(s) else "  no checks yet")
if os.path.exists(os.path.join(T, "plan.json")):
    p = json.load(open(os.path.join(T, "plan.json")))
    print(f"\ntiming plan ({p.get('source')}): s/mutation = {p['a']:.4g} * residues^{p['b']:.2f}; "
          f"pilot estimate {p.get('estimated_cpu_hours', 0):,.0f} CPU hours")
print("\nbatches:")
for meta_path in sorted(glob.glob(os.path.join(T, "batches", "batch_*.json")),
                        key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0])):
    m = json.load(open(meta_path))
    done = sum(len(glob.glob(os.path.join(T, "genes", u, "results", "chunk_*.tar.gz"))) for u in m["genes"])
    chunks = m["n_jobs"] - len(m["genes"])
    print(f"  batch {m['batch']}: {len(m['genes'])} genes, {m['n_mutations']:,} mutations, "
          f"{done}/{chunks} chunks returned")
# old rescue files stay after a resume, so "stopped" = DAGMan not running and the last check failed
summary = os.path.join(T, "reports", "summary.txt")
last = open(summary).read().strip().splitlines()[-1:] if os.path.exists(summary) else []
running = os.path.exists(os.path.join(T, "top.dag.lock"))
if running:
    print("\nDAGMan is running (top.dag.lock present)")
elif last and "PROBLEM" in last[0]:
    print("\nthe chain stopped at the last check; read the latest report in reports/, fix, then resume with: "
          "condor_submit_dag top.dag")
elif os.path.exists(os.path.join(T, "top.dag.dagman.out")):
    print("\nDAGMan is not running and the last check passed: finished (or removed by hand)")
print("\nlive jobs:  condor_q -dag -nobatch | tail")
