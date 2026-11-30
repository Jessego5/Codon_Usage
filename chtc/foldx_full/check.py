#!/usr/bin/env python3
"""DAG PRE script for the CHECK nodes:   check.py pilot   |   check.py <k>

Exit 0 lets the chain continue; exit 1 stops it (DAGMan writes a rescue file, and
`condor_submit_dag top.dag` resumes from here after a fix). Every run writes a report to
reports/ and appends a one-line summary to reports/summary.txt.

pilot:  every pilot job finished, ddG values look sane, timing measured; fits seconds per
        mutation vs structure size, writes plan.json (chunk sizes for the full run) and
        stops if the full run would exceed MAX_TOTAL_CPU_HOURS.
<k>:    collects batch k into genes/<g>/ddg.csv, counts skipped genes and failed chunks,
        checks ddG values, refits the timing with everything measured so far.
"""
import csv
import json
import os
import sys
import time

import config as C
import foldx_lib as F

T = C.TOP


def timing_points(base, uids):
    """[(structure residues, CPU s per mutation)] for genes with all chunks timed"""
    pts = []
    for uid in uids:
        d = os.path.join(T, base, uid)
        if not os.path.exists(os.path.join(d, "gene.json")):
            continue
        info = json.load(open(os.path.join(d, "gene.json")))
        cpu = F.cpu_by_node(os.path.join(d, "condor.log"))
        per_chunk = {}
        for r in csv.DictReader(open(os.path.join(d, "chunks.csv"))):
            per_chunk[r["chunk"]] = per_chunk.get(r["chunk"], 0) + 1
        s = [cpu.get(f"B_{uid}_{c}") for c in per_chunk]
        if all(x is not None for x in s) and sum(s) > 0:
            pts.append((info["structure_residues"], sum(s) / sum(per_chunk.values())))
    return pts


def estimate_hours(plan):
    """CPU hours for every gene in the list, from the timing fit"""
    total = 0.0
    for g in F.read_genes():
        res = max(1, round(int(g["aa_length"]) * float(g["coverage"] or 1)))
        total += int(g["n_mutations_covered"]) * plan["a"] * res ** plan["b"]
    return total / 3600


def finish(stage, ok, lines):
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    status = "OK, continuing" if ok else "PROBLEM, chain stopped"
    path = os.path.join(T, "reports", f"check_{stage}.txt")
    with open(path, "w") as f:
        f.write(f"check {stage} at {stamp}: {status}\n\n" + "\n".join(lines) + "\n")
    with open(os.path.join(T, "reports", "summary.txt"), "a") as f:
        f.write(f"{stamp}  check {stage}: {status}  ({path})\n")
    print(open(path).read())
    return 0 if ok else 1


def check_genes(base, uids):
    problems, lines, ddgs, failed_genes, chunks_total, chunks_missing = [], [], [], [], 0, 0
    for uid in uids:
        d = os.path.join(T, base, uid)
        wt = os.path.join(d, "repaired", "wt_r3.pdb")
        if not os.path.exists(wt) or os.path.getsize(wt) == 0:
            failed_genes.append((uid, "RepairPDB failed"))
            continue
        n_exp, n_found, missing = F.collect_gene(d)
        n_chunks = len({r["chunk"] for r in csv.DictReader(open(os.path.join(d, "chunks.csv")))})
        chunks_total += n_chunks
        chunks_missing += len(missing)
        if n_found == 0:
            failed_genes.append((uid, "no BuildModel results"))
        if os.path.exists(os.path.join(d, "ddg.csv")):
            ddgs += [float(r["ddg"]) for r in csv.DictReader(open(os.path.join(d, "ddg.csv")))]
        for e in os.listdir(os.path.join(d, "logs")):  # keep only non-empty error files
            p = os.path.join(d, "logs", e)
            if os.path.getsize(p) == 0:
                os.remove(p)
    return failed_genes, chunks_total, chunks_missing, ddgs


def main():
    stage = sys.argv[1]
    os.makedirs(os.path.join(T, "reports"), exist_ok=True)
    lines, problems = [], []

    if stage == "pilot":
        uids = sorted(os.listdir(os.path.join(T, "pilot_genes")))
        failed, n_chunks, n_missing, ddgs = check_genes("pilot_genes", uids)
        lines.append(f"pilot genes: {len(uids)}; chunks: {n_chunks}, missing: {n_missing}")
        if failed or n_missing:
            problems.append(f"pilot incomplete: failed genes {failed}, missing chunks {n_missing} "
                            f"(see pilot_genes/*/failed_nodes.txt and logs/)")
        problems += F.ddg_sanity(ddgs) if ddgs else ["no ddG values"]
        pts = timing_points("pilot_genes", uids)
        for L, s in pts:
            lines.append(f"timing: {L} residues -> {s:.1f} CPU s per mutation")
        if len(pts) < 2:
            problems.append("fewer than 2 genes with complete timing; cannot fit a timing model")
        else:
            a, b = F.fit_power(pts)
            plan = {"a": a, "b": b, "points": pts, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "source": "pilot"}
            hours = estimate_hours(plan)
            plan["estimated_cpu_hours"] = hours
            lines.append(f"fit: s/mutation = {a:.4g} * residues^{b:.2f}")
            lines.append(f"chunk sizes for {C.TARGET_JOB_HOURS} h jobs: 100 res -> {F.chunk_size_for(100, plan)}, "
                         f"300 -> {F.chunk_size_for(300, plan)}, 500 -> {F.chunk_size_for(500, plan)}")
            lines.append(f"estimated full run: {hours:,.0f} CPU hours (limit {C.MAX_TOTAL_CPU_HOURS:,})")
            if hours > C.MAX_TOTAL_CPU_HOURS:
                problems.append("estimated CPU hours exceed MAX_TOTAL_CPU_HOURS in config.py")
            json.dump(plan, open(os.path.join(T, "plan.json"), "w"), indent=1)
        if ddgs:
            lines.append(f"ddG values: {len(ddgs)}, median {sorted(ddgs)[len(ddgs) // 2]:.2f} kcal/mol")
            lines.append(F.ddg_summary(ddgs))
    else:
        k = int(stage)
        meta = json.load(open(os.path.join(T, "batches", f"batch_{k}.json")))
        uids = meta["genes"]
        failed, n_chunks, n_missing, ddgs = check_genes("genes", uids)
        n_genes = len(uids) + meta["n_skipped"]
        lines.append(f"batch {k}: {len(uids)} genes run, {meta['n_skipped']} skipped at preparation "
                     f"(no usable structure; batches/batch_{k}_skipped.csv), {len(failed)} failed in FoldX")
        lines.append(f"chunks: {n_chunks}, missing after retries: {n_missing}")
        for uid, why in failed[:20]:
            lines.append(f"  failed: {uid} ({why})")
        if n_genes and meta["n_skipped"] / n_genes > C.MAX_SKIPPED_GENE_FRACTION:
            problems.append(f"{meta['n_skipped'] / n_genes:.1%} of genes had no usable structure "
                            f"(limit {C.MAX_SKIPPED_GENE_FRACTION:.0%})")
        if uids and len(failed) / len(uids) > C.MAX_FAILED_GENE_FRACTION:
            problems.append(f"{len(failed) / len(uids):.1%} of genes failed in FoldX "
                            f"(limit {C.MAX_FAILED_GENE_FRACTION:.0%})")
        if n_chunks and n_missing / n_chunks > C.MAX_FAILED_CHUNK_FRACTION:
            problems.append(f"{n_missing / n_chunks:.1%} of chunks missing (limit {C.MAX_FAILED_CHUNK_FRACTION:.0%})")
        problems += F.ddg_sanity(ddgs) if ddgs else ["no ddG values in this batch"]
        # refit timing with every batch so far, so later batches get better chunk sizes
        done_uids = []
        for j in range(1, k + 1):
            p = os.path.join(T, "batches", f"batch_{j}.json")
            if os.path.exists(p):
                done_uids += json.load(open(p))["genes"]
        pts = timing_points("genes", done_uids)
        if len(pts) >= 10:
            a, b = F.fit_power(pts)
            plan = json.load(open(os.path.join(T, "plan.json")))
            plan.update({"a": a, "b": b, "n_points": len(pts), "source": f"batches 1-{k}",
                         "made": time.strftime("%Y-%m-%d %H:%M:%S")})
            plan.pop("points", None)
            json.dump(plan, open(os.path.join(T, "plan.json"), "w"), indent=1)
            lines.append(f"timing refit on {len(pts)} genes: s/mutation = {a:.4g} * residues^{b:.2f}")
        cpu = sum(sum(F.cpu_by_node(os.path.join(T, "genes", u, "condor.log")).values()) for u in uids)
        lines.append(f"CPU used by batch {k}: {cpu / 3600:,.0f} hours")
        if ddgs:
            lines.append(f"ddG values: {len(ddgs)}, median {sorted(ddgs)[len(ddgs) // 2]:.2f} kcal/mol")
            lines.append(F.ddg_summary(ddgs))

    lines += ["", "problems:"] + ([f"  - {p}" for p in problems] or ["  none"])
    return finish(stage, not problems, lines)


if __name__ == "__main__":
    sys.exit(main())
