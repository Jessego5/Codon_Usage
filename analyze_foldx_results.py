#!/usr/bin/env python3
"""Codon placement vs FoldX ddG for every gene with results from chtc/foldx_full.

For each gene, the score of a coding sequence is the merged.py score: at each codon, the
mutation-rate-weighted mean effect of its single-nucleotide missense changes (96-context rates,
methylation level 0; stop-gains and synonymous changes ignored), averaged over codons. The
effect of a change is its FoldX ddG at that residue. Only residues with FoldX ddG values
(residues in the structure) are scored, in the real CDS and in every null sequence alike.

Null: 1,000 codon shuffles per gene (merged.generate_codon_shuffled_variants: the gene's own
codons permuted among positions with the same amino acid, start codon kept), or with
--null recode, every codon replaced by a different random synonym.

Effects (all with ddG capped at --cap from above, as stability/score_codons.py does):
  ddg      mean ddG of a new missense mutation (kcal/mol)
  pos_sq   mean of max(ddG, 0)^2 (only destabilising changes count; score_codons default)
  destab   fraction of new missense mutations with ddG > 1 kcal/mol

  percentile = share of null sequences scoring below the real CDS. Below 50% means the real
  codon placement makes new missense mutations less destabilising than chance.

Usage (project root, conda env codon-usage):
  python analyze_foldx_results.py --results chtc/foldx_full/results
-> <results>/codon_vs_ddg_<null>.csv (one row per gene) and codon_vs_ddg_<null>_summary.txt
"""
import argparse
import csv
import glob
import gzip
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
# 96-context mutation rates (same file as merged.py uses); repo copy first, then project root
RATE_FILES = [os.path.join(ROOT, "codon_recoding", "mutation_rate_methylation_bins.txt"),
              os.path.join(ROOT, "mutation_rate_methylation_bins.txt")]

# standard genetic code, same as merged.CODON_TO_AA
_B = "TCAG"
CODON_TO_AA = {a + b + c: aa for (a, b, c), aa in zip(
    ((a, b, c) for a in _B for b in _B for c in _B),
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")}


_COMP = str.maketrans("ACGT", "TGCA")


def load_mut96_weights(path):
    """{(context, ref, alt): rate} for methylation level 0, for all four reference bases.

    The table is strand-collapsed: it lists only reference A and C (96 rows). A change at a
    G or T is the same mutation read on the other strand, so it takes the rate of the reverse
    complement (e.g. AGT G>A = ACT C>T). merged.load_mut96_weights looks rates up as written,
    so it finds none for G and T and silently drops half of all changes."""
    w = {}
    for line in open(path, encoding="utf-8"):
        cols = line.split()
        if len(cols) < 5 or cols[0].lower() == "context" or cols[3] != "0":
            continue
        ctx, ref, alt, mu = cols[0].upper(), cols[1].upper(), cols[2].upper(), float(cols[4])
        w[(ctx, ref, alt)] = mu
        w[(ctx.translate(_COMP)[::-1], ref.translate(_COMP), alt.translate(_COMP))] = mu
    return w

BASES = "ACGT"
CODONS = [a + b + c for a in BASES for b in BASES for c in BASES]
CODON_ID = {c: i for i, c in enumerate(CODONS)}
EFFECTS = ["ddg", "pos_sq", "destab"]
SYN = defaultdict(list)
for _c, _aa in CODON_TO_AA.items():
    if _aa != "*":
        SYN[_aa].append(_c)

W = None  # mutation weights, set in each worker
ARGS = None


def effect_values(ddg, cap):
    v = min(ddg, cap)
    return np.array([v, max(v, 0.0) ** 2, 1.0 if ddg > 1.0 else 0.0])


def position_table(aa0, table, cap):
    """value[codon id, left nt, right nt, effect] for one residue: the merged.py per-codon score
    (weighted mean effect of the codon's missense changes) for every synonymous codon and every
    flanking nucleotide. Missing ddG entries are skipped, as make_effect_ddg does."""
    out = np.full((64, 4, 4, len(EFFECTS)), np.nan)
    for codon in SYN[aa0]:
        # parts of the weighted sum: middle nt (no flank dependence), first nt (left flank),
        # last nt (right flank)
        num_mid, den_mid = np.zeros(len(EFFECTS)), 0.0
        num_l, den_l = np.zeros((4, len(EFFECTS))), np.zeros(4)
        num_r, den_r = np.zeros((4, len(EFFECTS))), np.zeros(4)
        for p in range(3):
            for alt in BASES:
                if alt == codon[p]:
                    continue
                aa = CODON_TO_AA.get(codon[:p] + alt + codon[p + 1:])
                if aa in (None, "*") or aa == aa0 or aa not in table:
                    continue
                e = effect_values(table[aa], cap)
                if p == 1:
                    mu = W.get((codon, codon[1], alt), 0.0)
                    num_mid += mu * e
                    den_mid += mu
                else:
                    for k, flank in enumerate(BASES):
                        ctx = flank + codon[:2] if p == 0 else codon[1:] + flank
                        mu = W.get((ctx, codon[p], alt), 0.0)
                        if p == 0:
                            num_l[k] += mu * e
                            den_l[k] += mu
                        else:
                            num_r[k] += mu * e
                            den_r[k] += mu
        num = num_mid[None, None, :] + num_l[:, None, :] + num_r[None, :, :]
        den = den_mid + den_l[:, None] + den_r[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[CODON_ID[codon]] = np.where(den[..., None] > 0, num / den[..., None], 0.0)
    return out


def score(ids, scored, tables):
    """ids: (n_seq, n_codons) codon ids. Mean per-codon value over scored positions."""
    nt = np.array([[BASES.index(c[0]), BASES.index(c[2])] for c in CODONS])  # first, last nt
    cod = ids[:, scored]
    left = nt[ids[:, scored - 1], 1]
    right = nt[ids[:, scored + 1], 0]
    vals = tables[np.arange(len(scored))[None, :], cod, left, right]  # (n_seq, n_scored, n_eff)
    return vals.mean(axis=1)


def null_ids(codons, n, rng, kind):
    ids = np.array([CODON_ID[c] for c in codons])
    out = np.tile(ids, (n, 1))
    movable = [j for j in range(1, len(codons)) if CODON_TO_AA[codons[j]] != "*"]  # start kept
    if kind == "shuffle":
        by_aa = defaultdict(list)
        for j in movable:
            by_aa[CODON_TO_AA[codons[j]]].append(j)
        for idx in by_aa.values():
            idx = np.array(idx)
            out[:, idx] = rng.permuted(out[:, idx], axis=1)
    else:  # recode: a different random synonym at every codon
        for j in movable:
            choices = [CODON_ID[c] for c in SYN[CODON_TO_AA[codons[j]]] if c != codons[j]]
            if choices:
                out[:, j] = rng.choice(choices, size=n)
    return out


def init(weights, args):
    global W, ARGS
    W, ARGS = weights, args


def run_gene(job):
    uid, cds, ddg_path, seed = job
    codons = [cds[i:i + 3] for i in range(0, len(cds) - len(cds) % 3, 3)]
    table = defaultdict(dict)
    for r in csv.DictReader(open(ddg_path)):
        table[int(r["uniprot_position"])][r["mut_aa"]] = float(r["ddg"])
    # residue k (1-based) = codon k-1; codon 0 (start) and the last (stop) are never scored
    scored = np.array(sorted(k - 1 for k in table if 1 <= k - 1 < len(codons) - 1))
    if len(scored) == 0:
        return None
    for j in scored:
        aa = CODON_TO_AA[codons[j]]
        if any(m == aa for m in table[j + 1]):
            raise ValueError(f"{uid}: ddG table has a synonymous entry at residue {j + 1}")
    tables = np.stack([position_table(CODON_TO_AA[codons[j]], table[j + 1], ARGS.cap) for j in scored])
    ref_ids = np.array([[CODON_ID[c] for c in codons]])
    ref = score(ref_ids, scored, tables)[0]
    nulls = score(null_ids(codons, ARGS.n, np.random.default_rng(seed), ARGS.null), scored, tables)
    row = {"uniprot": uid, "n_scored_codons": len(scored), "n_ddg": sum(len(v) for v in table.values())}
    for e, name in enumerate(EFFECTS):
        mu, sd = nulls[:, e].mean(), nulls[:, e].std(ddof=1)
        row.update({f"{name}_ref": ref[e], f"{name}_null_mean": mu, f"{name}_null_sd": sd,
                    f"{name}_z": (ref[e] - mu) / sd if sd > 0 else np.nan,
                    f"{name}_percentile": (nulls[:, e] < ref[e]).mean() * 100})
    return row


def summarise(rows, path, args):
    lines = [f"genes: {len(rows)}; null: {args.null}, {args.n} per gene; ddG cap {args.cap} kcal/mol",
             "percentile = share of null sequences below the real CDS (50 = chance; low = real codon "
             "placement makes missense mutations less destabilising)", ""]
    groups = [("all genes", rows)]
    groups += [(f"membrane_go = {m}", [r for r in rows if r["membrane_go"] == m]) for m in ("True", "False")]
    tpm = np.array([float(r["median_tpm"]) for r in rows])
    cuts = np.nanquantile(tpm, [1 / 3, 2 / 3])
    for name, lo, hi in [("low", -np.inf, cuts[0]), ("mid", cuts[0], cuts[1]), ("high", cuts[1], np.inf)]:
        groups.append((f"expression {name} (median TPM {max(lo, 0):.1f}-{hi:.1f})",
                       [r for r in rows if lo < float(r["median_tpm"]) <= hi or (name == "low" and float(r["median_tpm"]) == lo)]))
    for e in EFFECTS:
        lines.append(f"== effect: {e}")
        lines.append(f"{'group':42s} {'genes':>6s} {'median pct':>10s} {'pct<50':>7s} {'pct<5':>6s} "
                     f"{'pct>95':>6s} {'median z':>9s} {'Wilcoxon p (z vs 0)':>20s}")
        for name, rs in groups:
            z = np.array([r[f"{e}_z"] for r in rs], dtype=float)
            z = z[np.isfinite(z)]
            pct = np.array([r[f"{e}_percentile"] for r in rs], dtype=float)
            if len(z) < 2:
                continue
            p = stats.wilcoxon(z).pvalue
            lines.append(f"{name:42s} {len(rs):6d} {np.median(pct):10.1f} {(pct < 50).mean():7.1%} "
                         f"{(pct < 5).mean():6.1%} {(pct > 95).mean():6.1%} {np.median(z):9.3f} {p:20.3g}")
        z = np.array([r[f"{e}_z"] for r in rows], dtype=float)
        ok = np.isfinite(z) & np.isfinite(tpm) & (tpm > 0)
        rho, p = stats.spearmanr(np.log(tpm[ok]), z[ok])
        lines.append(f"Spearman z vs log median TPM: rho {rho:.3f}, p {p:.3g}")
        lines.append("")
    allddg = np.array([r["ddg_ref"] for r in rows])
    lines.append(f"per-gene mean ddG of possible new missense mutations (real CDS): median {np.median(allddg):.2f}, "
                 f"5-95% {np.quantile(allddg, .05):.2f} to {np.quantile(allddg, .95):.2f} kcal/mol")
    open(path, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "chtc", "foldx_full", "results"),
                    help="folder with genes/<uniprot>/ddg.csv (unpacked from CHTC)")
    ap.add_argument("--null", choices=["shuffle", "recode"], default="shuffle")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--cap", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=888)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="only the first N genes (testing)")
    args = ap.parse_args()

    genes = {r["uniprot"]: r for r in csv.DictReader(open(os.path.join(ROOT, "chtc", "foldx_full", "inputs",
                                                                       "foldx_all_genes.csv")))}
    want_tx = {g["ensembl_transcript_id"]: u for u, g in genes.items()}
    cds = {}
    with gzip.open(os.path.join(ROOT, "data", "genes_info_clean.csv.gz"), "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["ensembl_transcript_id"] in want_tx:
                cds[want_tx[r["ensembl_transcript_id"]]] = r["cds"]
    paths = sorted(glob.glob(os.path.join(args.results, "genes", "*", "ddg.csv")))
    jobs = []
    for p in paths:
        uid = os.path.basename(os.path.dirname(p))
        if uid in cds:
            jobs.append((uid, cds[uid], p, args.seed + int(genes[uid]["batch_order"])))
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"{len(paths)} genes with ddg.csv, {len(jobs)} with a CDS; scoring with {args.workers} workers")
    rate_file = next((f for f in RATE_FILES if os.path.exists(f)), None)
    if rate_file is None:
        sys.exit(f"mutation rate table not found: {RATE_FILES}")
    weights = load_mut96_weights(rate_file)
    with Pool(args.workers, initializer=init, initargs=(weights, args)) as pool:
        rows = [r for r in pool.imap_unordered(run_gene, jobs, chunksize=4) if r]
    for r in rows:
        g = genes[r["uniprot"]]
        r.update({k: g[k] for k in ("gene_label", "batch_order", "aa_length", "membrane_go", "median_tpm",
                                    "max_tpm", "pdb_id", "coverage")})
    rows.sort(key=lambda r: int(r["batch_order"]))
    out = os.path.join(args.results, f"codon_vs_ddg_{args.null}.csv")
    first = ["uniprot", "gene_label", "batch_order", "aa_length", "membrane_go", "median_tpm", "max_tpm",
             "pdb_id", "coverage", "n_scored_codons", "n_ddg"]
    fields = first + [k for k in rows[0] if k not in first]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    print(f"wrote {out}")
    summarise(rows, out.replace(".csv", "_summary.txt"), args)


if __name__ == "__main__":
    main()
