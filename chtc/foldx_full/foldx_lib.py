"""Shared code for the automated FoldX run (standard-library Python 3.8+, runs on ap2001)."""
import csv
from collections import Counter
import gzip
import json
import math
import os
import re
import statistics
import time
import urllib.request

import config as C

# ---------------------------------------------------------------- genetics
BASES = "TCAG"
AA_TABLE = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TO_AA = {a + b + c: AA_TABLE[16 * i + 4 * j + k]
               for i, a in enumerate(BASES) for j, b in enumerate(BASES) for k, c in enumerate(BASES)}
AA_TO_CODONS = {}
for _c, _a in CODON_TO_AA.items():
    AA_TO_CODONS.setdefault(_a, []).append(_c)


def reachable(aa0):
    """amino acids reachable by one nt change from any synonymous codon of aa0
    (same definition as stability/mutations.py and Jiarui's lookup table)"""
    out = set()
    for c in AA_TO_CODONS[aa0]:
        for p in range(3):
            for b in "ACGT":
                if b != c[p]:
                    aa = CODON_TO_AA[c[:p] + b + c[p + 1:]]
                    if aa not in ("*", aa0):
                        out.add(aa)
    return sorted(out)


REACH = {aa: reachable(aa) for aa in AA_TO_CODONS if aa != "*"}
AA3 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G',
       'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S',
       'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V'}


# ---------------------------------------------------------------- inputs
def read_genes():
    return list(csv.DictReader(open(os.path.join(C.TOP, "inputs", "foldx_all_genes.csv"))))


def read_proteins():
    prot = {}
    for line in open(os.path.join(C.TOP, "inputs", "proteins.tsv")):
        uid, seq = line.rstrip("\n").split("\t")
        prot[uid] = seq
    return prot


# ---------------------------------------------------------------- structures
TOKEN = re.compile(r"'[^']*'|\"[^\"]*\"|\S+")


def download_cif(pdb_id, tag=""):
    """mmCIF (gzipped) from RCSB into structures/ (one file per gene, so parallel genes that
    share an entry never delete each other's download)"""
    os.makedirs(os.path.join(C.TOP, "structures"), exist_ok=True)
    path = os.path.join(C.TOP, "structures", f"{pdb_id}{'_' + tag if tag else ''}.cif.gz")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    last = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb_id}.cif.gz", timeout=120) as r:
                data = r.read()
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            return path
        except Exception as e:  # network hiccup: back off and retry
            last = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"download failed for {pdb_id}: {last}")


def atom_sites(cif_path):
    """yield dicts for every _atom_site row"""
    cols, rows_started = [], False
    with gzip.open(cif_path, "rt") as f:
        for line in f:
            if line.startswith("_atom_site."):
                cols.append(line.split(".", 1)[1].strip())
                continue
            if cols and not rows_started:
                rows_started = True
            if rows_started:
                if line.startswith(("#", "loop_", "_")):
                    return
                vals = [v[1:-1] if v[:1] in "'\"" and len(v) > 1 else v for v in TOKEN.findall(line)]
                if len(vals) == len(cols):
                    yield dict(zip(cols, vals))


def pdb_atom_line(serial, name, resn, resi, x, y, z, occ, b, element):
    name = name if len(name) == 4 else " " + name.ljust(3)
    return (f"ATOM  {serial % 100000:5d} {name:<4s} {resn:3s} A{resi:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{b:6.2f}          {element:>2s}\n")


BACKBONE = {"N", "CA", "C", "O"}


def clean_structure(cif_path, chain, out_pdb, key=None):
    """first model, one protein chain renamed to A, no water/ligands/H/altlocs, MSE->MET.
    Same rules as chtc/mutscan_buildmodel/prep.py, except that chains with insertion codes are
    renumbered 1..N (FoldX needs plain numbers). `key` forces auth_asym_id or label_asym_id.
    Returns {resnum: aa}."""
    # stream: large cryo-EM entries have ~1M atoms, so keep only rows of the wanted chain
    by_key = {"auth_asym_id": [], "label_asym_id": []}
    first_model = None
    for r in atom_sites(cif_path):
        model = r.get("pdbx_PDB_model_num", "1")
        if first_model is None:
            first_model = model
        if model != first_model:
            continue
        for id_type in by_key:
            if r.get(id_type) == chain:
                by_key[id_type].append(r)
    if first_model is None:
        raise ValueError("no atom_site records")
    if key:
        rows = by_key[key]
    else:
        rows = by_key["auth_asym_id"] or by_key["label_asym_id"]  # SIFTS chain ids are usually author ids
    if not rows:
        raise ValueError(f"chain {chain} not found")
    renumber = any(r.get("pdbx_PDB_ins_code", "?") not in ("?", ".") for r in rows)
    new_num = {}
    seq, lines, serial = {}, [], 0
    atoms, kept = {}, []
    for r in rows:
        resn = r.get("auth_comp_id") or r["label_comp_id"]
        atom = r.get("auth_atom_id") or r["label_atom_id"]
        element = r.get("type_symbol", atom[0]).upper()
        if r["group_PDB"] == "HETATM":
            if resn != "MSE":
                continue
            resn = "MET"
            if atom == "SE":
                atom, element = "SD", "S"
        if resn not in AA3 or element in ("H", "D"):
            continue
        if r.get("label_alt_id", ".") not in (".", "?", "A"):
            continue
        resi = int(r.get("auth_seq_id") or r["label_seq_id"])
        if renumber:  # e.g. chymotrypsin numbering 184, 184A, 184B -> consecutive numbers
            ident_key = (resi, r.get("pdbx_PDB_ins_code", "?"))
            if ident_key not in new_num:
                new_num[ident_key] = len(new_num) + 1
            resi = new_num[ident_key]
        if not -999 <= resi <= 9999:
            raise ValueError(f"residue number {resi} does not fit PDB format")
        atoms.setdefault(resi, set()).add(atom)
        kept.append((atom, resn, resi, float(r["Cartn_x"]), float(r["Cartn_y"]), float(r["Cartn_z"]),
                     float(r.get("occupancy", 1) or 1), float(r.get("B_iso_or_equiv", 0) or 0), element))
        seq[resi] = AA3[resn]
    # FoldX cannot rebuild a residue without its backbone (e.g. 3NSO C99 has only SG); a mutation
    # there makes the whole BuildModel chunk fail, so such residues are dropped here
    partial = {resi for resi, a in atoms.items() if not BACKBONE <= a}
    for resi in partial:
        seq.pop(resi)
    for atom, resn, resi, x, y, z, occ, b, element in kept:
        if resi not in partial:
            serial += 1
            lines.append(pdb_atom_line(serial, atom, resn, resi, x, y, z, occ, b, element))
    if not lines:
        raise ValueError(f"no protein atoms with a complete backbone in chain {chain}")
    os.makedirs(os.path.dirname(out_pdb) or ".", exist_ok=True)
    with open(out_pdb, "w") as f:
        f.writelines(lines)
        f.write("TER\nEND\n")
    return seq


def _best_offset(seq, nums, prot, prefer):
    """offset maximising identity for residues `nums`; ties go to the offset nearest `prefer`"""
    best = (-1, 0, 0)
    for off in range(-max(nums) - 1, len(prot) + 1):
        hits = sum(1 for n in nums if 1 <= n + off <= len(prot) and prot[n + off - 1] == seq[n])
        best = max(best, (hits, -abs(off - prefer), off))
    return best[2], best[0] / len(nums)


def map_segments(seq, prot, hint=0):
    """Map structure residues to UniProt positions, one offset per continuous stretch of
    residue numbers. Stretches that don't match the gene's protein (fusion partners, chimeric
    inserts) are rejected. Returns ({structure number: UniProt position}, kept identity)."""
    nums = sorted(seq)
    segs, cur = [], [nums[0]]
    for n in nums[1:]:
        if n == cur[-1] + 1:
            cur.append(n)
        else:
            segs.append(cur)
            cur = [n]
    segs.append(cur)
    mapping, prev, kept, hits = {}, hint, 0, 0
    for s in segs:
        # same offset as the previous stretch (an unresolved loop between them) is the usual case
        ident_prev = sum(1 for n in s if 1 <= n + prev <= len(prot) and prot[n + prev - 1] == seq[n]) / len(s)
        if ident_prev >= C.MIN_IDENTITY or len(s) < C.MIN_SEGMENT:
            off, ident = prev, ident_prev
        else:
            off, ident = _best_offset(seq, s, prot, prev)
        if ident < C.MIN_IDENTITY:
            continue  # not this protein: drop these residues from the structure
        inside = [n for n in s if 1 <= n + off <= len(prot)]  # tags beyond the protein ends are dropped
        for n in inside:
            mapping[n] = n + off
        kept += len(inside)
        hits += sum(1 for n in inside if prot[n + off - 1] == seq[n])
        prev = off
    return mapping, (hits / kept if kept else 0.0)


def keep_residues(pdb_path, keep):
    """rewrite a cleaned PDB file keeping only residue numbers in `keep`"""
    lines = [l for l in open(pdb_path) if l.startswith("ATOM") and int(l[22:26]) in keep]
    with open(pdb_path, "w") as f:
        f.writelines(lines)
        f.write("TER\nEND\n")


# ---------------------------------------------------------------- gene preparation
_CANDIDATES = None


def candidates(g):
    """structures to try for a gene, best first: the chosen one, then up to 4 fallbacks"""
    global _CANDIDATES
    if _CANDIDATES is None:
        _CANDIDATES = json.load(open(os.path.join(C.TOP, "inputs", "candidates.json")))
    first = {"pdb_id": g["pdb_id"], "chain_id": g["chain_id"],
             "unp_start": g.get("unp_start"), "start": g.get("pdb_start")}
    rest = [c for c in _CANDIDATES.get(g["uniprot"], []) if c["pdb_id"] != g["pdb_id"]]
    return [first] + rest[:4]


def load_structure(g, prot, gene_dir):
    """try candidate structures until one cleans and lines up with UniProt.
    Returns (candidate, seq, mapping, identity, residues removed); raises ValueError listing every attempt."""
    tried = []
    out_pdb = os.path.join(gene_dir, "wt_clean.pdb")
    for cand in candidates(g):
        tag = f"{cand['pdb_id']}_{cand['chain_id']}"
        try:
            hint = int(cand.get("unp_start") or 0) - int(cand.get("start") or cand.get("unp_start") or 0)
        except (TypeError, ValueError):
            hint = 0
        try:
            cif = download_cif(cand["pdb_id"], g["uniprot"])
        except (RuntimeError, OSError) as e:
            tried.append(f"{tag}: {e}")
            continue
        try:
            # author chain ids first (what SIFTS usually reports), then the mmCIF label ids
            for key in ("auth_asym_id", "label_asym_id"):
                try:
                    seq = clean_structure(cif, cand["chain_id"], out_pdb, key=key)
                except ValueError as e:
                    tried.append(f"{tag} ({key}): {e}")
                    continue
                mapping, ident = map_segments(seq, prot, hint)
                if len(mapping) >= C.MIN_STRUCTURE_RESIDUES:
                    dropped = len(seq) - len(mapping)
                    if dropped:  # fusion partner, insert or tag removed
                        keep_residues(out_pdb, set(mapping))
                        seq = {n: a for n, a in seq.items() if n in mapping}
                    return cand, seq, mapping, ident, dropped
                tried.append(f"{tag} ({key}): only {len(mapping)} of {len(seq)} residues line up "
                             f"with UniProt (need {C.MIN_STRUCTURE_RESIDUES})")
        finally:
            if not C.KEEP_DOWNLOADS and os.path.exists(cif):
                os.remove(cif)  # only the cleaned chain is kept, to stay inside the disk quota
    if os.path.exists(out_pdb):
        os.remove(out_pdb)
    raise ValueError("; ".join(tried))


def prepare_gene(g, prot, gene_dir, chunk_size, max_mutations=None, rng=None):
    """clean structure, map numbering, write mutation lists. Returns summary dict; raises ValueError."""
    uid = g["uniprot"]
    cand, seq, mapping, ident, dropped = load_structure(g, prot, gene_dir)
    # mutate only residues identical to UniProt (skips engineered mutations in the construct)
    sites = [(n, a) for n, a in sorted(seq.items()) if prot[mapping[n] - 1] == a]
    muts = [(n, a, m) for n, a in sites for m in REACH[a]]
    if not muts:
        raise ValueError("no mutable residues match UniProt")
    if max_mutations and len(muts) > max_mutations:
        muts = sorted(rng.sample(muts, max_mutations))
    if callable(chunk_size):  # chunk size from the pilot timing, by structure size
        chunk_size = chunk_size(len(seq))
    for sub in ("repaired", "results", "logs"):
        os.makedirs(os.path.join(gene_dir, sub), exist_ok=True)
    # chunks never split one position
    per_pos = {}
    for n, _, _ in muts:
        per_pos[n] = per_pos.get(n, 0) + 1
    chunk_of, k, filled = {}, 0, 0
    for n in sorted(per_pos):
        if filled and filled + per_pos[n] > chunk_size:
            k, filled = k + 1, 0
        chunk_of[n] = k
        filled += per_pos[n]
    lists = os.path.join(gene_dir, "lists")
    os.makedirs(lists, exist_ok=True)
    by_chunk = {}
    for n, a, m in muts:
        by_chunk.setdefault(chunk_of[n], []).append((n, a, m))
    rows = []
    for k, ms in sorted(by_chunk.items()):
        with open(os.path.join(lists, f"individual_list_{k:04d}.txt"), "w") as f:
            for i, (n, a, m) in enumerate(ms, 1):
                f.write(f"{a}A{n}{m};\n")
                rows.append({"chunk": f"{k:04d}", "mutation_index": i, "position": n,
                             "uniprot_position": mapping[n], "wt_aa": a, "mut_aa": m,
                             "mutation": f"{a}{mapping[n]}{m}"})
    with open(os.path.join(gene_dir, "chunks.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    offsets = sorted({u - n for n, u in mapping.items()})
    info = {"uniprot": uid, "pdb_id": cand["pdb_id"], "chain_id": cand["chain_id"],
            "fallback_structure": cand["pdb_id"] != g["pdb_id"],
            "structure_residues": len(seq), "residues_removed": dropped,
            "offsets": offsets, "identity": round(ident, 4),
            "n_mutations": len(muts), "n_chunks": len(by_chunk), "chunk_size": chunk_size}
    json.dump(info, open(os.path.join(gene_dir, "gene.json"), "w"), indent=1)
    return info


# ---------------------------------------------------------------- DAG writing
def write_batch_dag(path, gene_infos, tag, base="genes"):
    """one repair node per gene, one BuildModel node per chunk"""
    L = [f"# generated {time.strftime('%Y-%m-%d %H:%M:%S')} ({tag})",
         f"CONFIG {C.TOP}/dagman.config"]
    if not gene_infos:
        L += [f"JOB EMPTY {C.TOP}/noop.sub NOOP"]
    for info in gene_infos:
        uid = info["uniprot"]
        d = f"{C.TOP}/{base}/{uid}"
        r = f"R_{uid}"
        L += [f"JOB {r} {C.TOP}/repair.sub DIR {d}",
              f'VARS {r} TOP="{C.TOP}" GENE="{uid}"',
              f"RETRY {r} {C.MAX_RETRIES}",
              f"SCRIPT POST {r} {C.TOP}/post.sh {d} $JOB $RETURN $RETRY {C.MAX_RETRIES}"]
        for k in range(info["n_chunks"]):
            b = f"B_{uid}_{k:04d}"
            L += [f"JOB {b} {C.TOP}/buildmodel.sub DIR {d}",
                  f'VARS {b} TOP="{C.TOP}" GENE="{uid}" chunk="{k:04d}"',
                  f"RETRY {b} {C.MAX_RETRIES}",
                  f"SCRIPT PRE {b} {C.TOP}/preskip.sh {d}",
                  f"PRE_SKIP {b} 2",
                  f"SCRIPT POST {b} {C.TOP}/post.sh {d} $JOB $RETURN $RETRY {C.MAX_RETRIES}",
                  f"PARENT {r} CHILD {b}"]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------- results
def parse_average_fxout(text):
    """FoldX BuildModel Average_*.fxout -> list of (ddG, SD) in mutant-file order"""
    out, header = [], None
    for line in text.splitlines():
        parts = line.rstrip("\n").split("\t")
        if parts and parts[0] == "Pdb":
            header = [p.strip().lower() for p in parts]
            continue
        if header and len(parts) >= len(header) and parts[0].strip():
            rec = dict(zip(header, parts))
            out.append((float(rec["total energy"]), float(rec["sd"])))
    return out


def collect_gene(gene_dir):
    """merge results/chunk_*.tar.gz -> ddg.csv; returns (n_expected, n_found, missing_chunks)"""
    import tarfile
    rows = list(csv.DictReader(open(os.path.join(gene_dir, "chunks.csv"))))
    by_chunk = {}
    for r in rows:
        by_chunk.setdefault(r["chunk"], []).append(r)
    out, missing = [], []
    for chunk, rs in sorted(by_chunk.items()):
        tgz = os.path.join(gene_dir, "results", f"chunk_{chunk}.tar.gz")
        vals = None
        if os.path.exists(tgz):
            try:
                with tarfile.open(tgz) as t:
                    for m in t.getmembers():
                        if os.path.basename(m.name).startswith("Average_"):
                            vals = parse_average_fxout(t.extractfile(m).read().decode())
            except (tarfile.TarError, KeyError, ValueError):
                vals = None
        if vals is None or len(vals) != len(rs):
            missing.append(chunk)
            continue
        for r, (ddg, sd) in zip(sorted(rs, key=lambda r: int(r["mutation_index"])), vals):
            out.append({"mutation": r["mutation"], "uniprot_position": r["uniprot_position"],
                        "structure_position": r["position"], "wt_aa": r["wt_aa"], "mut_aa": r["mut_aa"],
                        "ddg": ddg, "sd": sd})
    if out:
        with open(os.path.join(gene_dir, "ddg.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    return len(rows), len(out), missing


def ddg_sanity(values):
    """list of problems with a set of ddG values (empty list = looks fine)"""
    probs = []
    vals = [v for v in values if math.isfinite(v)]
    if len(vals) < len(values):
        probs.append(f"{len(values) - len(vals)} non-finite ddG values")
    if not vals:
        return probs + ["no ddG values"]
    med = statistics.median(vals)
    if not C.DDG_MEDIAN_RANGE[0] <= med <= C.DDG_MEDIAN_RANGE[1]:
        probs.append(f"median ddG {med:.2f} outside {C.DDG_MEDIAN_RANGE}")
    extreme = sum(1 for v in vals if abs(v) > C.DDG_EXTREME) / len(vals)
    if extreme > C.MAX_EXTREME_FRACTION:
        probs.append(f"{extreme:.1%} of ddG values beyond ±{C.DDG_EXTREME} kcal/mol")
    # degenerate output (e.g. FoldX returning 0 for everything): one value dominates or no spread.
    # (Counting distinct values does not work: there are only so many 0.001 steps in a few
    # kcal/mol, so a large healthy batch has far fewer distinct values than mutations.)
    value, count = Counter(round(v, 3) for v in vals).most_common(1)[0]
    if len(vals) >= 20 and count / len(vals) > 0.5:
        probs.append(f"{count / len(vals):.0%} of ddG values are exactly {value}")
    if len(vals) >= 20 and statistics.pstdev(vals) < 0.05:
        probs.append(f"ddG values barely vary (SD {statistics.pstdev(vals):.3f} kcal/mol)")
    return probs


def ddg_summary(values):
    """one line: quantiles, share destabilising, most common value"""
    vals = sorted(v for v in values if math.isfinite(v))
    if not vals:
        return "no ddG values"
    q = lambda f: vals[min(len(vals) - 1, int(f * len(vals)))]
    value, count = Counter(round(v, 3) for v in vals).most_common(1)[0]
    return (f"ddG quantiles 5/25/50/75/95%: {q(.05):.2f} / {q(.25):.2f} / {q(.5):.2f} / {q(.75):.2f} / "
            f"{q(.95):.2f} kcal/mol; SD {statistics.pstdev(vals):.2f}; > 1 kcal/mol: "
            f"{sum(v > 1 for v in vals) / len(vals):.0%}; most common value {value} ({count / len(vals):.1%})")


# ---------------------------------------------------------------- timing
USAGE = re.compile(r"Usr (\d+) (\d+):(\d+):(\d+), Sys (\d+) (\d+):(\d+):(\d+)\s+-\s+Run Remote Usage")
EVENT_ID = re.compile(r"^(\d{3}) \((\d+)\.")


_NODE_MAP = {}


def node_clusters():
    """{cluster id: DAG node name} from every DAG's own files in TOP. Newer HTCondor (26.x) no
    longer writes 'DAG Node:' into the job's user log, so the names come from DAGMan's files:
    <dag>.nodes.log (submit events with 'DAG Node:') and <dag>.dagman.out ('Submitting HTCondor
    Node X job(s)' followed by 'assigned HTCondor ID (N.0.0)')."""
    import glob
    for path in glob.glob(os.path.join(C.TOP, "*.nodes.log")) + glob.glob(os.path.join(C.TOP, "*.dagman.out")):
        stamp = (os.path.getsize(path), os.path.getmtime(path))
        if _NODE_MAP.get(path, (None,))[0] == stamp:
            continue
        found, cluster, node = {}, None, None
        for line in open(path, errors="replace"):
            m = EVENT_ID.match(line)
            if m:  # nodes.log: submit event header, the next lines may name the node
                cluster = m.group(2) if m.group(1) == "000" else None
                continue
            n = re.search(r"DAG Node: (\S+)", line)
            if n and cluster:
                found[cluster], cluster = n.group(1), None
                continue
            n = re.search(r"Submitting HTCondor Node (\S+) job", line)  # dagman.out
            if n:
                node = n.group(1)
                continue
            n = re.search(r"assigned HTCondor ID \((\d+)\.", line)
            if n and node:
                found[n.group(1)], node = node, None
        _NODE_MAP[path] = (stamp, found)
    out = {}
    for _, found in _NODE_MAP.values():
        out.update(found)
    return out


def cpu_by_node(condor_log):
    """{DAG node name: CPU seconds of its last successful run} from a gene's HTCondor user log"""
    if not os.path.exists(condor_log):
        return {}
    text = open(condor_log).read()
    node_of, cpu = dict(node_clusters()), {}
    for block in text.split("\n...\n"):
        m = EVENT_ID.match(block.strip())
        if not m:
            continue
        code, cluster = m.group(1), m.group(2)
        if code == "000":
            n = re.search(r"DAG Node: (\S+)", block)  # older HTCondor writes it here too
            if n:
                node_of[cluster] = n.group(1)
        elif code == "005" and "return value 0" in block:
            u = USAGE.search(block)
            if u and cluster in node_of:
                d1, h1, m1, s1, d2, h2, m2, s2 = map(int, u.groups())
                cpu[node_of[cluster]] = d1 * 86400 + h1 * 3600 + m1 * 60 + s1 + d2 * 86400 + h2 * 3600 + m2 * 60 + s2
    return cpu


def fit_power(points):
    """least squares fit of log(s) = log(a) + b log(L); points = [(L, s_per_mutation)]"""
    xs = [math.log(L) for L, _ in points]
    ys = [math.log(s) for _, s in points]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 1.0
    return math.exp(my - b * mx), b


def chunk_size_for(residues, plan):
    s = plan["a"] * residues ** plan["b"]
    return max(C.MIN_CHUNK, min(C.MAX_CHUNK, int(C.TARGET_JOB_HOURS * 3600 / s)))
