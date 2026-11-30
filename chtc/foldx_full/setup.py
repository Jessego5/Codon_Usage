#!/usr/bin/env python3
"""Run once on ap2001 inside ~/foldx_full:   python3 setup.py

Writes the HTCondor submit files, prepares the 3 pilot genes, and writes top.dag:

  PILOT -> CHECK_PILOT -> BATCH_1 -> CHECK_1 -> BATCH_2 -> ... -> CHECK_<n>

Then start everything with:   condor_submit_dag top.dag
Nothing is submitted by this script.
"""
import csv
import math
import os
import random
import sys

import config as C
import foldx_lib as F

T = C.TOP
PY = sys.executable

RESOURCES = """request_cpus   = 1
request_memory = ifthenelse(MemoryUsage =!= undefined, max({{4096, MemoryUsage * 3 / 2}}), 4096)
request_disk   = 4GB
# automatic fixes: out-of-memory holds are released with more memory (up to 3 times); any other
# hold is removed after 10 min and runaway jobs after {run_h} h, so DAGMan's RETRY takes over
periodic_release = (HoldReasonCode == 34) && (NumJobStarts < 4)
periodic_remove  = ((JobStatus == 5) && ((HoldReasonCode =!= 34) || (NumJobStarts >= 4)) && (time() - EnteredCurrentStatus > 600)) || ((JobStatus == 2) && (time() - EnteredCurrentStatus > {run_s}))
"""


def write(name, text, mode=0o644):
    path = os.path.join(T, name)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def main():
    if not os.path.exists(C.FOLDX_SIF):
        sys.exit(f"missing {C.FOLDX_SIF}: cp ~/foldx_container/foldx.sif {T}/")
    size_mb = os.path.getsize(C.FOLDX_SIF) / 1e6
    if size_mb > 100:
        print(f"WARNING foldx.sif is {size_mb:.0f} MB. CHTC asks for files over 100 MB to go through "
              f"/staging; see README before submitting thousands of jobs.")

    run_h = max(6, 6 * C.TARGET_JOB_HOURS)
    res = RESOURCES.format(run_h=run_h, run_s=int(run_h * 3600))
    write("run_repair.sh", f"""#!/bin/bash
# 3 rounds of RepairPDB on the cleaned WT -> wt_r3.pdb (+ repair_logs.tar.gz).
# On failure both output files still exist (wt_r3.pdb empty) so HTCondor returns the logs
# instead of holding the job; exit 1 tells DAGMan to retry.
FOLDX="apptainer exec foldx.sif {C.FOLDX_BIN}"
cp wt_clean.pdb r0.pdb
status=0
for i in 1 2 3; do
  $FOLDX --command=RepairPDB --pdb=r$((i-1)).pdb > repair_round$i.log 2>&1
  if [ ! -s r$((i-1))_Repair.pdb ]; then
    echo "RepairPDB round $i produced no output" >&2; tail -50 repair_round$i.log >&2; status=1; break
  fi
  mv r$((i-1))_Repair.pdb r$i.pdb
done
if [ $status = 0 ]; then cp r3.pdb wt_r3.pdb; else : > wt_r3.pdb; fi
tar -czf repair_logs.tar.gz repair_round*.log $(ls *.fxout 2>/dev/null)
exit $status
""", 0o755)
    write("run_buildmodel.sh", f"""#!/bin/bash
# BuildModel for one chunk -> chunk_<id>.tar.gz containing Average_/Dif_/Raw_ fxout + log.
# On failure the tarball still holds the FoldX log (so HTCondor returns it instead of holding
# the job) and the script exits 1 so DAGMan retries; check.py counts the chunk as missing.
CHUNK=$1
FOLDX="apptainer exec foldx.sif {C.FOLDX_BIN}"
$FOLDX --command=BuildModel --pdb=wt_r3.pdb --mutant-file=individual_list_${{CHUNK}}.txt \\
  --numberOfRuns={C.NUMBER_OF_RUNS} --out-pdb=false > buildmodel_${{CHUNK}}.log 2>&1
status=0
if ! ls Average_*.fxout >/dev/null 2>&1; then
  echo "no Average fxout for chunk $CHUNK" >&2; tail -50 buildmodel_${{CHUNK}}.log >&2; status=1
fi
tar -czf chunk_${{CHUNK}}.tar.gz $(ls *.fxout 2>/dev/null) buildmodel_${{CHUNK}}.log individual_list_${{CHUNK}}.txt
exit $status
""", 0o755)
    write("repair.sub", f"""# 3x RepairPDB for one gene (DAG node R_<gene>; runs in the gene folder)
executable              = {T}/run_repair.sh
transfer_input_files    = {C.FOLDX_SIF}, wt_clean.pdb
should_transfer_files   = YES
when_to_transfer_output = ON_EXIT
transfer_output_files   = wt_r3.pdb, repair_logs.tar.gz
transfer_output_remaps  = "wt_r3.pdb = repaired/wt_r3.pdb; repair_logs.tar.gz = repaired/repair_logs.tar.gz"
log    = condor.log
output = /dev/null
error  = logs/repair.err
{res}queue
""")
    write("buildmodel.sub", f"""# BuildModel for one chunk (DAG node B_<gene>_<chunk>; runs in the gene folder)
executable              = {T}/run_buildmodel.sh
arguments               = $(chunk)
transfer_input_files    = {C.FOLDX_SIF}, repaired/wt_r3.pdb, lists/individual_list_$(chunk).txt
should_transfer_files   = YES
when_to_transfer_output = ON_EXIT
transfer_output_files   = chunk_$(chunk).tar.gz
transfer_output_remaps  = "chunk_$(chunk).tar.gz = results/chunk_$(chunk).tar.gz"
log    = condor.log
output = /dev/null
error  = logs/bm_$(chunk).err
{res}queue
""")
    write("noop.sub", "# placeholder for NOOP nodes (never submitted)\nexecutable = /bin/true\nqueue\n")
    write("post.sh", """#!/bin/bash
# DAG POST script: $1 gene dir, $2 node, $3 job exit code, $4 retry number, $5 max retries.
# Success -> 0. Failure with retries left -> 1 (DAGMan retries). Out of retries -> record and
# return 0, so one bad chunk doesn't stop the batch; check.py counts these afterwards.
[ "$3" = "0" ] && exit 0
[ "$4" -lt "$5" ] && exit 1
echo "$2 exit=$3" >> "$1/failed_nodes.txt"
exit 0
""", 0o755)
    write("preskip.sh", """#!/bin/bash
# DAG PRE script for BuildModel nodes: skip (exit 2 = PRE_SKIP) if the gene's repair failed
[ -s "$1/repaired/wt_r3.pdb" ] && exit 0 || exit 2
""", 0o755)
    write("dagman.config", f"""DAGMAN_MAX_JOBS_SUBMITTED = {C.MAX_JOBS_SUBMITTED}
DAGMAN_MAX_PRE_SCRIPTS = {C.MAX_PRE_SCRIPTS}
DAGMAN_MAX_POST_SCRIPTS = {C.MAX_POST_SCRIPTS}
""")

    # pilot genes
    genes = {g["uniprot"]: g for g in F.read_genes()}
    prot = F.read_proteins()
    rng = random.Random(C.PILOT_SEED)
    infos = []
    for r in csv.DictReader(open(os.path.join(T, "inputs", "pilot_genes.csv"))):
        g = genes[r["uniprot"]]
        info = F.prepare_gene(g, prot[g["uniprot"]], os.path.join(T, "pilot_genes", g["uniprot"]),
                              C.PILOT_CHUNK, max_mutations=C.PILOT_MUTATIONS, rng=rng)
        infos.append(info)
        print(f"pilot {info['uniprot']}: {info['structure_residues']} residues, "
              f"{info['n_mutations']} mutations, {info['n_chunks']} chunks")
    F.write_batch_dag(os.path.join(T, "pilot.dag"), infos, "pilot", base="pilot_genes")

    n_batches = math.ceil(len(genes) / C.GENES_PER_BATCH)
    os.makedirs(os.path.join(T, "batches"), exist_ok=True)
    os.makedirs(os.path.join(T, "reports"), exist_ok=True)
    top = [f"CONFIG {T}/dagman.config",
           f"SUBDAG EXTERNAL PILOT {T}/pilot.dag",
           f"JOB CHECK_PILOT {T}/noop.sub NOOP",
           f"SCRIPT PRE CHECK_PILOT {PY} {T}/check.py pilot",
           "PARENT PILOT CHILD CHECK_PILOT"]
    prev = "CHECK_PILOT"
    for k in range(1, n_batches + 1):
        dag = os.path.join(T, f"batch_{k}.dag")
        if not os.path.exists(os.path.join(T, "batches", f"batch_{k}.json")):
            F.write_batch_dag(dag, [], f"placeholder for batch {k}; prepare_batch.py {k} fills it")
        top += [f"SUBDAG EXTERNAL BATCH_{k} {dag}",
                f"SCRIPT PRE BATCH_{k} {PY} {T}/prepare_batch.py {k}",
                f"PARENT {prev} CHILD BATCH_{k}",
                f"JOB CHECK_{k} {T}/noop.sub NOOP",
                f"SCRIPT PRE CHECK_{k} {PY} {T}/check.py {k}",
                f"PARENT BATCH_{k} CHILD CHECK_{k}"]
        prev = f"CHECK_{k}"
    write("top.dag", "\n".join(top) + "\n")
    jobs = sum(1 + i["n_chunks"] for i in infos)
    print(f"wrote top.dag: pilot ({jobs} jobs), then {n_batches} batches of up to {C.GENES_PER_BATCH} genes")
    print(f"start with:  cd {T} && condor_submit_dag top.dag")


if __name__ == "__main__":
    main()
