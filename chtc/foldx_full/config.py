"""Settings for the automated FoldX run. Edit here, not in the other scripts."""
import os

TOP = os.path.dirname(os.path.abspath(__file__))  # ~/foldx_full on ap2001

# FoldX
FOLDX_SIF = os.path.join(TOP, "foldx.sif")  # copy ~/foldx_container/foldx.sif here (see README)
FOLDX_BIN = "/foldx_Linux_1/foldx_20270131"  # this FoldX build stops working after 2027-01-31
NUMBER_OF_RUNS = 3  # BuildModel --numberOfRuns, same as the earlier runs

# pilot: genes from ../foldx_pilot/pilot_genes.csv, a random sample of mutations each
PILOT_MUTATIONS = 100
PILOT_CHUNK = 20
PILOT_SEED = 7

# full run
GENES_PER_BATCH = 500  # genes taken in batch_order, so each batch is a random subset
TARGET_JOB_HOURS = 1.0  # chunk sizes are set from the pilot timing to hit this per job
MIN_CHUNK, MAX_CHUNK = 5, 400
MAX_TOTAL_CPU_HOURS = 400000  # stop before batch 1 if the pilot predicts more than this
MIN_IDENTITY = 0.90  # a continuous stretch of the chain must match UniProt this well to be kept
MIN_SEGMENT = 5  # stretches shorter than this reuse the previous stretch's offset
MIN_STRUCTURE_RESIDUES = 20  # fewer matching residues than this -> try the next structure
KEEP_DOWNLOADS = False  # delete each downloaded mmCIF after its chain is extracted (disk quota)
PREP_THREADS = 4  # parallel downloads while preparing a batch on the access point

# automatic fixes and stop rules
MAX_RETRIES = 3  # per job; DAGMan resubmits a failed job up to this many times
MAX_SKIPPED_GENE_FRACTION = 0.10  # genes with no usable structure (e.g. only short peptides solved)
MAX_FAILED_GENE_FRACTION = 0.05  # genes whose FoldX jobs failed after all retries
MAX_FAILED_CHUNK_FRACTION = 0.05
DDG_MEDIAN_RANGE = (-1.0, 5.0)  # kcal/mol; median ddG of a gene set outside this is suspicious
DDG_EXTREME = 50.0
MAX_EXTREME_FRACTION = 0.05

# HTCondor throttles
MAX_JOBS_SUBMITTED = 3000
MAX_PRE_SCRIPTS = 20
MAX_POST_SCRIPTS = 20
