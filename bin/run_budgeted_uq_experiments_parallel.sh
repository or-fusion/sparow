#!/usr/bin/env bash
# SLURM reads the #SBATCH lines below when this file is submitted with sbatch; bash ignores them.
#SBATCH -J budgeted_uq
#SBATCH -p ou_sloan_batch
#SBATCH -t 16:00:00              # wall-time limit; raise it for more macro-reps or larger budgets (partition maximum: 1 day)
#SBATCH --nodes=1
#SBATCH --ntasks=1               # one Python process, which runs the worker pool
#SBATCH --cpus-per-task=96       # half are used (see WORKERS); keep 96, so every run gets a whole node of the same type (timings depend on it)
#SBATCH --mem-per-cpu=2G         # one worker (Pyomo + solver) stays well under this
#SBATCH -o logs/budgeted_uq_%j.out
#SBATCH -e logs/budgeted_uq_%j.err

set -euo pipefail

# This script runs the same budget-aware experiments as run_budgeted_uq_experiments.sh,
# but with the macro-replications (and the pilot solves) spread over WORKERS processes.
# It works for any example module that defines get_model_ensemble_for_uq(...): change
# the user settings below. Results do not depend on WORKERS.
#
# Run it either way:
#   Laptop / workstation (from sparow/bin, with the Python env active):
#       bash run_budgeted_uq_experiments_parallel.sh
#   SLURM cluster (from sparow/bin; SLURM needs the logs folder to exist):
#       mkdir -p logs && sbatch run_budgeted_uq_experiments_parallel.sh
#   SLURM copies this file when it is submitted, so it can be edited for the next job right away.
#
# More macro-replications later: set MACRO_REP_START to the next free id and PILOT_DIR
# to the first run's folder, run again, then combine the runs (from sparow/bin) with
#       python3 -m merge_budgeted_runs RUN_DIR_1 RUN_DIR_2 --out MERGED_DIR
#
# NOTE: costs and allocations depend on the hardware, so compute the pilot on the machine
# that runs the experiment, and don't mix results from different machines.

# Folder this script lives in (sparow/bin), used to find the other scripts and files.
# sbatch runs a temporary copy of this file from elsewhere, so under SLURM the folder you
# submitted from (SLURM_SUBMIT_DIR) is used instead: submit from sparow/bin.
SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# =============================================================================
# User settings
# =============================================================================

# Python module that defines: get_model_ensemble_for_uq(...), e.g.
#   sparow_examples.uq_opf.uq_opf
#   sparow_examples.uq_facilityloc.uq_discrete_facilityloc
MODEL_MODULE="sparow_examples.uq_opf.uq_opf"

# Optional model name passed into get_model_ensemble_for_uq(...)
MODEL_NAME="HF"

# Concrete low-fidelity model choice, if the example module supports different options for the LF model
# (e.g. "dcopf" for uq_opf, "classic" for the facility-location examples)
LF_MODEL_TYPE="dcopf"

# Solver used by SPAROW for all Sample Average Approximation (SAA) solves and xhat evaluations
SOLVER="ipopt"

# If true, print progress/timing information from the main process (workers stay quiet)
VERBOSE="true"

# -----------------------------------------------------------------------------
# Candidate-solution generation
# -----------------------------------------------------------------------------

# If false, the script generates a new candidate xhat by solving one SAA on a
# sampled scenario batch of size CANDIDATE_SCEN_COUNT using CANDIDATE_SEED.
# If true, the script loads an existing xhat from XHAT_FILE.
USE_EXISTING_XHAT="true"

# Number of sampled scenarios used to generate a new candidate xhat
CANDIDATE_SCEN_COUNT=1

# Seed used only for candidate-solution generation sampling
CANDIDATE_SEED=123

# Whether candidate-generation sampling should be with replacement or without
# replacement from the finite scenario population
CANDIDATE_WITH_REPLACEMENT="false"

# Path to candidate solution file (.npy dictionary). If USE_EXISTING_XHAT=false,
# this file will be created.
XHAT_FILE="${SCRIPT_DIR}/../../sparow_examples/sparow_examples/uq_opf/xhat/candidate_xhat_sep10.npy"

# -----------------------------------------------------------------------------
# Main experiment controls
# -----------------------------------------------------------------------------

# Significance level; confidence level is 1 - ALPHA
ALPHA=0.05

# Base seed used for the main budgeted experiment workflow
MAIN_SEED=678

# Whether replication batches used in the main workflow are sampled with
# replacement from the finite scenario population
MRP_WITH_REPLACEMENT="true"

# Number of macro-replications used to estimate empirical performance metrics
# such as coverage, average upper bound, and realized improvement probability
MACRO_REPLICATIONS=100

# First macro-replication id. Runs ids MACRO_REP_START .. MACRO_REP_START + MACRO_REPLICATIONS - 1,
# so a later run with the next free id adds new, independent macro-replications.
# MACRO_REP_START + MACRO_REPLICATIONS must be at most 999.
MACRO_REP_START=0

# List of replication batch sizes n to test. Each replication-level estimator
# uses n iid sampled scenarios.
N_VALUES="10,15,20"

# List of total wall-clock budgets to test. PyApprox uses these budgets to
# recommend multifidelity allocations (m, M).
BUDGET_VALUES="400,800,1600"

# Number of shared pilot samples used to estimate covariance/correlation and
# model costs before allocating the budget. The pilot runs in parallel.
N_PILOT=100

# Folder with a saved pilot (pilot_n{n}.json) and true gap (true_gap.json) to reuse,
# e.g. an earlier run's folder. Empty: compute them and save them in this run's folder.
PILOT_DIR=""

# If true, the total budget includes the pilot-study cost.
# If false, the pilot study is treated as outside the reported budget
# (one pilot is shared by every macro-replication, so it is a one-off setup cost).
COUNT_PILOT_COST_AGAINST_BUDGET="false"

# If true, compute the exact finite-population true gap once for benchmarking
COMPUTE_TRUE_GAP="true"

# If true, write a JSON file with extra diagnostic metadata and timing info
# (merge_budgeted_runs.py needs it to check that runs belong together)
SAVE_DEBUG_JSON="true"

# If true, make the plots from the summary CSV at the end
PLOT_RESULTS="true"

# If true, run a quick check of the setup instead of the full experiment: the first n
# and first budget only, 2 macro-replications and a 10-batch pilot
SMOKE_TEST="false"

# -----------------------------------------------------------------------------
# Parallel run
# -----------------------------------------------------------------------------

# Number of worker processes: half the cores SLURM gave the job (96 -> 48), because with one worker
# per core the solves slow each other down (LF most), which distorts the HF/LF cost ratio.
# Without SLURM, 8 / 2 = 4. On a laptop, use at most its number of cores.
WORKERS="$(( ${SLURM_CPUS_PER_TASK:-8} / 2 ))"

# Cluster environment, loaded only when the `module` command exists (i.e. on the cluster)
CLUSTER_MODULE="miniforge/24.3.0-0"
CONDA_ENV="acvmrp"

# -----------------------------------------------------------------------------
# Optional artificial delays for PyApprox cost-estimation experiments
# -----------------------------------------------------------------------------
# These are useful when debugging budget allocation behavior in examples where
# HF and LF solve times are too similar to clearly separate.
HF_COST_DELAY_SECONDS=0.0
LF_COST_DELAY_SECONDS=0.0

# -----------------------------------------------------------------------------
# Output files
# -----------------------------------------------------------------------------

# Summary CSV aggregated over macro-replications
OUTPUT_SUMMARY_CSV="budgeted_uq_summary.csv"

# Per-macro-replication CSV
OUTPUT_MACRO_CSV="budgeted_uq_macrorep.csv"

# Optional debug JSON
DEBUG_JSON_FILE="budgeted_uq_debug.json"

# =============================================================================
# Environment
# =============================================================================

# `command -v module` succeeds only where the `module` command exists, i.e. on the cluster;
# on a laptop this block is skipped and the already-active Python env is used
if command -v module >/dev/null 2>&1; then
    set +u                            # turns the unset-variable check off before conda commands
    module load "${CLUSTER_MODULE}"   # makes conda available (default: miniforge/24.3.0-0)
    eval "$(conda shell.bash hook)"   # sets up `conda activate`, which batch shells don't have by default
    conda activate "${CONDA_ENV}"     # the env with sparow, pyapprox and the solvers (default: acvmrp)
    set -u                            # check for unset variables again in the rest of this script
fi

# Libraries such as NumPy/BLAS start one thread per core by default; with WORKERS
# processes that would be WORKERS x cores threads competing, so use 1 thread each
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Each time Ipopt starts, its threading library (libomp) visits every core in turn to look up the
# hardware. Many workers doing this at once queue for the same cores, which inflates the solve
# times (LF most), so turn it off. It does not change the solutions.
export KMP_AFFINITY=disabled

# Python buffers output written to a file or pipe (e.g. the SLURM log), so progress
# lines would appear late; 1 = print each line right away
export PYTHONUNBUFFERED=1

# SLURM_JOB_ID is set only inside a SLURM job; ${SLURM_JOB_ID:-} gives "" when it is
# unset, which `set -u` above would otherwise treat as an error
if [ -n "${SLURM_JOB_ID:-}" ]; then
    # solver temporary files go to the node's own disk (default: the system temp folder,
    # which on a cluster can be the slow shared file system)
    export TMPDIR="/tmp/${USER}/${SLURM_JOB_ID}"
    mkdir -p "${TMPDIR}"
    trap 'rm -rf "${TMPDIR}"' EXIT    # delete that folder when the script exits, even after an error
fi

# python3 -m run_budgeted_uq_experiments looks for the module in the current folder, so run from sparow/bin
cd "${SCRIPT_DIR}"

# -----------------------------------------------------------------------------
# Smoke test
# -----------------------------------------------------------------------------

if [ "${SMOKE_TEST}" = "true" ]; then
    # keep this example's own settings, just less of them, so the check runs in minutes;
    # ${N_VALUES%%,*} keeps the text before the first comma, i.e. the first value
    N_VALUES="${N_VALUES%%,*}"
    BUDGET_VALUES="${BUDGET_VALUES%%,*}"
    MACRO_REPLICATIONS=2
    N_PILOT=10
elif [ "${SMOKE_TEST}" != "false" ]; then
    echo "Error: SMOKE_TEST must be 'true' or 'false'"
    exit 1
fi

# =============================================================================
# Convert booleans into CLI flags
# =============================================================================

VERBOSE_FLAG=""
if [ "${VERBOSE}" = "true" ]; then
    VERBOSE_FLAG="--verbose"
elif [ "${VERBOSE}" != "false" ]; then
    echo "Error: VERBOSE must be 'true' or 'false'"
    exit 1
fi

USE_EXISTING_XHAT_FLAG=""
if [ "${USE_EXISTING_XHAT}" = "true" ]; then
    USE_EXISTING_XHAT_FLAG="--use-existing-xhat"
elif [ "${USE_EXISTING_XHAT}" != "false" ]; then
    echo "Error: USE_EXISTING_XHAT must be 'true' or 'false'"
    exit 1
fi

CANDIDATE_FLAG=""
if [ "${CANDIDATE_WITH_REPLACEMENT}" = "true" ]; then
    CANDIDATE_FLAG="--candidate-with-replacement"
elif [ "${CANDIDATE_WITH_REPLACEMENT}" = "false" ]; then
    CANDIDATE_FLAG="--candidate-without-replacement"
else
    echo "Error: CANDIDATE_WITH_REPLACEMENT must be 'true' or 'false'"
    exit 1
fi

MRP_FLAG=""
if [ "${MRP_WITH_REPLACEMENT}" = "true" ]; then
    MRP_FLAG="--mrp-with-replacement"
elif [ "${MRP_WITH_REPLACEMENT}" = "false" ]; then
    MRP_FLAG="--mrp-without-replacement"
else
    echo "Error: MRP_WITH_REPLACEMENT must be 'true' or 'false'"
    exit 1
fi

COUNT_PILOT_FLAG=""
if [ "${COUNT_PILOT_COST_AGAINST_BUDGET}" = "true" ]; then
    COUNT_PILOT_FLAG="--count-pilot-cost-against-budget"
elif [ "${COUNT_PILOT_COST_AGAINST_BUDGET}" != "false" ]; then
    echo "Error: COUNT_PILOT_COST_AGAINST_BUDGET must be 'true' or 'false'"
    exit 1
fi

TRUE_GAP_FLAG=""
if [ "${COMPUTE_TRUE_GAP}" = "true" ]; then
    TRUE_GAP_FLAG="--compute-true-gap"
elif [ "${COMPUTE_TRUE_GAP}" != "false" ]; then
    echo "Error: COMPUTE_TRUE_GAP must be 'true' or 'false'"
    exit 1
fi

SAVE_DEBUG_FLAG=""
if [ "${SAVE_DEBUG_JSON}" = "true" ]; then
    SAVE_DEBUG_FLAG="--save-debug-json"
elif [ "${SAVE_DEBUG_JSON}" != "false" ]; then
    echo "Error: SAVE_DEBUG_JSON must be 'true' or 'false'"
    exit 1
fi

if [ "${PLOT_RESULTS}" != "true" ] && [ "${PLOT_RESULTS}" != "false" ]; then
    echo "Error: PLOT_RESULTS must be 'true' or 'false'"
    exit 1
fi

# An array keeps --pilot-dir out of the command when PILOT_DIR is empty
PILOT_DIR_ARGS=()
if [ -n "${PILOT_DIR}" ]; then
    PILOT_DIR_ARGS=(--pilot-dir "${PILOT_DIR}")
fi

echo "=== Running budgeted UQ experiments in parallel ==="
echo "Host: $(hostname)"
echo "Workers: ${WORKERS}"
echo "Model module: ${MODEL_MODULE}"
echo "Model name: ${MODEL_NAME}"
echo "LF model type: ${LF_MODEL_TYPE}"
echo "Solver: ${SOLVER}"
echo "Use existing xhat: ${USE_EXISTING_XHAT}"
echo "xhat file: ${XHAT_FILE}"
echo "Main seed: ${MAIN_SEED}"
echo "Macro replications: ${MACRO_REPLICATIONS} (ids from ${MACRO_REP_START})"
echo "n values: ${N_VALUES}"
echo "Budget values: ${BUDGET_VALUES}"
echo "Pilot samples: ${N_PILOT}"
echo "Pilot folder: ${PILOT_DIR:-the run folder (computed there)}"
echo "Smoke test: ${SMOKE_TEST}"

# The pilot is always shared across macro-replications here: a fresh pilot per
# macro-replication (--redo-pilot-per-macrorep) only runs serially.
# tee keeps the output on screen / in the SLURM log and lets us find the summary CSV for plotting.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    # temporary copy of the output in the node's /tmp (TMPDIR above), used to find the summary CSV to plot;
    # deleted at the end, because SLURM already saves the same output in logs/ (#SBATCH -o above)
    CLI_LOG="$(mktemp)"
    # follow SLURM's own log, because the temporary copy can only be read on the compute node
    PROGRESS_LOG="${SCRIPT_DIR}/logs/budgeted_uq_${SLURM_JOB_ID}.out"
else
    # without SLURM nothing else saves the output, so keep this log to look back at later
    mkdir -p "${SCRIPT_DIR}/logs"
    # date and time in the name, so a new run doesn't overwrite an older log
    CLI_LOG="${SCRIPT_DIR}/logs/budgeted_uq_$(date +%Y%m%d_%H%M%S).log"
    PROGRESS_LOG="${CLI_LOG}"
fi
# printed before the run starts, so you can follow it from the beginning
echo "Follow the progress from another terminal with: tail -f \"${PROGRESS_LOG}\""

python3 -m run_budgeted_uq_experiments \
    --model-module "${MODEL_MODULE}" \
    --model-name "${MODEL_NAME}" \
    --lf-model-type "${LF_MODEL_TYPE}" \
    --solver-name "${SOLVER}" \
    ${VERBOSE_FLAG} \
    --xhat-file "${XHAT_FILE}" \
    ${USE_EXISTING_XHAT_FLAG} \
    --candidate-scen-count "${CANDIDATE_SCEN_COUNT}" \
    --candidate-seed "${CANDIDATE_SEED}" \
    ${CANDIDATE_FLAG} \
    --alpha "${ALPHA}" \
    --main-seed "${MAIN_SEED}" \
    ${MRP_FLAG} \
    --macro-replications "${MACRO_REPLICATIONS}" \
    --macro-rep-start "${MACRO_REP_START}" \
    --workers "${WORKERS}" \
    "${PILOT_DIR_ARGS[@]}" \
    --n-values "${N_VALUES}" \
    --budget-values "${BUDGET_VALUES}" \
    --n-pilot "${N_PILOT}" \
    ${COUNT_PILOT_FLAG} \
    --reuse-pilot-across-macroreps \
    ${TRUE_GAP_FLAG} \
    ${SAVE_DEBUG_FLAG} \
    --hf-cost-delay-seconds "${HF_COST_DELAY_SECONDS}" \
    --lf-cost-delay-seconds "${LF_COST_DELAY_SECONDS}" \
    --output-summary-csv "${OUTPUT_SUMMARY_CSV}" \
    --output-macro-csv "${OUTPUT_MACRO_CSV}" \
    --debug-json-file "${DEBUG_JSON_FILE}" | tee "${CLI_LOG}"

if [ "${PLOT_RESULTS}" = "true" ]; then
    # the run folder's name has a timestamp, so read the summary CSV's path from the run's output
    SUMMARY_CSV_PATH=$(grep "Wrote summary CSV:" "${CLI_LOG}" | tail -n 1 | sed 's/.*Wrote summary CSV: //' || true)
    if [ -n "${SUMMARY_CSV_PATH}" ]; then
        python3 "${SCRIPT_DIR}/plot_budgeted_uq_results.py" "${SUMMARY_CSV_PATH}"
        echo "Plots created next to ${SUMMARY_CSV_PATH}"
    else
        # the path is only printed with VERBOSE=true
        echo "Summary CSV path not found in the output (VERBOSE=false?); plot with plot_budgeted_uq_results.py."
    fi
fi
if [ -n "${SLURM_JOB_ID:-}" ]; then
    rm -f "${CLI_LOG}"    # delete only the temporary copy; without SLURM the file is the only log, so keep it
fi

echo "Budgeted UQ experiment run complete."
