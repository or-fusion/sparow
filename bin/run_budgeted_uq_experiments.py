"""
Run budget-aware multifidelity UQ experiments for stochastic programs.

Workflow overview
-----------------
For each requested scenario-batch size n and each total budget B:

1. Load or generate one candidate first-stage solution, xhat.
2. Optionally compute the true finite-population optimality gap once as a benchmark.
3. Run one pilot study per n, on N_pilot shared scenario batches, to estimate:
   - HF/LF model costs (mean wall-clock seconds of the pilot's own solves),
   - covariance / correlation between the HF and LF replication-level outputs.
   The pilot and true gap can be saved in --pilot-dir and reused by later runs.
4. Use PyApprox to recommend the total HF and LF sample counts under the requested budget.
5. Translate the PyApprox allocation into ACV-MRP counts:
       m = number of paired HF/LF replications
       M = number of additional LF-only replications
6. Run, for each macro-replication (all three estimators share the macro-rep's scenario batches):
   - ACV-MRP using (m, M),
   - HF-only same-total-budget baseline,
   - HF-only paired-only baseline using the same paired count m. Its batches are the
     first m of HF same-budget's, so its statistics reuse those values without re-solving.
7. Aggregate the resulting macro-replication outputs into a summary CSV, and compare
   the pilot's estimates with values pooled from all macro-reps (posthoc_pilot_check.csv).

Parallel runs
-------------
With --workers K, the pilot solves, the true gap and the macro-replications run in a
pool of K processes; one macro-replication is one task. Results do not depend on K,
because every macro-replication draws its batches from its own seed.
Use --macro-rep-start to run more macro-replications later, and
merge_budgeted_runs.py to combine the runs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sparow.conf_intervals.experiment_helpers import (
    parse_int_list,
    parse_float_list,
    safe_float,
    mean_or_nan,
    var_or_nan,
    make_run_directory,
    place_output_in_run_dir,
    write_csv,
    write_debug_json,
    log,
    parse_solver_options,
    load_or_generate_candidate_xhat,
    compute_true_gap_with_timer,
    load_model_ensemble_for_uq,
    elapsed_seconds,
    run_standard_mrp,
    run_acvmrp,
)

from sparow.conf_intervals.pyapprox_helpers import (
    run_pyapprox_pilot,
    allocate_pyapprox_budget,
    hf_replications_for_same_budget,
    draw_pilot_batches,
    evaluate_pilot_batch,
    build_pilot_record,
    pilot_info_from_dict,
    machine_info,
    save_json_record,
    load_json_record,
    posthoc_pilot_check,
)
from sparow.conf_intervals.standard_mrp import mrp_stats_from_values

# build_macro_seed's 1000 * budget_idx term collides with macro-rep ids from 1000 on,
# so --macro-rep-start + --macro-replications must stay at or below this
MAX_MACRO_REP_END = 999

# =============================================================================
# CLI parsing and related helpers
# =============================================================================


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run budget-aware UQ experiments using PyApprox + ACV-MRP."
    )

    parser.add_argument("--model-module", required=True)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--lf-model-type", type=str, default=None)
    parser.add_argument("--use-integer", action="store_true")

    parser.add_argument("--solver-name", default="gurobi_direct")
    parser.add_argument("--solver-options", default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--alpha", type=float, default=0.05)

    parser.add_argument("--xhat-file", required=True)
    parser.add_argument("--use-existing-xhat", action="store_true")

    parser.add_argument("--candidate-with-replacement", action="store_true")
    parser.add_argument("--candidate-without-replacement", action="store_true")

    parser.add_argument("--mrp-with-replacement", action="store_true")
    parser.add_argument("--mrp-without-replacement", action="store_true")

    parser.add_argument("--candidate-scen-count", type=int, default=None)
    parser.add_argument("--candidate-seed", type=int, default=12345)
    parser.add_argument("--main-seed", type=int, default=54321)

    parser.add_argument("--macro-replications", type=int, default=10)
    parser.add_argument(
        "--macro-rep-start",
        type=int,
        default=0,
        help="First macro-replication id; runs ids S..S+R-1, so a later run can add more macro-reps.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes; one macro-replication per task.",
    )
    parser.add_argument(
        "--pilot-dir",
        type=str,
        default=None,
        help="Folder for pilot_n{n}.json and true_gap.json: reused if they match, else computed and saved. Default: the run folder.",
    )
    parser.add_argument("--n-values", type=str, required=True)
    parser.add_argument("--budget-values", type=str, required=True)
    parser.add_argument("--n-pilot", type=int, default=10)

    parser.add_argument("--count-pilot-cost-against-budget", action="store_true")
    parser.add_argument(
        "--reuse-pilot-across-macroreps",
        action="store_true",
        help="Reuse one pilot study for each fixed n across all macro-replications.",
    )
    parser.add_argument(
        "--redo-pilot-per-macrorep",
        action="store_true",
        help="Force a fresh pilot study within each macro-replication.",
    )

    parser.add_argument("--compute-true-gap", action="store_true")
    parser.add_argument("--save-debug-json", action="store_true")

    parser.add_argument("--hf-cost-delay-seconds", type=float, default=0.0)
    parser.add_argument("--lf-cost-delay-seconds", type=float, default=0.0)

    parser.add_argument("--output-summary-csv", type=str, required=True)
    parser.add_argument("--output-macro-csv", type=str, required=True)
    parser.add_argument("--debug-json-file", type=str, default="budgeted_uq_debug.json")

    return parser.parse_args()


def interpret_candidate_sampling_flags(args) -> bool:
    """Translate candidate sampling with vs without replacement flags into a boolean."""
    if args.candidate_with_replacement and args.candidate_without_replacement:
        raise ValueError(
            "Choose only one of --candidate-with-replacement or --candidate-without-replacement."
        )
    candidate_with_replacement = True
    if args.candidate_without_replacement:
        candidate_with_replacement = False
    return candidate_with_replacement


def interpret_mrp_sampling_flags(args) -> bool:
    """Translate main sampling with vs without replacement flags into a boolean."""
    if args.mrp_with_replacement and args.mrp_without_replacement:
        raise ValueError(
            "Choose only one of --mrp-with-replacement or --mrp-without-replacement."
        )
    mrp_with_replacement = True
    if args.mrp_without_replacement:
        mrp_with_replacement = False
    return mrp_with_replacement


def interpret_pilot_reuse_flags(args) -> bool:
    """Default behavior is to reuse pilot across macro-replications."""
    if args.reuse_pilot_across_macroreps and args.redo_pilot_per_macrorep:
        raise ValueError(
            "Choose only one of --reuse-pilot-across-macroreps or --redo-pilot-per-macrorep."
        )
    if args.redo_pilot_per_macrorep:
        return False
    return True


# ============================================================================
# Helpers for running each macro-replication
# ============================================================================


def build_macro_seed(base_seed: int, n: int, budget_idx: int, macro_rep: int) -> int:
    """
    Build a deterministic seed for one macro-replication.
    We need to use distinct streams per (n, budget, macro-rep) configuration.
    """
    return int(base_seed + 100000 * n + 1000 * budget_idx + macro_rep)


def run_one_macrorep(
    *,
    args,
    model_module_name: str,
    model_name: Optional[str],
    lf_model_type: str,
    xhat,
    n: int,
    budget: float,
    budget_idx: int,
    macro_rep: int,
    alpha: float,
    main_with_replacement: bool,
    pilot_info,
    count_pilot_cost_against_budget: bool,
    true_gap: float,
    t0: float,
):
    """
    Run one macro-replication for one (n, budget) configuration.

    STEPS:
      1. gets the PyApprox-recommended multifidelity allocation,
      2. gets the same-budget HF-only allocation,
      3. runs ACV-MRP,
      4. runs the HF-only same-budget baseline, and gets the HF-only paired-only
         baseline from its first m values (same batches, so no re-solve),
      5. records the resulting estimators, intervals, diagnostics, and timings.

    Self-contained (its own ensemble and seed), so macro-reps can run in any
    order or process and give the same row.
    """
    verbose = args.verbose

    # Get specific seed for this macro-replication
    macro_seed = build_macro_seed(args.main_seed, n, budget_idx, macro_rep)

    # Rebuild the ensemble with this macro-rep's specific seed, so that the scenario
    # sampling streams used by ACV-MRP and HF-only baselines are tied to this
    # specific macro-replication.
    ensemble = load_model_ensemble_for_uq(
        model_module_name=model_module_name,
        model_name=model_name,
        use_integer=args.use_integer,
        seed=macro_seed,
        with_replacement=main_with_replacement,
        lf_model_type=lf_model_type,
    )
    hf_model = ensemble.high_fidelity_model()

    # Use the pilot covariance and cost information to allocate the total budget
    alloc = allocate_pyapprox_budget(
        pilot_info=pilot_info,
        total_budget=budget,
        n_pilot=args.n_pilot,
        count_pilot_cost_against_budget=count_pilot_cost_against_budget,
    )

    # If no positive budget remains after optionally charging the pilot cost,
    # we set "allocation_feasible" to false and end the macro-replication.
    if not alloc["allocation_feasible"]:
        return {
            "allocation_feasible": False,
            "lf_model_type": lf_model_type,
            "n": n,
            "budget": budget,
            "budget_index": budget_idx,
            "macro_replication": macro_rep,
            "estimated_pilot_cost": alloc["estimated_pilot_cost"],
            "remaining_budget": alloc["remaining_budget"],
        }

    # These are the ACV-MRP counts implied by the multifidelity allocation:
    # m = paired HF/LF replications,
    # M = additional LF-only replications.
    m_paired = alloc["m_paired"]
    M_additional_lf = alloc["M_additional_lf"]

    # Construct the same-total-budget HF-only baseline using PyApprox's
    # single-fidelity MC allocator
    hf_budget_alloc = hf_replications_for_same_budget(
        pilot_info=pilot_info,
        total_budget=budget,
        n_pilot=args.n_pilot,
        count_pilot_cost_against_budget=count_pilot_cost_against_budget,
        verbose=verbose,
        t0=t0,
    )
    hf_same_budget_m = hf_budget_alloc["hf_pyapprox_count"]

    # The paired-HF-only baseline uses the same number of HF replications as the
    # paired portion of ACV, but does not spend any extra budget on LF samples.
    hf_paired_only_m = m_paired

    # Discard configurations that do not have enough samples,
    # and end the macro-replication.
    if m_paired < 2 or hf_same_budget_m < 2 or hf_paired_only_m < 2:
        return {
            "allocation_feasible": False,
            "lf_model_type": lf_model_type,
            "n": n,
            "budget": budget,
            "budget_index": budget_idx,
            "macro_replication": macro_rep,
            "estimated_pilot_cost": alloc["estimated_pilot_cost"],
            "remaining_budget": alloc["remaining_budget"],
            "m_paired": m_paired,
            "M_additional_lf": M_additional_lf,
            "hf_same_budget_m": hf_same_budget_m,
            "hf_paired_only_m": hf_paired_only_m,
        }

    row = {
        "allocation_feasible": True,
        "lf_model_type": lf_model_type,
        "n": n,
        "budget": float(budget),
        "budget_index": int(budget_idx),
        "macro_replication": int(macro_rep),
        "alpha": float(alpha),
        "estimated_pilot_cost": float(alloc["estimated_pilot_cost"]),
        "remaining_budget": float(alloc["remaining_budget"]),
        "estimated_hf_cost": float(pilot_info["costs_np"][0]),
        "estimated_lf_cost": float(pilot_info["costs_np"][1]),
        "pilot_rho_hat": float(pilot_info["rho_hat_pilot"]),
        "predicted_pyapprox_std": float(alloc["predicted_pyapprox_std"]),
        "predicted_pyapprox_var": float(alloc["predicted_pyapprox_var"]),
        "hf_budget_predicted_std": float(hf_budget_alloc["hf_predicted_mc_std"]),
        "pyapprox_hf_total": int(alloc["pyapprox_hf_total"]),
        "pyapprox_lf_total": int(alloc["pyapprox_lf_total"]),
        "m_paired": int(m_paired),
        "M_additional_lf": int(M_additional_lf),
        "hf_same_budget_m": int(hf_same_budget_m),
        "hf_paired_only_m": int(hf_paired_only_m),
        "true_gap": float(true_gap) if true_gap is not None else float("nan"),
    }

    # ---------------------------
    # ACV-MRP
    # ---------------------------
    acv_start = time.time()
    log(
        (
            f"Running ACV-MRP for macro-rep {macro_rep + 1}/{args.macro_replications}, "
            f"n={n}, budget={budget}, m={m_paired}, M={M_additional_lf}"
        ),
        t0=t0,
        verbose=verbose,
    )

    # This is the multifidelity estimator under the PyApprox-recommended
    # budget split between HF and LF evaluations.
    # NOTE: seed= below is not used for sampling (only copied into results["seed"], which isn't saved). ACV and both HF baselines draw from this macro-rep's sampler (macro_seed), so batch k is shared.
    acv_results = run_acvmrp(
        ensemble=ensemble,
        xhat=xhat,
        n=n,
        m=m_paired,
        M=M_additional_lf,
        alpha=alpha,
        # specific seed for this macro-replication, along with offset to use distinct stream
        seed=macro_seed + 1000000,
        with_replacement=main_with_replacement,
        solver_name=args.solver_name,
        solver_options=parse_solver_options(args.solver_options),
        verbose=False,
    )
    acv_elapsed = time.time() - acv_start

    # ---------------------------
    # HF-only same-total-budget
    # ---------------------------
    hf_budget_start = time.time()
    log(
        (
            f"Running HF-only same-budget baseline for macro-rep {macro_rep + 1}, "
            f"n={n}, budget={budget}, m={hf_same_budget_m}"
        ),
        t0=t0,
        verbose=verbose,
    )

    # This baseline spends the same total budget as ACVMRP, but allocates it all to
    # HF replications instead of splitting it between HF and LF.
    hf_budget_results = run_standard_mrp(
        model=hf_model,
        xhat=xhat,
        n=n,
        m=hf_same_budget_m,
        alpha=alpha,
        # specific seed for this macro-replication, along with offset to use distinct stream
        seed=macro_seed + 2000000,
        with_replacement=main_with_replacement,
        solver_name=args.solver_name,
        solver_options=parse_solver_options(args.solver_options),
        verbose=False,
    )
    hf_budget_elapsed = time.time() - hf_budget_start

    # ---------------------------
    # HF-only paired-only
    # ---------------------------
    # This baseline isolates the value of the LF computation by comparing ACVMRP
    # against an HF-only run that uses only the same paired HF count m.
    log(
        (
            f"HF-only paired-count baseline for macro-rep {macro_rep + 1}, n={n}, "
            f"paired m={hf_paired_only_m}: reusing the first {hf_paired_only_m} of "
            f"{hf_same_budget_m} HF same-budget replications (no re-solve)"
        ),
        t0=t0,
        verbose=verbose,
    )

    # with a shared pilot, ACV's m HF solves fit in the budget, so m <= m_HF;
    # checked because [:m] would otherwise silently return fewer than m values
    if hf_paired_only_m > hf_same_budget_m:
        raise RuntimeError(
            f"Paired count m={hf_paired_only_m} exceeds HF same-budget m_HF={hf_same_budget_m}; "
            "cannot reuse HF same-budget values for the paired-only baseline."
        )

    # HF batches 0..m-1 = HF same-budget's first m; reuse their values, no re-solve
    hf_paired_results = mrp_stats_from_values(
        hf_budget_results["replication_values"][:hf_paired_only_m], alpha
    )
    # time those m solves took inside HF same-budget (estimated: only its total is measured)
    hf_paired_elapsed = hf_budget_elapsed * hf_paired_only_m / hf_same_budget_m

    # Store ACVMRP outputs
    row.update(
        {
            "acv_point_estimate": float(acv_results["point_estimate"]),
            "acv_point_estimate_hf_only_paired_reference": float(
                acv_results["point_estimate_hf_only"]
            ),
            "acv_ci_lower": float(acv_results["ci_lower"]),
            "acv_ci_upper": float(acv_results["ci_upper"]),
            "acv_half_width": float(acv_results["half_width"]),
            "acv_standard_error": float(acv_results["standard_error_acv"]),
            "acv_variance_estimator": float(acv_results["variance_acv_estimator"]),
            "acv_sample_variance_F": float(acv_results["sample_variance_F"]),
            "acv_sample_variance_G_paired": float(
                acv_results["sample_variance_G_paired"]
            ),
            "acv_sample_covariance_FG": float(acv_results["sample_covariance_FG"]),
            "acv_alpha_hat": float(acv_results["control_variate_coefficient"]),
            "acv_rho_hat": float(acv_results["sample_correlation"]),
            "acv_variance_reduction_factor": float(
                acv_results["variance_reduction_factor"]
            ),
        }
    )
    # ACV's raw paired gaps, in rep order 0..m-1; pooled later by posthoc_pilot_check.
    # .tolist(): str(ndarray) drops commas and truncates long arrays
    row["acv_F_values"] = acv_results["F_values"].tolist()
    row["acv_G_paired_values"] = acv_results["G_paired_values"].tolist()

    # Store HF same-budget outputs
    row.update(
        {
            "hf_budget_point_estimate": float(hf_budget_results["point_estimate"]),
            "hf_budget_ci_lower": float(hf_budget_results["ci_lower"]),
            "hf_budget_ci_upper": float(hf_budget_results["ci_upper"]),
            "hf_budget_half_width": float(hf_budget_results["half_width"]),
            "hf_budget_sample_variance": float(hf_budget_results["sample_variance"]),
            "hf_budget_sample_std": float(hf_budget_results["sample_std"]),
            "hf_budget_t_statistic": float(hf_budget_results["t_statistic"]),
        }
    )

    # Store HF paired-only outputs
    row.update(
        {
            "hf_paired_only_point_estimate": float(hf_paired_results["point_estimate"]),
            "hf_paired_only_ci_lower": float(hf_paired_results["ci_lower"]),
            "hf_paired_only_ci_upper": float(hf_paired_results["ci_upper"]),
            "hf_paired_only_half_width": float(hf_paired_results["half_width"]),
            "hf_paired_only_sample_variance": float(
                hf_paired_results["sample_variance"]
            ),
            "hf_paired_only_sample_std": float(hf_paired_results["sample_std"]),
            "hf_paired_only_t_statistic": float(hf_paired_results["t_statistic"]),
        }
    )

    # Same-total-budget variance reduction factor.
    # Both quantities in this ratio are estimator variances, so the HF-only
    # per-replication sample variance is divided by its own replication count
    # before being compared against the ACV estimator variance.

    # row["hf_budget_sample_variance"] is the sample variance of individual
    # high-fidelity replication outputs, denoted s_F^{2} (replication-level variance).

    # Then s_F^{2} /m is the variance of the sample mean estimator of the HF-only baseline
    hf_budget_estimator_variance = (
        row["hf_budget_sample_variance"] / hf_same_budget_m
        if hf_same_budget_m > 0
        else float("nan")
    )
    row["hf_budget_variance_estimator"] = float(hf_budget_estimator_variance)

    row["same_budget_variance_reduction_factor"] = (
        float(hf_budget_estimator_variance / row["acv_variance_estimator"])
        if row["acv_variance_estimator"] > 0.0
        else float("nan")
    )

    # Coverage indicators: recording whether the estimated confidence interval
    # contains the true population quantity of interest (obtained from benchmark)
    if true_gap is None or math.isnan(true_gap):
        row["acv_covers_true_gap"] = float("nan")
        row["hf_budget_covers_true_gap"] = float("nan")
        row["hf_paired_only_covers_true_gap"] = float("nan")
    else:
        row["acv_covers_true_gap"] = int(true_gap <= row["acv_ci_upper"])
        row["hf_budget_covers_true_gap"] = int(true_gap <= row["hf_budget_ci_upper"])
        row["hf_paired_only_covers_true_gap"] = int(
            true_gap <= row["hf_paired_only_ci_upper"]
        )

    # Realized-improvement indicators track how often ACV gives a smaller
    # realized conf interval upper bound or point estimate than the chosen HF-only baseline.
    row["acv_improves_over_hf_budget"] = int(
        row["acv_ci_upper"] < row["hf_budget_ci_upper"]
    )
    row["acv_improves_over_hf_paired_only"] = int(
        row["acv_ci_upper"] < row["hf_paired_only_ci_upper"]
    )
    row["acv_point_improves_over_hf_budget"] = int(
        row["acv_point_estimate"] < row["hf_budget_point_estimate"]
    )
    row["acv_point_improves_over_hf_paired_only"] = int(
        row["acv_point_estimate"] < row["hf_paired_only_point_estimate"]
    )

    # Keep per-method timings for profiling.
    row["elapsed_acv_seconds"] = float(acv_elapsed)
    row["elapsed_hf_budget_seconds"] = float(hf_budget_elapsed)
    row["parallel_estimated_elapsed_hf_paired_only_seconds"] = float(hf_paired_elapsed)
    # measured time actually spent: HF paired-only solves nothing of its own
    row["elapsed_total_macrorep_seconds"] = float(acv_elapsed + hf_budget_elapsed)

    # Share of the budget each estimator actually used; far from 1 means the
    # pilot's cost estimates were off
    row["acv_spend_ratio"] = float(acv_elapsed / budget)
    row["hf_budget_spend_ratio"] = float(hf_budget_elapsed / budget)

    return row


# =============================================================================
# Summary metrics
# =============================================================================


def summarize_macrorep_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Aggregate per-macro-replication rows into summary rows.

    Each summary row corresponds to one fixed (n, budget) pair. The metrics
    reported here aggregate the results to report:
      - empirical coverage,
      - average upper bound,
      - average point estimate,
      - realized improvement probability,
      - empirical variance of point estimators,
      - average correlation / alpha / allocations.
    """
    grouped = defaultdict(list)

    # Only look at experiments where enough budget was actually available to complete the experiment
    for row in rows:
        if not row.get("allocation_feasible", False):
            continue

        # Use the tuple (n, budget) as the grouping key, so that all macro-reps
        # from the same parameter configuration are collected together.
        grouped[(row["n"], row["budget"])].append(row)

    summary_rows = []

    # grouped.items() returns pairs of the form: ((n, budget), subrows)
    # where:
    #   - (n, budget) is the parameter configuration,
    #   - subrows is the list of macro-replication rows for that configuration.
    # We sort by n first, then by budget
    for (n, budget), subrows in sorted(
        grouped.items(), key=lambda x: (x[0][0], x[0][1])
    ):
        out = {
            "lf_model_type": subrows[0]["lf_model_type"],
            "n": int(n),
            "budget": float(budget),
            "R": int(len(subrows)),
            "alpha": float(subrows[0]["alpha"]),
            "true_gap": float(subrows[0]["true_gap"]),
            "estimated_hf_cost_mean": mean_or_nan(
                [r["estimated_hf_cost"] for r in subrows]
            ),
            "estimated_lf_cost_mean": mean_or_nan(
                [r["estimated_lf_cost"] for r in subrows]
            ),
            "pilot_cost_mean": mean_or_nan(
                [r["estimated_pilot_cost"] for r in subrows]
            ),
            "remaining_budget_mean": mean_or_nan(
                [r["remaining_budget"] for r in subrows]
            ),
            "pilot_rho_hat_mean": mean_or_nan([r["pilot_rho_hat"] for r in subrows]),
            "predicted_pyapprox_std_mean": mean_or_nan(
                [r["predicted_pyapprox_std"] for r in subrows]
            ),
            "m_paired_mean": mean_or_nan([r["m_paired"] for r in subrows]),
            "M_additional_lf_mean": mean_or_nan(
                [r["M_additional_lf"] for r in subrows]
            ),
            "hf_same_budget_m_mean": mean_or_nan(
                [r["hf_same_budget_m"] for r in subrows]
            ),
            "hf_paired_only_m_mean": mean_or_nan(
                [r["hf_paired_only_m"] for r in subrows]
            ),
        }

        # Average point estimates and upper bounds
        out["avg_acv_point_estimate"] = mean_or_nan(
            [r["acv_point_estimate"] for r in subrows]
        )
        out["avg_acv_ci_upper"] = mean_or_nan([r["acv_ci_upper"] for r in subrows])

        out["avg_hf_budget_point_estimate"] = mean_or_nan(
            [r["hf_budget_point_estimate"] for r in subrows]
        )
        out["avg_hf_budget_ci_upper"] = mean_or_nan(
            [r["hf_budget_ci_upper"] for r in subrows]
        )

        out["avg_hf_paired_only_point_estimate"] = mean_or_nan(
            [r["hf_paired_only_point_estimate"] for r in subrows]
        )
        out["avg_hf_paired_only_ci_upper"] = mean_or_nan(
            [r["hf_paired_only_ci_upper"] for r in subrows]
        )

        # Average uncertainty margins added to each point estimator (i.e. - interval "half width")
        out["avg_acv_half_width"] = mean_or_nan([r["acv_half_width"] for r in subrows])
        out["avg_hf_budget_half_width"] = mean_or_nan(
            [r["hf_budget_half_width"] for r in subrows]
        )
        out["avg_hf_paired_only_half_width"] = mean_or_nan(
            [r["hf_paired_only_half_width"] for r in subrows]
        )

        # Empirical coverage: the fraction of macro-reps whose upper bound
        # contains the true optimality gap benchmark.
        acv_cov = [
            r["acv_covers_true_gap"]
            for r in subrows
            if not math.isnan(r["acv_covers_true_gap"])
        ]
        hf_budget_cov = [
            r["hf_budget_covers_true_gap"]
            for r in subrows
            if not math.isnan(r["hf_budget_covers_true_gap"])
        ]
        hf_paired_cov = [
            r["hf_paired_only_covers_true_gap"]
            for r in subrows
            if not math.isnan(r["hf_paired_only_covers_true_gap"])
        ]

        out["empirical_coverage_acv"] = mean_or_nan(acv_cov)
        out["empirical_coverage_hf_budget"] = mean_or_nan(hf_budget_cov)
        out["empirical_coverage_hf_paired_only"] = mean_or_nan(hf_paired_cov)

        # Realized improvement probabilities
        # How often ACV gives a smaller realized upper bound than each HF-only comparator
        out["prob_acv_improves_over_hf_budget"] = mean_or_nan(
            [r["acv_improves_over_hf_budget"] for r in subrows]
        )
        out["prob_acv_improves_over_hf_paired_only"] = mean_or_nan(
            [r["acv_improves_over_hf_paired_only"] for r in subrows]
        )

        # Average correlation / coefficient
        out["avg_acv_rho_hat"] = mean_or_nan([r["acv_rho_hat"] for r in subrows])
        out["avg_acv_alpha_hat"] = mean_or_nan([r["acv_alpha_hat"] for r in subrows])
        out["avg_acv_variance_reduction_factor"] = mean_or_nan(
            [r["acv_variance_reduction_factor"] for r in subrows]
        )

        # Same-total-budget variance reduction factor, averaged over the R
        # macro-replications. Non-finite entries are droppeds
        out["avg_same_budget_variance_reduction_factor"] = mean_or_nan(
            [
                r["same_budget_variance_reduction_factor"]
                for r in subrows
                if np.isfinite(
                    safe_float(r.get("same_budget_variance_reduction_factor"))
                )
            ]
        )

        # Empirical variances of point estimators across macro-replications
        out["empirical_variance_acv_point"] = var_or_nan(
            [r["acv_point_estimate"] for r in subrows]
        )
        out["empirical_variance_hf_budget_point"] = var_or_nan(
            [r["hf_budget_point_estimate"] for r in subrows]
        )
        out["empirical_variance_hf_paired_only_point"] = var_or_nan(
            [r["hf_paired_only_point_estimate"] for r in subrows]
        )

        # Variance-ratio relative efficiency for the same-budget HF-only comparison,
        # with values > 1 indicating ACV is more efficient.
        if (
            not math.isnan(out["empirical_variance_acv_point"])
            and out["empirical_variance_acv_point"] > 0
            and not math.isnan(out["empirical_variance_hf_budget_point"])
        ):
            out["relative_efficiency_hf_budget_over_acv"] = (
                out["empirical_variance_hf_budget_point"]
                / out["empirical_variance_acv_point"]
            )
        else:
            out["relative_efficiency_hf_budget_over_acv"] = float("nan")

        # Variance-ratio relative efficiency for the paired HF-only comparison,
        # with values > 1 indicating ACV is more efficient.
        if (
            not math.isnan(out["empirical_variance_acv_point"])
            and out["empirical_variance_acv_point"] > 0
            and not math.isnan(out["empirical_variance_hf_paired_only_point"])
        ):
            out["relative_efficiency_hf_paired_only_over_acv"] = (
                out["empirical_variance_hf_paired_only_point"]
                / out["empirical_variance_acv_point"]
            )
        else:
            out["relative_efficiency_hf_paired_only_over_acv"] = float("nan")

        # Average elapsed times for profiling.
        out["avg_elapsed_acv_seconds"] = mean_or_nan(
            [r["elapsed_acv_seconds"] for r in subrows]
        )
        out["avg_elapsed_hf_budget_seconds"] = mean_or_nan(
            [r["elapsed_hf_budget_seconds"] for r in subrows]
        )
        out["avg_parallel_estimated_elapsed_hf_paired_only_seconds"] = mean_or_nan(
            [r["parallel_estimated_elapsed_hf_paired_only_seconds"] for r in subrows]
        )  # average over this (n, B)'s R macro-reps
        out["avg_elapsed_total_macrorep_seconds"] = mean_or_nan(
            [r["elapsed_total_macrorep_seconds"] for r in subrows]
        )

        # Average share of the budget actually used in each macro-rep. Close to 1
        # means the estimated costs from the pilot were accurate, because (m, M)
        # and m_HF were chosen so that the pilot's per-solve costs add up to B:
        # m * c_HF + (m + M) * c_LF ≈ B for ACV, and m_HF * c_HF ≈ B for HF same-budget.
        out["avg_acv_spend_ratio"] = mean_or_nan(
            [r["acv_spend_ratio"] for r in subrows]
        )  # average over this (n, B)'s R macro-reps
        out["avg_hf_budget_spend_ratio"] = mean_or_nan(
            [r["hf_budget_spend_ratio"] for r in subrows]
        )  # average over this (n, B)'s R macro-reps

        summary_rows.append(out)

    return summary_rows


# =============================================================================
# Worker processes: setup and tasks
# =============================================================================

# Per-process state built once by _init_worker and read by every task in that process
_WORKER: Dict[str, Any] = {}


def _init_worker(setup: Dict[str, Any], quiet_logs: bool = True):
    """
    Set up one worker process: one base ensemble and a warm-up solve, and quiet
    logs in pool workers.

    Also called in the main process when --workers is 1, so serial and parallel
    runs follow exactly the same steps and give the same results.
    """
    if quiet_logs:
        # quiet per-solve INFO logs; ef.py resets the logger level each solve, so setLevel won't stick
        logging.disable(logging.INFO)

    ensemble = load_model_ensemble_for_uq(
        model_module_name=setup["model_module"],
        model_name=setup["model_name"],
        use_integer=setup["use_integer"],
        seed=setup["main_seed"],
        with_replacement=setup["with_replacement"],
        lf_model_type=setup["lf_model_type"],
    )
    _WORKER.update(
        ensemble=ensemble,
        xhat=setup["xhat"],
        solver_name=setup["solver_name"],
        solver_options=setup["solver_options"],
    )

    # warm-up solve: keeps first-call setup (imports, solver start-up) out of the recorded times
    for model in (ensemble.high_fidelity_model(), ensemble.low_fidelity_model()):
        batch = model.draw_batch_of_scenarios(n=1, replication_id=0)
        model.replication_gap(
            xhat=setup["xhat"],
            sampled_scenarios=batch,
            solver_name=setup["solver_name"],
            solver_options=setup["solver_options"],
        )


def _true_gap_task():
    """Compute the finite-population true gap; returns (results dict, seconds)."""
    return compute_true_gap_with_timer(
        model=_WORKER["ensemble"].high_fidelity_model(),
        xhat=_WORKER["xhat"],
        solver_name=_WORKER["solver_name"],
        solver_options=_WORKER["solver_options"],
        verbose=False,
    )


def _pilot_task(fidelity: str, batch, batch_size: int, delay_seconds: float):
    """Solve one pilot batch with the HF ("hf") or LF ("lf") model; returns (gap, seconds)."""
    ensemble = _WORKER["ensemble"]
    model = (
        ensemble.high_fidelity_model() if fidelity == "hf" else ensemble.low_fidelity_model()
    )
    return evaluate_pilot_batch(
        model=model,
        xhat=_WORKER["xhat"],
        batch=batch,
        batch_size=batch_size,
        solver_name=_WORKER["solver_name"],
        solver_options=_WORKER["solver_options"],
        artificial_delay_seconds=delay_seconds,
    )


def _macrorep_task(macrorep_kwargs: Dict[str, Any], pilot_dict: Dict[str, Any]):
    """
    Run one macro-replication with `run_one_macrorep`.

    The pilot arrives as plain numbers and is rebuilt here, because pilot_info
    holds PyApprox objects that can't be sent between processes.
    """
    return run_one_macrorep(
        **macrorep_kwargs,
        xhat=_WORKER["xhat"],
        pilot_info=pilot_info_from_dict(pilot_dict),
    )


def _run_tasks(executor, tasks, on_done=None):
    """
    Run each (func, args) task, in the pool or in this process when executor is
    None. Returns the results in task order, whatever order they finish in.
    """
    results = [None] * len(tasks)
    if executor is None:
        for i, (func, func_args) in enumerate(tasks):
            results[i] = func(*func_args)
            if on_done is not None:
                on_done(i + 1, len(tasks))
        return results

    futures = {executor.submit(func, *func_args): i for i, (func, func_args) in enumerate(tasks)}
    for num_done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
        results[futures[future]] = future.result()  # re-raises a worker's exception here
        if on_done is not None:
            on_done(num_done, len(tasks))
    return results


def pilot_settings(args, n: int, solver_options) -> Dict[str, Any]:
    """Everything that changes a pilot's batches or solves; a saved pilot is reused only if these match."""
    return {
        "model_module": args.model_module,
        "model_name": args.model_name,
        "use_integer": args.use_integer,
        "lf_model_type": args.lf_model_type,
        "solver_name": args.solver_name,
        "solver_options": solver_options,
        "n": int(n),
        "n_pilot": int(args.n_pilot),
        # a different pilot seed for each n, as before
        "pilot_seed": int(args.main_seed + 1000 * n),
        "hf_cost_delay_seconds": float(args.hf_cost_delay_seconds),
        "lf_cost_delay_seconds": float(args.lf_cost_delay_seconds),
    }


def true_gap_settings(args, solver_options) -> Dict[str, Any]:
    """Everything the true gap depends on besides xhat (the HF model and the solver)."""
    return {
        "model_module": args.model_module,
        "model_name": args.model_name,
        "use_integer": args.use_integer,
        "solver_name": args.solver_name,
        "solver_options": solver_options,
    }


# =============================================================================
# Main workflow
# =============================================================================


def main():
    """
    Run the budgeted UQ sweep: true gap and pilots first, then every
    (n, budget, macro-rep), then the CSVs, debug JSON and post-hoc pilot check.
    """
    args = parse_args()
    total_start = time.time()  # reset timer at start of run

    # Parsing CLI settings
    solver_options = parse_solver_options(args.solver_options)
    candidate_with_replacement = interpret_candidate_sampling_flags(args)
    mrp_with_replacement = interpret_mrp_sampling_flags(args)
    reuse_pilot = interpret_pilot_reuse_flags(args)

    # Grid of parameter values to sweep over
    n_values = parse_int_list(args.n_values)
    budget_values = parse_float_list(args.budget_values)

    # Basic validation
    if args.macro_replications < 1:
        raise ValueError("--macro-replications must be >= 1.")
    if args.macro_rep_start < 0:
        raise ValueError("--macro-rep-start must be >= 0.")
    if args.macro_rep_start + args.macro_replications > MAX_MACRO_REP_END:
        raise ValueError(
            f"--macro-rep-start + --macro-replications must be <= {MAX_MACRO_REP_END}, "
            "because build_macro_seed gives repeated seeds from macro-rep id 1000 on."
        )
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    if not reuse_pilot and args.workers > 1:
        raise ValueError("--redo-pilot-per-macrorep runs serially; use --workers 1.")
    if args.n_pilot < 1:
        raise ValueError("--n-pilot must be >= 1.")
    if len(n_values) == 0:
        raise ValueError("--n-values must contain at least one integer.")
    if len(budget_values) == 0:
        raise ValueError("--budget-values must contain at least one float.")

    macro_rep_ids = range(args.macro_rep_start, args.macro_rep_start + args.macro_replications)

    # Create one timestamped output directory so all CSVs, debug files,
    # and any later plots from this run stay grouped together.
    run_dir = make_run_directory(
        model_module_name=args.model_module,
        model_name=args.model_name,
        lf_model_type=args.lf_model_type,
        candidate_seed=args.candidate_seed,
        mrp_seed=args.main_seed,
        candidate_scen_count=args.candidate_scen_count,
        acv_mrp_flag=True,
        # a later chunk shows its id range, so its folder isn't mistaken for the first run
        m_values=(
            [args.macro_replications]
            if args.macro_rep_start == 0
            else [args.macro_rep_start, args.macro_rep_start + args.macro_replications]
        ),
        n_values=n_values,
        M_values=None,
        base_dir="budgeted_uq_outputs",
    )

    output_summary_csv = str(place_output_in_run_dir(run_dir, args.output_summary_csv))
    output_macro_csv = str(place_output_in_run_dir(run_dir, args.output_macro_csv))
    debug_json_file = str(place_output_in_run_dir(run_dir, args.debug_json_file))
    posthoc_csv = str(run_dir / "posthoc_pilot_check.csv")

    # saved pilots and true gap live here; another run can point --pilot-dir at this folder
    pilot_dir = Path(args.pilot_dir) if args.pilot_dir else run_dir

    log(f"Created run directory: {run_dir}", t0=total_start, verbose=args.verbose)

    # -------------------------------------------------------------------------
    # Build/load candidate xhat once
    # -------------------------------------------------------------------------

    # Keep one fixed candidate solution across the whole sweep
    xhat, candidate_obj, xhat_path, candidate_elapsed = load_or_generate_candidate_xhat(
        args=args,
        candidate_with_replacement=candidate_with_replacement,
        run_dir=run_dir,
        verbose=args.verbose,
        t0=total_start,
    )
    # plain floats, so xhat can be written to JSON and compared with check_same_xhat
    xhat_values = {str(k): float(v) for k, v in xhat.items()}

    # -------------------------------------------------------------------------
    # Load ensemble once to validate the module interface
    # -------------------------------------------------------------------------
    log("Loading base multifidelity ensemble ...", t0=total_start, verbose=args.verbose)
    base_ensemble = load_model_ensemble_for_uq(
        model_module_name=args.model_module,
        model_name=args.model_name,
        use_integer=args.use_integer,
        seed=args.main_seed,
        with_replacement=mrp_with_replacement,
        lf_model_type=args.lf_model_type,
    )
    hf_model = base_ensemble.high_fidelity_model()
    full_scenarios = hf_model.scenario_population().scenarios()
    hf_model.scenario_population().validate(full_scenarios)

    machine = machine_info()

    # -------------------------------------------------------------------------
    # Workers: a pool of --workers processes, or this process when --workers is 1
    # -------------------------------------------------------------------------
    worker_setup = {
        "model_module": args.model_module,
        "model_name": args.model_name,
        "use_integer": args.use_integer,
        "lf_model_type": args.lf_model_type,
        "with_replacement": mrp_with_replacement,
        "main_seed": args.main_seed,
        "xhat": xhat,
        "solver_name": args.solver_name,
        "solver_options": solver_options,
    }
    if args.workers > 1:
        executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker, initargs=(worker_setup, True)
        )
    else:
        executor = None
        # serial runs keep the full per-solve logs, as before
        _init_worker(worker_setup, quiet_logs=False)

    try:
        # ---------------------------------------------------------------------
        # True gap and pilots: load saved ones, compute the rest as one set of tasks
        # ---------------------------------------------------------------------
        setup_tasks, setup_keys = [], []

        true_gap_results = None
        true_gap_elapsed = 0.0
        true_gap_path = pilot_dir / "true_gap.json"
        if args.compute_true_gap:
            if true_gap_path.exists():
                true_gap_record = load_json_record(
                    true_gap_path, true_gap_settings(args, solver_options), xhat
                )
                true_gap_results = true_gap_record["true_gap_results"]
                log(f"Loaded true gap from {true_gap_path}", t0=total_start, verbose=args.verbose)
            else:
                # submitted first: the longest single task, so it should start first
                setup_tasks.append((_true_gap_task, ()))
                setup_keys.append(("true_gap",))

        pilot_records: Dict[int, Dict[str, Any]] = {}
        pilots_to_compute = []
        if reuse_pilot:
            for n in n_values:
                pilot_path = pilot_dir / f"pilot_n{n}.json"
                settings = pilot_settings(args, n, solver_options)
                if pilot_path.exists():
                    pilot_records[n] = load_json_record(pilot_path, settings, xhat)
                    log(f"Loaded pilot for n={n} from {pilot_path}", t0=total_start, verbose=args.verbose)
                    continue

                pilots_to_compute.append(n)
                batches = draw_pilot_batches(
                    ensemble=base_ensemble,
                    batch_size=n,
                    seed=settings["pilot_seed"],
                    n_pilot=args.n_pilot,
                )
                # one task per (n, fidelity, batch j); HF and LF solve the same N_pilot batches
                for fidelity, delay in (
                    ("hf", args.hf_cost_delay_seconds),
                    ("lf", args.lf_cost_delay_seconds),
                ):
                    for j in range(args.n_pilot):
                        setup_tasks.append((_pilot_task, (fidelity, batches[:, j], n, delay)))
                        setup_keys.append(("pilot", n, fidelity, j))

        if setup_tasks:
            log(
                f"Running {len(setup_tasks)} true-gap/pilot tasks on {args.workers} worker(s) ...",
                t0=total_start,
                verbose=args.verbose,
            )
        setup_start = time.time()
        setup_results = dict(zip(setup_keys, _run_tasks(executor, setup_tasks)))
        setup_wall_seconds = time.time() - setup_start

        if ("true_gap",) in setup_results:
            true_gap_results, true_gap_elapsed = setup_results[("true_gap",)]
            save_json_record(
                true_gap_path,
                {
                    "settings": true_gap_settings(args, solver_options),
                    "xhat_file": str(xhat_path),
                    "xhat": xhat_values,
                    "true_gap_results": true_gap_results,
                    "elapsed_seconds": true_gap_elapsed,
                    **machine,
                },
            )
        true_gap_value = (
            true_gap_results["true_gap"] if true_gap_results is not None else float("nan")
        )
        if true_gap_results is not None:
            log(f"True gap = {true_gap_value}", t0=total_start, verbose=args.verbose)

        for n in pilots_to_compute:
            hf_results = [setup_results[("pilot", n, "hf", j)] for j in range(args.n_pilot)]
            lf_results = [setup_results[("pilot", n, "lf", j)] for j in range(args.n_pilot)]
            settings = pilot_settings(args, n, solver_options)
            pilot_records[n] = build_pilot_record(
                settings=settings,
                hf_gap=[gap for gap, _ in hf_results],
                lf_gap=[gap for gap, _ in lf_results],
                hf_seconds=[seconds for _, seconds in hf_results],
                lf_seconds=[seconds for _, seconds in lf_results],
                seed=settings["pilot_seed"],
                workers=args.workers,
                xhat_file=str(xhat_path),
                xhat=xhat_values,
                **machine,
            )
            save_json_record(pilot_dir / f"pilot_n{n}.json", pilot_records[n])

        for n in pilot_records:
            log(
                (
                    f"Pilot for n={n}: HF cost={pilot_records[n]['hf_cost']:.4f}s, "
                    f"LF cost={pilot_records[n]['lf_cost']:.4f}s, rho={pilot_records[n]['rho_hat']:.4f}"
                ),
                t0=total_start,
                verbose=args.verbose,
            )

        # Keep a structured debug object so expensive runs can be audited later
        # without re-running the experiment.
        debug_obj: Dict[str, Any] = {
            "run_dir": str(run_dir),
            "xhat_file": str(xhat_path),
            "xhat": xhat_values,
            "candidate_obj": safe_float(candidate_obj),
            "candidate_elapsed_seconds": safe_float(candidate_elapsed),
            "true_gap_elapsed_seconds": safe_float(true_gap_elapsed),
            "pilot_and_true_gap_wall_seconds": float(setup_wall_seconds),
            **machine,
            "settings": {
                "model_module": args.model_module,
                "model_name": args.model_name,
                "lf_model_type": args.lf_model_type,
                "solver_name": args.solver_name,
                "solver_options": solver_options,
                "alpha": args.alpha,
                "main_seed": args.main_seed,
                "candidate_seed": args.candidate_seed,
                "n_values": n_values,
                "budget_values": budget_values,
                "macro_replications": args.macro_replications,
                "macro_rep_start": args.macro_rep_start,
                "workers": args.workers,
                "n_pilot": args.n_pilot,
                "pilot_dir": str(pilot_dir.resolve()),
                "mrp_with_replacement": mrp_with_replacement,
                "count_pilot_cost_against_budget": args.count_pilot_cost_against_budget,
                "reuse_pilot_across_macroreps": reuse_pilot,
            },
            "pilot_by_n": {
                str(n): {
                    "estimated_hf_cost": record["hf_cost"],
                    "estimated_lf_cost": record["lf_cost"],
                    "pilot_rho_hat": record["rho_hat"],
                    "pilot_rho_ci95": record["rho_ci95"],
                    "pilot_file": str(pilot_dir / f"pilot_n{n}.json"),
                }
                for n, record in pilot_records.items()
            },
        }

        # ---------------------------------------------------------------------
        # Macro-replications
        # ---------------------------------------------------------------------
        if reuse_pilot:
            # workers don't print per-macro-rep progress; 96 interleaved streams would be unreadable
            task_args = (
                args if executor is None else argparse.Namespace(**{**vars(args), "verbose": False})
            )
            specs = [
                (n, budget_idx, budget, macro_rep)
                for n in n_values
                for budget_idx, budget in enumerate(budget_values)
                for macro_rep in macro_rep_ids
            ]
            if executor is not None:
                # largest budgets first, so the pool doesn't finish waiting on one long task
                specs.sort(key=lambda spec: -spec[2])

            macro_tasks = [
                (
                    _macrorep_task,
                    (
                        {
                            "args": task_args,
                            "model_module_name": args.model_module,
                            "model_name": args.model_name,
                            "lf_model_type": args.lf_model_type,
                            "n": n,
                            "budget": budget,
                            "budget_idx": budget_idx,
                            "macro_rep": macro_rep,
                            "alpha": args.alpha,
                            "main_with_replacement": mrp_with_replacement,
                            "count_pilot_cost_against_budget": args.count_pilot_cost_against_budget,
                            "true_gap": true_gap_value,
                            "t0": total_start,
                        },
                        pilot_records[n],  # plain numbers; the worker rebuilds pilot_info from them
                    ),
                )
                for n, budget_idx, budget, macro_rep in specs
            ]

            def report_progress(num_done, num_total):
                log(
                    f"Finished {num_done}/{num_total} macro-replications",
                    t0=total_start,
                    verbose=args.verbose,
                )

            macro_rows = _run_tasks(executor, macro_tasks, on_done=report_progress)
        else:
            # Fresh pilot per macro-rep (serial only): the original workflow,
            # kept for end-to-end checks of the full pilot + allocation path.
            macro_rows = []
            for n in n_values:
                for budget_idx, budget in enumerate(budget_values):
                    for macro_rep in macro_rep_ids:
                        macro_seed = build_macro_seed(args.main_seed, n, budget_idx, macro_rep)
                        ensemble_for_pilot = load_model_ensemble_for_uq(
                            model_module_name=args.model_module,
                            model_name=args.model_name,
                            use_integer=args.use_integer,
                            seed=macro_seed,
                            with_replacement=mrp_with_replacement,
                            lf_model_type=args.lf_model_type,
                        )
                        this_pilot_info = run_pyapprox_pilot(
                            ensemble=ensemble_for_pilot,
                            xhat=xhat,
                            batch_size=n,
                            solver_name=args.solver_name,
                            solver_options=solver_options,
                            seed=macro_seed,
                            n_pilot=args.n_pilot,
                            hf_cost_delay_seconds=args.hf_cost_delay_seconds,
                            lf_cost_delay_seconds=args.lf_cost_delay_seconds,
                            verbose=args.verbose,
                            t0=total_start,
                        )
                        macro_rows.append(
                            run_one_macrorep(
                                args=args,
                                model_module_name=args.model_module,
                                model_name=args.model_name,
                                lf_model_type=args.lf_model_type,
                                xhat=xhat,
                                n=n,
                                budget=budget,
                                budget_idx=budget_idx,
                                macro_rep=macro_rep,
                                alpha=args.alpha,
                                main_with_replacement=mrp_with_replacement,
                                pilot_info=this_pilot_info,
                                count_pilot_cost_against_budget=args.count_pilot_cost_against_budget,
                                true_gap=true_gap_value,
                                t0=total_start,
                            )
                        )
    finally:
        if executor is not None:
            # after a failed task, drop the queued ones instead of running them all first
            executor.shutdown(cancel_futures=True)

    # same row order whatever order the tasks finished in
    macro_rows.sort(key=lambda r: (r["n"], r["budget_index"], r["macro_replication"]))

    # -------------------------------------------------------------------------
    # Write outputs
    # -------------------------------------------------------------------------

    # Keep only feasible rows when building summaries, since infeasible rows do
    # not correspond to valid estimator runs under the requested budget.
    feasible_macro_rows = [r for r in macro_rows if r.get("allocation_feasible", False)]
    if len(feasible_macro_rows) == 0:
        raise RuntimeError(
            "No feasible experiment rows were produced. "
            "Try larger budgets or smaller n / pilot size."
        )

    # Aggregate the raw macro-rep rows into summary metrics
    summary_rows = summarize_macrorep_rows(feasible_macro_rows)

    write_csv(feasible_macro_rows, output_macro_csv)
    write_csv(summary_rows, output_summary_csv)

    log(
        f"Wrote macro-replication CSV: {output_macro_csv}",
        t0=total_start,
        verbose=args.verbose,
    )
    log(
        f"Wrote summary CSV: {output_summary_csv}", t0=total_start, verbose=args.verbose
    )

    # the check compares one shared pilot with the pooled main run, so it needs a shared pilot
    if reuse_pilot:
        write_csv(posthoc_pilot_check(feasible_macro_rows), posthoc_csv)
        log(f"Wrote post-hoc pilot check CSV: {posthoc_csv}", t0=total_start, verbose=args.verbose)

    if args.save_debug_json:
        debug_obj["true_gap_results"] = true_gap_results
        debug_obj["num_macro_rows_total"] = len(macro_rows)
        debug_obj["num_macro_rows_feasible"] = len(feasible_macro_rows)
        debug_obj["elapsed_total_seconds"] = float(elapsed_seconds(total_start))
        write_debug_json(debug_obj, debug_json_file)
        log(
            f"Wrote debug JSON: {debug_json_file}", t0=total_start, verbose=args.verbose
        )

    log("Budgeted UQ experiments complete.", t0=total_start, verbose=True)


if __name__ == "__main__":
    main()
