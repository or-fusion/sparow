"""
Helpers for one macro-replication of a budgeted UQ experiment.

One macro-replication runs ACV-MRP and the HF-only baselines once, for one (n, budget)
pair. These functions run it, save its row to CSV, and summarize the rows of many
macro-replications (coverage, average upper bounds, variances, ...).
"""

from __future__ import annotations

import csv
import math
import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

from sparow.conf_intervals.experiment_helpers import (
    safe_float,
    mean_or_nan,
    var_or_nan,
    log,
    parse_solver_options,
    load_model_ensemble_for_uq,
    run_standard_mrp,
    run_acvmrp,
)
from sparow.conf_intervals.pyapprox_helpers import (
    allocate_pyapprox_budget,
    hf_replications_for_same_budget,
)
from sparow.conf_intervals.standard_mrp import mrp_stats_from_values

# build_macro_seed's 1000 * budget_idx term collides with macro-rep ids from 1000 on,
# so --macro-rep-start + --macro-replications must stay at or below this
MAX_MACRO_REP_END = 999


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


def save_macro_row(row: Dict[str, Any], path: str, first: bool):
    """
    Add one completed macro-replication to the macro CSV; the first one starts the file.

    Called only in the main process, because workers writing at the same time could mix up lines.
    """
    # first row starts a new file; later rows are added to the end, keeping earlier ones
    with open(path, "w" if first else "a", newline="") as f:
        # same format as write_csv, so a partial file can be read like a finished one
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        # column names are needed only once, at the top
        if first:
            writer.writeheader()
        writer.writerow(row)
        # put the row on disk now, so it isn't lost if the job is killed
        f.flush()
        os.fsync(f.fileno())


def summarize_macrorep_rows(
    rows: List[Dict[str, Any]], failed_rows: Optional[List[Dict[str, Any]]] = None
) -> List[Dict[str, Any]]:
    """
    Aggregate per-macro-replication rows into summary rows.

    All metrics use the R completed macro-replications. R_failed counts the ones in
    `failed_rows`, because leaving out failures can bias the results (e.g. coverage).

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
            # shown next to R, so it's clear how many macro-reps the metrics leave out
            "R_failed": sum((r["n"], r["budget"]) == (n, budget) for r in failed_rows or []),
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
