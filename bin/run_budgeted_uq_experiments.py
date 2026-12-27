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

Results from each macro-replication are written to file as they are completed. A
macro-replication that fails doesn't stop the run: its reason is printed and stored in
the debug JSON, and the summary CSV counts it in R_failed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import time
from pathlib import Path
from typing import Any, Dict

from sparow.conf_intervals.experiment_helpers import (
    parse_int_list,
    parse_float_list,
    safe_float,
    make_run_directory,
    place_output_in_run_dir,
    write_csv,
    write_debug_json,
    log,
    parse_solver_options,
    load_or_generate_candidate_xhat,
    load_model_ensemble_for_uq,
    elapsed_seconds,
)
from sparow.conf_intervals.macrorep_helpers import (
    MAX_MACRO_REP_END,
    build_macro_seed,
    run_one_macrorep,
    save_macro_row,
    summarize_macrorep_rows,
)
from sparow.conf_intervals.parallelization_helpers import (
    _init_worker,
    _macrorep_task,
    _pilot_task,
    _run_tasks,
    _true_gap_task,
)
from sparow.conf_intervals.pyapprox_helpers import (
    run_pyapprox_pilot,
    draw_pilot_batches,
    build_pilot_record,
    machine_info,
    save_json_record,
    load_json_record,
    posthoc_pilot_check,
)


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

        def report_setup_progress(num_done, num_total, result=None):
            # there can be hundreds of short tasks, so print about 10 lines in total, not one each;
            # result is None when nothing has finished for a while: always print that
            if result is None or num_done == num_total or num_done % max(1, num_total // 10) == 0:
                log(
                    f"{num_done}/{num_total} true-gap/pilot tasks finished",
                    t0=total_start,
                    verbose=args.verbose,
                )

        setup_start = time.time()
        # a failure here stops the run, because every macro-rep needs the pilot and true gap
        setup_values = _run_tasks(
            executor, setup_tasks, on_done=report_setup_progress, on_wait=report_setup_progress
        )
        setup_results = dict(zip(setup_keys, setup_values))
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

            num_saved = num_failed = 0

            # called each time a macro-rep finishes
            def save_and_report(num_done, num_total, row):
                nonlocal num_saved, num_failed
                # names the macro-rep, so a log line can be matched to its CSV row
                which = f"n={row['n']}, budget={row['budget']:g}, id={row['macro_replication']}"
                if row.get("failed", False):
                    num_failed += 1
                    # printed even without --verbose, so a failure can't be missed
                    log(f"FAILED macro-rep ({which}): {row['error']}", t0=total_start)
                # skipped macro-reps (budget too small) have no results to save
                elif row["allocation_feasible"]:
                    # save now, not at the end, so a stopped job keeps this result
                    save_macro_row(row, output_macro_csv, first=num_saved == 0)
                    num_saved += 1
                log(
                    f"{num_done}/{num_total} macro-reps finished, {num_failed} failed (latest: {which})",
                    t0=total_start,
                    verbose=args.verbose,
                )

            # called when nothing has finished for a while, so the log doesn't go quiet
            def report_still_running(num_done, num_total):
                log(
                    f"still running: {num_done}/{num_total} macro-reps finished, {num_failed} failed",
                    t0=total_start,
                    verbose=args.verbose,
                )

            # printed first, so you know where to find results during the run
            log(
                f"Running {len(macro_tasks)} macro-reps on {args.workers} worker(s); "
                f"results are added to {output_macro_csv}",
                t0=total_start,
                verbose=args.verbose,
            )
            macro_rows = _run_tasks(
                executor, macro_tasks, on_done=save_and_report, on_wait=report_still_running
            )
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
    # counted apart from skipped ones: a failure needs looking into, a too-small budget doesn't
    failed_rows = [r for r in macro_rows if r.get("failed", False)]
    num_skipped = len(macro_rows) - len(feasible_macro_rows) - len(failed_rows)
    # always printed, so every macro-rep is accounted for
    log(
        f"Macro-reps: {len(feasible_macro_rows)} completed, {len(failed_rows)} failed, "
        f"{num_skipped} skipped (budget too small)",
        t0=total_start,
    )
    if len(feasible_macro_rows) == 0:
        raise RuntimeError(
            "No feasible experiment rows were produced. "
            "Try larger budgets or smaller n / pilot size, or see the FAILED lines above."
        )

    # Aggregate the raw macro-rep rows into summary metrics
    summary_rows = summarize_macrorep_rows(feasible_macro_rows, failed_rows)

    # rows were saved in the order they finished, so rewrite the file in sorted order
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
        # which ones failed and why, to look into later; merge_budgeted_runs.py also needs this list
        debug_obj["failed_macro_reps"] = failed_rows
        debug_obj["elapsed_total_seconds"] = float(elapsed_seconds(total_start))
        write_debug_json(debug_obj, debug_json_file)
        log(
            f"Wrote debug JSON: {debug_json_file}", t0=total_start, verbose=args.verbose
        )

    log("Budgeted UQ experiments complete.", t0=total_start, verbose=True)


if __name__ == "__main__":
    main()
