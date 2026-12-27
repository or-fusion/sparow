"""
Helpers for spreading a UQ experiment over worker processes.

_init_worker sets up each worker once (model ensemble, xhat and solver), and _run_tasks
then sends it tasks: the true gap, one pilot batch, or one macro-replication. Without a
pool, the same tasks run one by one in the main process and give the same results.
"""

from __future__ import annotations

import concurrent.futures
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

from sparow.conf_intervals.experiment_helpers import (
    compute_true_gap_with_timer,
    load_model_ensemble_for_uq,
)
from sparow.conf_intervals.macrorep_helpers import run_one_macrorep
from sparow.conf_intervals.pyapprox_helpers import evaluate_pilot_batch, pilot_info_from_dict

# if nothing finishes for this long, print a status line so a slow run doesn't look stuck
STATUS_SECONDS = 300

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

    A failure (e.g. a solve that doesn't converge) is returned as a short "failed" row.
    """
    try:
        return run_one_macrorep(
            **macrorep_kwargs,
            xhat=_WORKER["xhat"],
            pilot_info=pilot_info_from_dict(pilot_dict),
        )
    except Exception as exc:
        # returned, not raised: raising would stop all the other macro-reps too
        return {
            "failed": True,
            # which macro-rep this was, so failures can be counted per (n, budget)
            "n": macrorep_kwargs["n"],
            "budget": float(macrorep_kwargs["budget"]),
            "budget_index": macrorep_kwargs["budget_idx"],
            "macro_replication": macrorep_kwargs["macro_rep"],
            # saved as text, because some solver errors can't be sent between processes
            "error": f"{type(exc).__name__}: {exc}",
        }


def _run_tasks(
    executor: Optional[concurrent.futures.Executor], # the worker pool, or None to run in this process
    tasks: List[Tuple[Callable, Tuple]], # list of (function, its arguments) pairs
    on_done: Optional[Callable[[int, int, Any], None]] = None,
    on_wait: Optional[Callable[[int, int], None]] = None,
):
    """
    Run each (func, args) task, in the pool or in this process when executor is
    None. Returns the results in task order, whatever order they finish in.

    Calls on_done(num_done, num_total, result) after each task and, in a pool,
    on_wait(num_done, num_total) whenever STATUS_SECONDS pass with none finishing.
    """
    results = [None] * len(tasks)
    if executor is None:
        for i, (func, func_args) in enumerate(tasks):
            results[i] = func(*func_args)
            # hand over each result now, so it can be saved before the next task starts
            if on_done is not None:
                on_done(i + 1, len(tasks), results[i])
        return results

    # remember each task's position, because tasks finish in any order
    futures = {executor.submit(func, *func_args): i for i, (func, func_args) in enumerate(tasks)}
    pending, num_done = set(futures), 0
    while pending:
        # stop waiting after STATUS_SECONDS, so there is a chance to print a status line
        finished, pending = concurrent.futures.wait(
            pending, timeout=STATUS_SECONDS, return_when=concurrent.futures.FIRST_COMPLETED
        )
        # nothing finished in that time: show that the run is still going
        if not finished and on_wait is not None:
            on_wait(num_done, len(tasks))
        # a loop, because several tasks can finish at once
        for future in finished:
            result = future.result()  # re-raises a worker's exception here
            results[futures[future]] = result
            num_done += 1
            # hand over each result now, so it can be saved while other tasks still run
            if on_done is not None:
                on_done(num_done, len(tasks), result)
    return results
