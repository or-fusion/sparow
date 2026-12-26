"""
Helpers for PyApprox integration with SPAROW confidence-interval code.
These functions enable numerical experiments and parameter sweeps
that consider computational budget.
"""

import json
import numpy as np
import math
import platform
import time
from collections import defaultdict
from pathlib import Path

from scipy.stats import norm

import or_topas
with or_topas.util.try_import() as pyapprox_available:
    from pyapprox.util.backends.numpy import NumpyBkd
    from pyapprox.statest.statistics import MultiOutputMean
    from pyapprox.statest.mc_estimator import MCEstimator
    from pyapprox.statest import MFMCEstimator
    from pyapprox.statest.acv import default_allocator_factory
    from pyapprox.statest.acv.base import FittedACVEstimator
    from pyapprox.statest.allocation import MCAllocator
    from pyapprox.optimization.minimize.scipy.slsqp import ScipySLSQPOptimizer

from sparow.conf_intervals.pyapprox_interface import (
    PyApproxModelWrapper,
    convert_pyapprox_allocation_to_acvmrp_params,
    build_pyapprox_mf_problem_from_ensemble,
)
from sparow.conf_intervals.scenario_sampler import ScenarioBatchPrior

from sparow.conf_intervals.experiment_helpers import log

# =============================================================================
# PyApprox pilot / allocation helpers
# =============================================================================


def run_pyapprox_pilot(
    *,
    ensemble,
    xhat,
    batch_size: int,
    solver_name: str,
    solver_options,
    seed: int,
    n_pilot: int,
    hf_cost_delay_seconds: float,
    lf_cost_delay_seconds: float,
    verbose: bool,
    t0: float,
):
    """
    Run one PyApprox pilot study for a fixed batch size n.

    The pilot study serves two purposes:
      1. estimate replication-level evaluation costs (wall-clock time) for each model,
      2. estimate correlation between the models' gap estimators

    In this workflow, one PyApprox sample corresponds to one full scenario batch
    (i.e. - one replication in the MRP / ACV-MRP sense).

    For each sampled batch (i.e. - each PyApprox sample), the high-fidelity
    and low-fidelity models return one scalar replication-level optimality-gap estimate.

    Parameters
    ----------
    ensemble :
        Model ensemble satisfying the SPAROW multifidelity interface.
        Model at index 0 is HF model and model at index 1 is LF model.
    xhat : dict
        Fixed first-stage candidate solution.
    batch_size : int
        Number of iid sampled scenarios in each replication batch.
    solver_name : str
        Solver passed through to the wrapped SPAROW model evaluations.
    solver_options : dict or None
        Optional solver settings.
    seed : int
        Random seed used by the PyApprox prior when drawing pilot batches.
    n_pilot : int
        Number of pilot replications used for cost and covariance estimation.
    hf_cost_delay_seconds : float
        Optional artificial wall-clock delay added to each HF replication
        evaluation. Useful for controlled cost-ratio experiments.
    lf_cost_delay_seconds : float
        Optional artificial wall-clock delay added to each LF replication
        evaluation. Useful for controlled cost-ratio experiments.
    verbose : bool
        If True, print progress information.
    t0 : float
        Start time of the overall experiment, used only for elapsed-time logging.

    Returns
    -------
    dict
        Dictionary containing:
          - `problem` : PyApprox multifidelity problem object,
          - `bkd` : PyApprox backend,
          - `models` : PyApprox-wrapped models,
          - `variable` : PyApprox prior over full scenario batches,
          - `costs` : backend array of estimated model costs,
          - `costs_np` : NumPy array version of the estimated model costs,
          - `stat` : PyApprox statistic object with pilot quantities attached,
          - `cov_pilot` : backend pilot covariance matrix,
          - `cov_np` : NumPy version of the pilot covariance matrix,
          - `rho_hat_pilot` : pilot estimate of HF/LF correlation,
          - `pilot_elapsed_seconds` : elapsed wall-clock time for the pilot study.

    Notes
    -----
    The returned `stat` object already has the pilot covariance quantities set,
    so it can be used directly in later calls to PyApprox allocation routines.
    """
    log(
        f"Building PyApprox multifidelity problem for n={batch_size} ...",
        t0=t0,
        verbose=verbose,
    )
    pilot_start = time.time()

    # Build the PyApprox representation of the multifidelity problem.
    # One PyApprox input sample = one full replication batch of scenarios.
    problem, bkd = build_pyapprox_mf_problem_from_ensemble(
        ensemble=ensemble,
        xhat=xhat,
        batch_size=batch_size,
        solver_name=solver_name,
        solver_options=solver_options,
        seed=seed,
        hf_cost_delay_seconds=hf_cost_delay_seconds,
        lf_cost_delay_seconds=lf_cost_delay_seconds,
    )

    models = problem.models()
    variable = problem.prior()
    costs = problem.costs()

    # These costs are the inputs to PyApprox's sample allocation step.
    costs_np = bkd.to_numpy(costs)

    # Draw n_pilot independent scenario batches from the prior.
    # Each column of samples_pilot corresponds to one replication batch.
    # Each batch is one replication in the MRP / ACV-MRP sense.
    # Pilot covariance estimation uses shared pilot samples across all models.
    samples_pilot = variable.rvs(n_pilot)
    vals_pilot = [m(samples_pilot) for m in models]

    # MultiOutputMean is the statistic object representing "estimate the mean"
    # of the replication-level outputs. PyApprox uses the pilot covariance of
    # these outputs to construct sample-allocation rules.
    stat = MultiOutputMean(models[0].nqoi(), bkd)
    (cov_pilot,) = stat.compute_pilot_quantities(vals_pilot)
    stat.set_pilot_quantities(cov_pilot)

    # In the 2-model setting, this is the empirical analogue of \rho_{fg}.
    cov_np = bkd.to_numpy(cov_pilot)
    rho_hat_pilot = (
        cov_np[0, 1] / np.sqrt(cov_np[0, 0] * cov_np[1, 1])
        if cov_np.shape[0] >= 2 and cov_np[0, 0] > 0 and cov_np[1, 1] > 0
        else float("nan")
    )

    pilot_elapsed = time.time() - pilot_start
    log(
        (
            f"Finished pilot for n={batch_size} in {pilot_elapsed:.2f}s. "
            f"Estimated HF cost={costs_np[0]:.6f}, LF cost={costs_np[1]:.6f}, "
            f"Pilot estimated correlation rho={rho_hat_pilot:.4f}"
        ),
        t0=t0,
        verbose=verbose,
    )

    return {
        "problem": problem,
        "bkd": bkd,
        "models": models,
        "variable": variable,
        "costs": costs,
        "costs_np": costs_np,
        "stat": stat,
        "cov_pilot": cov_pilot,
        "cov_np": cov_np,
        "rho_hat_pilot": float(rho_hat_pilot),
        "pilot_elapsed_seconds": float(pilot_elapsed),
    }


def allocate_pyapprox_budget(
    *,
    pilot_info,
    total_budget: float,
    n_pilot: int,
    count_pilot_cost_against_budget: bool,
):
    """
    Allocate a given total wall-clock budget using PyApprox.

    This helper takes the output of a pilot study and determines how many
    HF and LF replication-level evaluations should be used in the main
    estimator to minimize variance under a fixed computational budget.

    If the pilot cost is counted against the budget, the allocator sees only the
    remaining budget after subtracting the pilot phase. Otherwise the pilot is
    treated as an external setup cost and the full budget is available for the
    main estimator.

    Parameters
    ----------
    pilot_info : dict
        Output of `run_pyapprox_pilot(...)`. Must contain the
        estimated model costs and covariance information needed by PyApprox.
    total_budget : float
        Total available wall-clock budget for the experiment.
    n_pilot : int
        Number of pilot replications previously used. Used only to compute the total
        pilot cost, if we want the pilot cost to be charged against the reported budget.
    count_pilot_cost_against_budget : bool
        If True, subtract the estimated pilot-study cost from `total_budget`
        before allocating the remaining budget.

    Returns
    -------
    dict
        Dictionary containing:
          - `allocation_feasible` : whether positive budget remained after pilot,
          - `pilot_cost` : estimated total pilot-study wall-clock cost,
          - `remaining_budget` : budget passed to the allocation routine,
          - `pyapprox_hf_total` : total HF evaluations recommended by PyApprox,
          - `pyapprox_lf_total` : total LF evaluations recommended by PyApprox,
          - `m_paired` : paired replication count for ACV-MRP,
          - `M_additional_lf` : additional LF-only replication count for ACV-MRP,
          - `predicted_pyapprox_std` : predicted standard deviation of the multifidelity estimator,
          - `predicted_pyapprox_var` : predicted variance of the multifidelity estimator.

    Notes
    -----
    If the remaining budget is nonpositive after optionally subtracting pilot
    cost, return an infeasible allocation with zero sample counts.
    """
    bkd = pilot_info["bkd"]
    costs_np = pilot_info["costs_np"]
    stat = pilot_info["stat"]
    costs = pilot_info["costs"]

    # The pilot study evaluates every model n_pilot times, so its total cost is
    # the sum of per-model costs multiplied by the number of pilot replications.
    estimated_pilot_cost = float(np.sum(costs_np) * n_pilot)

    # Either charge the pilot cost against the total
    # budget or treat it as external setup cost.
    remaining_budget = (
        total_budget - estimated_pilot_cost
        if count_pilot_cost_against_budget
        else total_budget
    )

    if remaining_budget <= 0:
        return {
            "allocation_feasible": False,
            "estimated_pilot_cost": estimated_pilot_cost,
            "remaining_budget": remaining_budget,
            "pyapprox_hf_total": 0,
            "pyapprox_lf_total": 0,
            "m_paired": 0,
            "M_additional_lf": 0,
            "predicted_pyapprox_std": float("nan"),
            "predicted_pyapprox_var": float("nan"),
        }

    # Build the PyApprox multifidelity estimator using the pilot
    # covariance quantities and estimated model costs.
    est = MFMCEstimator(stat, costs)

    # For internal ACV allocation optimization problem.
    optimizer = ScipySLSQPOptimizer(maxiter=200)
    allocator_factory = lambda est: default_allocator_factory(est, optimizer=optimizer)
    allocator = allocator_factory(est)

    # Ask PyApprox to allocate the remaining budget across the HF and LF
    # replication-level model evaluations.
    result = allocator.allocate(remaining_budget)
    fitted = FittedACVEstimator(est, result)

    # Convert the recommended total sample counts per model into a flat integer
    # NumPy array. In the 2-model setting:
    #   nsamples[0] = total HF evaluations,
    #   nsamples[1] = total LF evaluations.
    nsamples = np.asarray(fitted.nsamples_per_model()).astype(int).flatten()
    pyapprox_hf_total = int(nsamples[0])
    pyapprox_lf_total = int(nsamples[1])

    # For ACVMRP:
    #   m = number of paired replications, run for both HF and LF,
    #   M = additional LF model replications.
    m, M = convert_pyapprox_allocation_to_acvmrp_params(nsamples)

    pred_var = float(fitted.covariance()[0, 0])
    pred_std = math.sqrt(pred_var) if pred_var >= 0 else float("nan")

    return {
        "allocation_feasible": True,
        "estimated_pilot_cost": float(estimated_pilot_cost),
        "remaining_budget": float(remaining_budget),
        "pyapprox_hf_total": pyapprox_hf_total,
        "pyapprox_lf_total": pyapprox_lf_total,
        "m_paired": int(m),
        "M_additional_lf": int(M),
        "predicted_pyapprox_std": float(pred_std),
        "predicted_pyapprox_var": float(pred_var),
    }


def hf_replications_for_same_budget(
    *,
    pilot_info,
    total_budget: float,
    n_pilot: int,
    count_pilot_cost_against_budget: bool,
    verbose: bool = False,
    t0: float | None = None,
):
    """
    Compute the HF-only same-budget baseline using PyApprox's single-fidelity
    Monte Carlo estimator and allocator.

    This helper is the single-fidelity analogue of the multifidelity PyApprox
    allocation used for ACV-MRP.

    For transparency, the function also computes and prints the simple
    accounting heuristic: floor(usable_budget / estimated hf_cost,
    so that users can compare the PyApprox HF-only allocation against the
    direct budget-divided-by-cost rule.

    Parameters
    ----------
    pilot_info : dict
        Output of `run_pyapprox_pilot(...)`. Must contain:
          - `bkd`
          - `cov_pilot`
          - `costs`
          - `costs_np`
    total_budget : float
        Total wall-clock budget available for the experiment.
    n_pilot : int
        Number of pilot replications previously used. Used only to compute the total
        pilot cost, if we want the pilot cost to be charged against the reported budget.
    count_pilot_cost_against_budget : bool
        If True, subtract the estimated pilot-study cost from `total_budget`
        before allocating the remaining budget.
    verbose : bool, optional
        If True, print diagnostic information to the terminal.
    t0 : float or None, optional
        Start time of the overall experiment, used for elapsed-time logging.

    Returns
    -------
    dict
        Dictionary containing:
          - `allocation_feasible` : whether positive budget remained,
          - `estimated_pilot_cost` : estimated total pilot-study cost,
          - `usable_budget` : budget passed to the HF-only allocator,
          - `hf_cost` : estimated cost per HF replication,
          - `hf_count_floor_heuristic` : floor(usable_budget / hf_cost),
          - `hf_pyapprox_count` : HF count allocated by PyApprox MCAllocator,
          - `hf_predicted_mc_std` : predicted standard deviation of the HF-only MC estimator,
          - `hf_predicted_mc_var` : predicted variance of the HF-only MC estimator,
          - `mc_fitted` : fitted PyApprox HF-only MC estimator object.

    Notes
    -----
    In the single-fidelity setting, the PyApprox MC allocation will often agree
    with the simple floor heuristic or differ by at most rounding details, but
    using `MCEstimator` + `MCAllocator` keeps the HF-only same-budget baseline
    methodologically parallel to the multifidelity PyApprox workflow.
    """
    bkd = pilot_info["bkd"]
    cov_pilot = pilot_info["cov_pilot"]
    costs = pilot_info["costs"]
    costs_np = pilot_info["costs_np"]

    # The pilot phase evaluates each model n_pilot times, so its total estimated
    # cost is the sum of per-model costs multiplied by n_pilot.
    estimated_pilot_cost = float(np.sum(costs_np) * n_pilot)

    # Either charge the pilot cost against the total
    # budget or treat it as external setup cost.
    usable_budget = (
        total_budget - estimated_pilot_cost
        if count_pilot_cost_against_budget
        else total_budget
    )

    hf_cost = float(costs_np[0])

    if hf_cost <= 0 or usable_budget <= 0:
        return {
            "allocation_feasible": False,
            "estimated_pilot_cost": float(estimated_pilot_cost),
            "usable_budget": float(usable_budget),
            "hf_cost": float(hf_cost),
            "hf_count_floor_heuristic": 0,
            "hf_pyapprox_count": 0,
            "hf_predicted_mc_std": float("nan"),
            "hf_predicted_mc_var": float("nan"),
            "mc_fitted": None,
        }

    # Simple accounting rule shown only for comparison against PyApprox's
    # single-fidelity MC allocation.
    hf_count_floor_heuristic = max(0, int(math.floor(usable_budget / hf_cost)))

    # Build the HF-only statistic using only the HF pilot covariance block.
    stat_mc = MultiOutputMean(1, bkd)
    stat_mc.set_pilot_quantities(cov_pilot[:1, :1])

    # Build the PyApprox HF-only MC estimator using only the HF cost entry.
    mc_est = MCEstimator(stat_mc, costs[:1])

    # Ask PyApprox to allocate the usable budget to the single-fidelity
    # high-fidelity Monte Carlo estimator.
    mc_fitted = MCAllocator(mc_est).allocate(usable_budget)

    # PyApprox returns the fitted number of HF samples as a length-1 array.
    hf_pyapprox_count = int(
        np.asarray(mc_fitted.nsamples_per_model()).astype(int).flatten()[0]
    )

    hf_predicted_mc_var = float(mc_fitted.covariance()[0, 0])
    hf_predicted_mc_std = (
        math.sqrt(hf_predicted_mc_var) if hf_predicted_mc_var >= 0 else float("nan")
    )

    if verbose:
        log(
            (
                f"HF-only same-budget allocation: total_budget={total_budget:.6f}, "
                f"Estimated pilot_cost={estimated_pilot_cost:.6f}, usable_budget={usable_budget:.6f}"
            ),
            t0=t0,
            verbose=verbose,
        )
        log(
            f"Estimated HF replication cost: {hf_cost:.6f}",
            t0=t0,
            verbose=verbose,
        )
        log(
            f"HF-only floor heuristic floor(usable_budget / hf_cost) = {hf_count_floor_heuristic}",
            t0=t0,
            verbose=verbose,
        )
        log(
            f"PyApprox HF-only MC allocated sample count: {hf_pyapprox_count}",
            t0=t0,
            verbose=verbose,
        )
        log(
            f"PyApprox HF-only MC predicted std (same computational budget): {hf_predicted_mc_std:.6f}",
            t0=t0,
            verbose=verbose,
        )

    return {
        "allocation_feasible": True,
        "esimated_pilot_cost": float(estimated_pilot_cost),
        "usable_budget": float(usable_budget),
        "hf_cost": float(hf_cost),
        "hf_count_floor_heuristic": int(hf_count_floor_heuristic),
        "hf_pyapprox_count": int(hf_pyapprox_count),
        "hf_predicted_mc_std": float(hf_predicted_mc_std),
        "hf_predicted_mc_var": float(hf_predicted_mc_var),
        "mc_fitted": mc_fitted,
    }


# =============================================================================
# Parallel pilot: batches, timed solves, and the pilot_info built from them
# =============================================================================


def draw_pilot_batches(*, ensemble, batch_size: int, seed: int, n_pilot: int):
    """
    Draw the pilot's scenario batches. Returns an array of shape
    (batch_size * scenario_dim, n_pilot), one flattened batch per column.

    Drawn once, up front, so the batches are fixed by the seed and do not
    depend on how many workers later solve them.
    """
    prior = ScenarioBatchPrior(
        bkd=NumpyBkd(),
        scenario_population=ensemble.high_fidelity_model().scenario_population(),
        batch_size=batch_size,
        seed=seed,
    )
    return np.asarray(prior.rvs(n_pilot), dtype=float)


def evaluate_pilot_batch(
    *,
    model,
    xhat,
    batch,
    batch_size: int,
    solver_name: str,
    solver_options=None,
    artificial_delay_seconds: float = 0.0,
):
    """
    Solve one pilot batch with one model. Returns (gap_estimate, solve_seconds).

    Each pilot solve is timed itself, so the cost estimates come from the same
    batches as the covariance instead of from a separate timing run.
    """
    wrapper = PyApproxModelWrapper(
        model=model,
        xhat=xhat,
        batch_size=batch_size,
        solver_name=solver_name,
        solver_options=solver_options,
        artificial_delay_seconds=artificial_delay_seconds,
    )
    start = time.perf_counter()
    # one column = one batch, the input shape the wrapper expects
    value = wrapper(np.asarray(batch, dtype=float).reshape(-1, 1))
    return float(value[0, 0]), time.perf_counter() - start


def build_pilot_info_from_pairs(hf_values, lf_values, hf_cost: float, lf_cost: float):
    """
    Build pilot_info from paired HF/LF gaps and the two per-solve costs.

    Same keys as `run_pyapprox_pilot` returns for the allocation step, so
    `allocate_pyapprox_budget` and `hf_replications_for_same_budget` work
    unchanged. It needs plain numbers only, so any process can rebuild it.
    """
    hf_values = np.asarray(hf_values, dtype=float)
    lf_values = np.asarray(lf_values, dtype=float)
    if hf_values.ndim != 1 or hf_values.shape != lf_values.shape:
        raise ValueError("hf_values and lf_values must be 1-D and the same length.")
    if len(hf_values) < 2:
        raise ValueError("At least 2 HF/LF pairs are needed to estimate a covariance.")

    bkd = NumpyBkd()

    # PyApprox takes one (nqoi, nsamples) array per model, HF first
    vals = [bkd.array(hf_values.reshape(1, -1)), bkd.array(lf_values.reshape(1, -1))]
    stat = MultiOutputMean(1, bkd)
    (cov_pilot,) = stat.compute_pilot_quantities(vals)
    stat.set_pilot_quantities(cov_pilot)

    cov_np = bkd.to_numpy(cov_pilot)
    rho_hat = (
        cov_np[0, 1] / np.sqrt(cov_np[0, 0] * cov_np[1, 1])
        if cov_np[0, 0] > 0 and cov_np[1, 1] > 0
        else float("nan")
    )

    costs = bkd.array([float(hf_cost), float(lf_cost)])

    return {
        "bkd": bkd,
        "costs": costs,
        "costs_np": bkd.to_numpy(costs),
        "stat": stat,
        "cov_pilot": cov_pilot,
        "cov_np": cov_np,
        "rho_hat_pilot": float(rho_hat),
        "hf_values": hf_values,
        "lf_values": lf_values,
    }


def pilot_info_to_dict(pilot_info):
    """
    Reduce pilot_info to plain numbers: the paired gaps and the two costs.

    pilot_info holds PyApprox objects, which can't be sent to worker processes
    or written to JSON. These numbers are enough to rebuild it exactly.
    """
    return {
        "hf_gap": [float(v) for v in pilot_info["hf_values"]],
        "lf_gap": [float(v) for v in pilot_info["lf_values"]],
        "hf_cost": float(pilot_info["costs_np"][0]),
        "lf_cost": float(pilot_info["costs_np"][1]),
    }


def pilot_info_from_dict(pilot_dict):
    """Rebuild pilot_info from `pilot_info_to_dict` output or from a saved pilot record."""
    return build_pilot_info_from_pairs(
        pilot_dict["hf_gap"],
        pilot_dict["lf_gap"],
        pilot_dict["hf_cost"],
        pilot_dict["lf_cost"],
    )


def build_pilot_record(
    *, settings, hf_gap, lf_gap, hf_seconds, lf_seconds, **metadata
):
    """
    Assemble the record saved as pilot_n{n}.json from the timed pilot solves.

    Costs are the mean solve seconds of the pilot's own batches. Their standard
    errors and a confidence interval for the correlation are stored with them,
    so the pilot's precision can be judged later without re-running it.
    `metadata` (seed, hostname, ...) is stored as given.
    """
    hf_seconds = np.asarray(hf_seconds, dtype=float)
    lf_seconds = np.asarray(lf_seconds, dtype=float)
    n_pilot = len(hf_seconds)

    pilot_info = build_pilot_info_from_pairs(
        hf_gap, lf_gap, float(np.mean(hf_seconds)), float(np.mean(lf_seconds))
    )
    rho_hat = pilot_info["rho_hat_pilot"]

    # 95% confidence interval for rho via the Fisher z-transformation.
    # From wikipedia: https://en.wikipedia.org/wiki/Fisher_transformation :
    # "the Fisher transformation (or Fisher z-transformation) of a Pearson
    # correlation coefficient is its inverse hyperbolic tangent (artanh). When
    # the sample correlation coefficient r is near 1 or -1, its distribution is
    # highly skewed, which makes it difficult to estimate confidence intervals
    # and apply tests of significance for the population correlation coefficient ρ"...
    # z is approximately normal with standard error 1/sqrt(N - 3), so N > 3 is needed.
    rho_ci95 = None
    if n_pilot > 3 and abs(rho_hat) < 1.0:
        z = math.atanh(rho_hat)  # maps (−1, 1) onto the whole number line
        half_width = norm.ppf(0.975) / math.sqrt(n_pilot - 3)  # norm.ppf(0.975) = 1.959963984540054
        rho_ci95 = [math.tanh(z - half_width), math.tanh(z + half_width)]  # tanh maps back to (−1, 1)

    return {
        "settings": settings,
        **pilot_info_to_dict(pilot_info),
        "hf_seconds": hf_seconds.tolist(),
        "lf_seconds": lf_seconds.tolist(),
        "hf_cost_se": float(np.std(hf_seconds, ddof=1) / math.sqrt(n_pilot)),
        "lf_cost_se": float(np.std(lf_seconds, ddof=1) / math.sqrt(n_pilot)),
        "cov": pilot_info["cov_np"].tolist(),
        "rho_hat": rho_hat,
        "rho_ci95": rho_ci95,
        **metadata,
    }


def machine_info():
    """Return the hostname and CPU model, recorded because solve times depend on the hardware."""
    cpu = platform.processor()
    try:
        # Linux often leaves platform.processor() empty; /proc/cpuinfo has the model name
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"hostname": platform.node(), "cpu": cpu}


# =============================================================================
# Saved pilot / true-gap records and the xhat check
# =============================================================================


def check_same_xhat(saved, current, rel_tol=1e-6, abs_tol=1e-8):
    """
    Raise ValueError unless two candidate solutions are the same xhat.

    Names must match exactly; values are compared with a tolerance, so a
    re-solved xhat that differs only in floating-point noise (200.3000001 vs
    200.3) still counts as the same solution.
    """
    if set(saved) != set(current):
        raise ValueError(
            f"Different xhat variables: saved has {sorted(saved)}, current has {sorted(current)}."
        )
    for name in sorted(saved):
        if not math.isclose(float(saved[name]), float(current[name]), rel_tol=rel_tol, abs_tol=abs_tol):
            raise ValueError(
                f"Different xhat: {name} is {saved[name]} in the saved file "
                f"but {current[name]} in this run."
            )


def save_json_record(path, record):
    """Write a pilot or true-gap record to plain JSON, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(record, f, indent=2)


def load_json_record(path, expected_settings, xhat):
    """
    Read a record written by `save_json_record` and check it belongs to this run.

    Raises if it was made with different settings or a different xhat, because
    reusing a pilot from another model, batch size or candidate would give a
    wrong allocation without any visible error.
    """
    with open(path) as f:
        record = json.load(f)

    # compare in JSON form, as saved (e.g. tuples become lists)
    expected = json.loads(json.dumps(expected_settings))
    saved = record.get("settings", {})
    differences = [
        f"{key}: file has {saved.get(key)!r}, this run has {expected.get(key)!r}"
        for key in sorted(set(saved) | set(expected))
        if saved.get(key) != expected.get(key)
    ]
    if differences:
        raise ValueError(
            f"{path} was made with different settings ({'; '.join(differences)}). "
            "Use another --pilot-dir, or remove the file to recompute it."
        )

    check_same_xhat(record["xhat"], xhat)
    return record


# =============================================================================
# Post-hoc pilot check
# =============================================================================


def posthoc_pilot_check(rows):
    """
    Compare the estimated correlation, costs and allocation from the initial pilot with reference values
    pooled from all completed macro-replications at the end (thousands of optimality gap estimate pairs vs the initial N_pilot).
    Returns one row per (n, budget). For reporting and post-hoc checking only: shows how far off the estimates from the pilot study were.

    Pilot values are read from the first row of each (n, budget); every
    macro-replication has the same ones when a single pilot is shared.
    """
    rows_by_n = defaultdict(list)
    for row in rows:
        if row.get("allocation_feasible", False):
            rows_by_n[row["n"]].append(row)

    check_rows = []
    for n in sorted(rows_by_n):
        n_rows = rows_by_n[n]

        # Notation, per macro-rep at this n:
        #   ACV runs m HF solves and m + M LF solves (m paired, M LF-only);
        #   HF same-budget runs m_HF HF solves.
        # All sums below run over this n's macro-reps (all budgets).
        sum_m = sum(r["m_paired"] for r in n_rows)
        sum_m_plus_M = sum(r["m_paired"] + r["M_additional_lf"] for r in n_rows)
        sum_m_HF = sum(r["hf_same_budget_m"] for r in n_rows)
        sum_acv_time = sum(r["elapsed_acv_seconds"] for r in n_rows)
        sum_hf_budget_time = sum(r["elapsed_hf_budget_seconds"] for r in n_rows)

        # c_HF = sum(HF same-budget time) / sum(m_HF)
        # measured: those runs contain HF solves only
        reference_hf_cost = sum_hf_budget_time / sum_m_HF

        # c_LF = (sum(ACV time) - c_HF * sum(m)) / sum(m + M)
        # estimated: ACV time = m * c_HF + (m + M) * c_LF is recorded as one
        # total, so the HF part is taken out and the rest is split over the LF solves
        reference_lf_cost = (sum_acv_time - reference_hf_cost * sum_m) / sum_m_plus_M

        # reference pairs: each macro-rep's m paired gaps are independent draws of (HF gap, LF gap)
        hf_values = [v for r in n_rows for v in r["acv_F_values"]]
        lf_values = [v for r in n_rows for v in r["acv_G_paired_values"]]
        reference_info = build_pilot_info_from_pairs(
            hf_values, lf_values, reference_hf_cost, reference_lf_cost
        )

        rows_by_budget = defaultdict(list)
        for row in n_rows:
            rows_by_budget[row["budget"]].append(row)

        for budget in sorted(rows_by_budget):
            first = rows_by_budget[budget][0]

            # the reference (m, M) stays NaN whenever no allocation can be computed
            reference_m, reference_M = float("nan"), float("nan")
            # timing noise can make the estimated c_LF non-positive: nothing to allocate then
            if reference_lf_cost > 0:
                try:
                    # same budget the pilot's allocation had, so the two (m, M) are directly comparable;
                    # remaining_budget already has any pilot charge taken out
                    reference_alloc = allocate_pyapprox_budget(
                        pilot_info=reference_info,
                        total_budget=first["remaining_budget"],
                        n_pilot=0,
                        count_pilot_cost_against_budget=False,
                    )
                    reference_m = reference_alloc["m_paired"]
                    reference_M = reference_alloc["M_additional_lf"]
                except ValueError:
                    # PyApprox raises when its best split leaves under 1 HF solve: a small B, or rho near 1
                    # (LF solves then explain HF so well that nearly all of B goes to LF). This check is
                    # only a report, so keep NaN rather than stop the run before the debug JSON is written
                    pass

            check_rows.append(
                {
                    "n": int(n),  # scenarios per batch
                    "budget": float(budget),  # total budget B, in seconds
                    "pilot_rho_hat": float(first["pilot_rho_hat"]),  # HF-LF correlation from the pilot
                    "reference_rho_hat": float(reference_info["rho_hat_pilot"]),  # same, from the pooled main-run pairs
                    "estimated_hf_cost": float(first["estimated_hf_cost"]),  # pilot's seconds per HF solve
                    "reference_hf_cost": float(reference_hf_cost),  # c_HF: measured seconds per HF solve in the main run
                    "estimated_lf_cost": float(first["estimated_lf_cost"]),  # pilot's seconds per LF solve
                    "parallel_estimated_reference_lf_cost": float(reference_lf_cost),  # c_LF: estimated seconds per LF solve in the main run
                    "m_paired": int(first["m_paired"]),  # m chosen from the pilot
                    "M_additional_lf": int(first["M_additional_lf"]),  # M chosen from the pilot
                    "reference_m_paired": reference_m,  # m the reference values would choose
                    "reference_M_additional_lf": reference_M,  # M the reference values would choose
                    "n_ref_pairs": len(hf_values),  # pooled (HF, LF) pairs behind the reference
                }
            )

    return check_rows
