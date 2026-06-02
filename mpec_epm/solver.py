from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import math
import time
from typing import Any, Callable

import numpy as np
from pyscipopt import Model, quicksum


@dataclass
class MpecEpmConfig:
    max_outer_iters: int = 60
    rho0: float = 0.01
    rho_scale: float = math.sqrt(10.0)
    rho_update_every: int = 10
    integrality_tol: float = 1e-5
    stop_dist: float = 1e-3
    repair_time_limit: float = 60.0
    threads: int = 1
    scip_quiet: bool = True


@dataclass
class IterationRecord:
    iteration: int
    elapsed_sec: float
    rho: float
    dist: float
    original_objective: float
    normalized_min_objective: float
    score: float
    fractionality: float


@dataclass
class MpecEpmResult:
    instance: str
    status: str
    sense: str
    n_vars: int
    n_cons: int
    objective_value: float | None
    normalized_min_objective: float | None
    feasible: bool
    repair_status: str | None
    repair_time_sec: float | None
    epm_time_sec: float
    total_time_sec: float
    best_dist: float | None
    best_fractionality: float | None
    iterations: list[IterationRecord]
    config: dict[str, Any]
    message: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["iterations"] = [asdict(row) for row in self.iterations]
        return data


class ScipLpSubproblem:
    def __init__(self, path: str | Path, config: MpecEpmConfig):
        self.path = str(path)
        self.model = Model()
        if config.scip_quiet:
            self.model.hideOutput()
        self.model.readProblem(self.path)
        self._set_common_params(config)

        self.vars = self.model.getVars()
        self.n_cons = len(self.model.getConss())
        self.var_names = [v.name for v in self.vars]
        self.vtypes = [v.vtype() for v in self.vars]
        self.lbs = np.array([float(v.getLbGlobal()) for v in self.vars], dtype=float)
        self.ubs = np.array([float(v.getUbGlobal()) for v in self.vars], dtype=float)
        self.original_coeff = np.array([float(v.getObj()) for v in self.vars], dtype=float)
        self.sense = str(self.model.getObjectiveSense()).lower()
        self.objective_offset = _get_obj_offset(self.model)

        _validate_binary_problem(self.vtypes, self.lbs, self.ubs)
        self.model.relax()
        self.vars = self.model.getVars()
        self._optimized_once = False

    def _set_common_params(self, config: MpecEpmConfig) -> None:
        if config.threads > 0:
            self.model.setParam("parallel/maxnthreads", int(config.threads))

    @property
    def n_vars(self) -> int:
        return len(self.vars)

    @property
    def sense_sign(self) -> float:
        return 1.0 if self.sense == "minimize" else -1.0

    @property
    def min_coeff(self) -> np.ndarray:
        return self.sense_sign * self.original_coeff

    @property
    def min_offset(self) -> float:
        return self.sense_sign * self.objective_offset

    def solve_lp(self, coeff: np.ndarray) -> tuple[np.ndarray, str]:
        if self._optimized_once:
            self.model.freeTransform()
        self.model.setObjective(
            quicksum(float(coeff[i]) * self.vars[i] for i in range(self.n_vars)),
            sense="minimize",
        )
        self.model.optimize()
        self._optimized_once = True
        status = str(self.model.getStatus()).lower()
        if status != "optimal":
            raise RuntimeError(f"LP subproblem status is {status}")
        x = np.array([float(self.model.getVal(v)) for v in self.vars], dtype=float)
        return np.clip(x, 0.0, 1.0), status

    def original_objective(self, x: np.ndarray) -> float:
        return float(self.original_coeff @ x + self.objective_offset)

    def normalized_min_objective(self, x: np.ndarray) -> float:
        return float(self.min_coeff @ x + self.min_offset)


class Candidate:
    def __init__(self, x: np.ndarray, dist: float, frac: float, score: float):
        self.x = x.copy()
        self.dist = float(dist)
        self.frac = float(frac)
        self.score = float(score)


ProgressCallback = Callable[[dict[str, Any]], None]


def solve_instance(
    path: str | Path,
    config: MpecEpmConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> MpecEpmResult:
    config = config or MpecEpmConfig()
    start_total = time.perf_counter()
    iterations: list[IterationRecord] = []
    subproblem: ScipLpSubproblem | None = None

    try:
        subproblem = ScipLpSubproblem(path, config)
        n = subproblem.n_vars
        rho = float(config.rho0)
        y = np.zeros(n, dtype=float)

        start_epm = time.perf_counter()
        x, _ = subproblem.solve_lp(subproblem.min_coeff)
        best = _make_candidate(subproblem, x, rho)
        cumulative_iter_time = 0.0
        best_feasible_x: np.ndarray | None = None
        best_feasible_normalized: float | None = None

        for iteration in range(1, config.max_outer_iters + 1):
            iter_start = time.perf_counter()
            coeff = subproblem.min_coeff - 2.0 * rho * (2.0 * y - 1.0)
            x, _ = subproblem.solve_lp(coeff)
            y = _update_y(x)
            candidate = _make_candidate(subproblem, x, rho)
            if _candidate_better(candidate, best):
                best = candidate

            elapsed = time.perf_counter() - iter_start
            cumulative_iter_time += elapsed
            original_objective = subproblem.original_objective(x)
            normalized_objective = subproblem.normalized_min_objective(x)
            iterations.append(
                IterationRecord(
                    iteration=iteration,
                    elapsed_sec=elapsed,
                    rho=rho,
                    dist=candidate.dist,
                    original_objective=original_objective,
                    normalized_min_objective=normalized_objective,
                    score=candidate.score,
                    fractionality=candidate.frac,
                )
            )

            rounded = np.rint(x).clip(0.0, 1.0)
            if candidate.frac <= config.integrality_tol and _check_solution(path, rounded, config):
                rounded_normalized = subproblem.normalized_min_objective(rounded)
                if _objective_better(rounded_normalized, best_feasible_normalized):
                    best_feasible_x = rounded
                    best_feasible_normalized = rounded_normalized
                    _emit_feasible_progress(
                        progress_callback,
                        source="direct",
                        iteration=iteration,
                        objective_value=subproblem.original_objective(rounded),
                        normalized_min_objective=rounded_normalized,
                        cumulative_iter_time_sec=cumulative_iter_time,
                    )

            if iteration % config.rho_update_every == 0:
                rho *= config.rho_scale
            if iteration > 10 and candidate.dist <= config.stop_dist:
                break

        epm_time = time.perf_counter() - start_epm
        repair_start = time.perf_counter()
        repair = repair_binary_projection(path, best.x, config, subproblem)
        repair_time = time.perf_counter() - repair_start
        total_time = time.perf_counter() - start_total

        if repair["x"] is not None:
            z = repair["x"]
            repair_normalized = subproblem.normalized_min_objective(z)
            if _objective_better(repair_normalized, best_feasible_normalized):
                best_feasible_x = z
                best_feasible_normalized = repair_normalized
                source = "direct" if repair["status"] == "rounded_feasible" else "repair"
                _emit_feasible_progress(
                    progress_callback,
                    source=source,
                    iteration=len(iterations),
                    objective_value=subproblem.original_objective(z),
                    normalized_min_objective=repair_normalized,
                    cumulative_iter_time_sec=cumulative_iter_time,
                )

        if best_feasible_x is not None:
            objective = subproblem.original_objective(best_feasible_x)
            normalized = best_feasible_normalized
            status = "feasible"
            feasible = True
        else:
            objective = None
            normalized = None
            status = "no_feasible_solution"
            feasible = False

        return MpecEpmResult(
            instance=str(path),
            status=status,
            sense=subproblem.sense,
            n_vars=n,
            n_cons=subproblem.n_cons,
            objective_value=objective,
            normalized_min_objective=normalized,
            feasible=feasible,
            repair_status=repair["status"],
            repair_time_sec=repair_time,
            epm_time_sec=epm_time,
            total_time_sec=total_time,
            best_dist=best.dist,
            best_fractionality=best.frac,
            iterations=iterations,
            config=asdict(config),
            message=repair.get("message"),
        )
    except Exception as exc:
        total_time = time.perf_counter() - start_total
        return MpecEpmResult(
            instance=str(path),
            status="error",
            sense=subproblem.sense if subproblem else "unknown",
            n_vars=subproblem.n_vars if subproblem else 0,
            n_cons=subproblem.n_cons if subproblem else 0,
            objective_value=None,
            normalized_min_objective=None,
            feasible=False,
            repair_status=None,
            repair_time_sec=None,
            epm_time_sec=0.0,
            total_time_sec=total_time,
            best_dist=None,
            best_fractionality=None,
            iterations=iterations,
            config=asdict(config),
            message=str(exc),
        )


def repair_binary_projection(
    path: str | Path,
    target: np.ndarray,
    config: MpecEpmConfig,
    metadata: ScipLpSubproblem,
) -> dict[str, Any]:
    rounded = np.rint(target).clip(0.0, 1.0)
    if _fractionality(target) <= config.integrality_tol and _check_solution(path, rounded, config):
        return {"status": "rounded_feasible", "x": rounded, "message": None}

    model = Model()
    if config.scip_quiet:
        model.hideOutput()
    model.readProblem(str(path))
    if config.threads > 0:
        model.setParam("parallel/maxnthreads", int(config.threads))
    if config.repair_time_limit > 0:
        model.setParam("limits/time", float(config.repair_time_limit))

    vars_ = model.getVars()
    vtypes = [v.vtype() for v in vars_]
    lbs = np.array([float(v.getLbGlobal()) for v in vars_], dtype=float)
    ubs = np.array([float(v.getUbGlobal()) for v in vars_], dtype=float)
    _validate_binary_problem(vtypes, lbs, ubs)

    if len(vars_) != len(target):
        raise RuntimeError("Repair model variable count differs from EPM model")

    coeff = 1.0 - 2.0 * target
    model.setObjective(
        quicksum(float(coeff[i]) * vars_[i] for i in range(len(vars_))),
        sense="minimize",
    )
    model.optimize()
    status = str(model.getStatus()).lower()
    sol = model.getBestSol()
    if sol is None:
        return {"status": status, "x": None, "message": "SCIP did not find a feasible binary projection"}

    x = np.array([float(model.getSolVal(sol, v)) for v in vars_], dtype=float)
    x = np.rint(x).clip(0.0, 1.0)
    return {"status": status, "x": x, "message": None}


def _make_candidate(subproblem: ScipLpSubproblem, x: np.ndarray, rho: float) -> Candidate:
    dist = _mpec_dist(x)
    frac = _fractionality(x)
    score = subproblem.normalized_min_objective(x) + rho * dist
    return Candidate(x=x, dist=dist, frac=frac, score=score)


def _candidate_better(new: Candidate, old: Candidate) -> bool:
    if new.score < old.score - 1e-9:
        return True
    if abs(new.score - old.score) <= 1e-9 and new.dist < old.dist:
        return True
    return False


def _objective_better(new_normalized: float, old_normalized: float | None) -> bool:
    return old_normalized is None or new_normalized < old_normalized - 1e-9


def _emit_feasible_progress(
    progress_callback: ProgressCallback | None,
    *,
    source: str,
    iteration: int,
    objective_value: float,
    normalized_min_objective: float,
    cumulative_iter_time_sec: float,
) -> None:
    if progress_callback is None:
        return
    progress_callback(
        {
            "source": source,
            "iteration": iteration,
            "objective_value": objective_value,
            "normalized_min_objective": normalized_min_objective,
            "cumulative_iter_time_sec": cumulative_iter_time_sec,
        }
    )


def _update_y(x: np.ndarray) -> np.ndarray:
    v = 2.0 * x - 1.0
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        return np.full_like(x, 0.5)
    return (math.sqrt(len(x)) * v / norm + 1.0) / 2.0


def _mpec_dist(x: np.ndarray) -> float:
    v = 2.0 * x - 1.0
    return float(max(0.0, len(x) - math.sqrt(len(x)) * float(np.linalg.norm(v))))


def _fractionality(x: np.ndarray) -> float:
    return float(np.max(np.minimum(np.abs(x), np.abs(1.0 - x)))) if x.size else 0.0


def _check_solution(path: str | Path, values: np.ndarray, config: MpecEpmConfig) -> bool:
    model = Model()
    if config.scip_quiet:
        model.hideOutput()
    model.readProblem(str(path))
    vars_ = model.getVars()
    if len(vars_) != len(values):
        return False
    sol = model.createSol()
    for var, val in zip(vars_, values):
        model.setSolVal(sol, var, float(val))
    return bool(model.checkSol(sol, printreason=False))


def _validate_binary_problem(vtypes: list[str], lbs: np.ndarray, ubs: np.ndarray) -> None:
    bad: list[str] = []
    for i, (vtype, lb, ub) in enumerate(zip(vtypes, lbs, ubs)):
        binary_type = vtype == "BINARY" or (vtype == "INTEGER" and lb >= -1e-9 and ub <= 1.0 + 1e-9)
        if not binary_type:
            bad.append(f"#{i}:{vtype}[{lb},{ub}]")
        if len(bad) >= 5:
            break
    if bad:
        raise ValueError(
            "MPEC-EPM binary formulation requires all decision variables to be binary; "
            f"non-binary examples: {', '.join(bad)}"
        )


def _get_obj_offset(model: Model) -> float:
    try:
        return float(model.getObjoffset())
    except Exception:
        return 0.0
