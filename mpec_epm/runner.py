from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import json
import re
from typing import Iterable

from .solver import MpecEpmConfig, MpecEpmResult, solve_instance


SUPPORTED_SUFFIXES = {".lp", ".mps"}


def run_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    config: MpecEpmConfig,
    skip_solved: bool = True,
) -> list[MpecEpmResult]:
    input_path = Path(input_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    instances = list_instances(input_path)
    results: list[MpecEpmResult] = []
    summary_path = output_dir / "summary.jsonl"

    for instance in instances:
        result_path = output_dir / f"{safe_stem(instance)}.json"
        if skip_solved and _is_completed_result(result_path):
            print(f"SKIP {instance} -> {result_path}", flush=True)
            continue

        print(f"SOLVE {instance}", flush=True)
        result = solve_instance(instance, config, progress_callback=_make_progress_printer(instance.name))
        _write_json(result_path, result.to_json_dict())
        with summary_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(_summary_row(result), ensure_ascii=False) + "\n")
        results.append(result)
        obj = "NA" if result.objective_value is None else f"{result.objective_value:.12g}"
        print(f"DONE {instance.name}: status={result.status}, feasible={result.feasible}, obj={obj}", flush=True)

    return results


def list_instances(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported file suffix: {input_path}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(str(input_path))
    return sorted(
        p for p in input_path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def safe_stem(path: Path) -> str:
    raw = str(path.resolve()).strip("/").replace("/", "__")
    raw = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)
    return raw


def _is_completed_result(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return data.get("status") in {"feasible", "no_feasible_solution", "error"}


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _make_progress_printer(instance_name: str):
    def print_progress(event: dict) -> None:
        obj = event["objective_value"]
        elapsed = event["cumulative_iter_time_sec"]
        print(
            f"BETTER_FEASIBLE {instance_name}: source={event['source']}, "
            f"iter={event['iteration']}, obj={obj:.12g}, iter_time_sum={elapsed:.3f}s",
            flush=True,
        )

    return print_progress


def _summary_row(result: MpecEpmResult) -> dict:
    return {
        "instance": result.instance,
        "status": result.status,
        "sense": result.sense,
        "n_vars": result.n_vars,
        "n_cons": result.n_cons,
        "feasible": result.feasible,
        "objective_value": result.objective_value,
        "normalized_min_objective": result.normalized_min_objective,
        "repair_status": result.repair_status,
        "epm_time_sec": result.epm_time_sec,
        "repair_time_sec": result.repair_time_sec,
        "total_time_sec": result.total_time_sec,
        "best_dist": result.best_dist,
        "best_fractionality": result.best_fractionality,
        "message": result.message,
    }
