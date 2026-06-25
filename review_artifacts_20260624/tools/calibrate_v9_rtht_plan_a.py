from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(r"E:\桌面2.0\bioai\v9_code_bundle\v9_code_bundle")
RUN_V9_PATH = PROJECT_ROOT / "scripts" / "run_v9.py"
DEFAULT_OBS_CSV = WORKSPACE_ROOT / "data" / "literature" / "bruningk2019" / "extracted" / "all_points.csv"
DEFAULT_OUT_DIR = WORKSPACE_ROOT / "tmp_v9_calibration_planA"

SEARCH_BOUNDS = {
    "HT_ALPHA0": {"min": 0.005, "max": 0.06, "scale": "linear"},
    "HT_BETA": {"min": 0.00001, "max": 0.0003, "scale": "log"},
    "HT_PLATEAU": {"min": 0.005, "max": 0.15, "scale": "linear"},
    "P_CLEAR_DHT_HT": {"min": 0.005, "max": 0.08, "scale": "linear"},
}

DEFAULT_OVERRIDES = {
    "HT_ALPHA0": 0.04,
    "HT_BETA": 0.0002,
    "HT_PLATEAU": 0.01,
    "P_CLEAR_DHT_HT": 0.04,
}

PRIMARY_GROUPS = [
    {"name": "HT 80 CEM43", "dose_gy": None, "cem43": 80, "weight": 1.0},
    {"name": "HT 240 CEM43", "dose_gy": None, "cem43": 240, "weight": 1.4},
    {"name": "2 Gy + 80 CEM43", "dose_gy": 2, "cem43": 80, "weight": 1.2},
    {"name": "2 Gy + 160 CEM43", "dose_gy": 2, "cem43": 160, "weight": 1.8},
]

SECONDARY_GROUPS = [
    {"name": "Control", "dose_gy": None, "cem43": None, "weight": 0.0},
    {"name": "2 Gy RT only", "dose_gy": 2, "cem43": None, "weight": 0.0},
]

HEURISTIC_CANDIDATES = [
    {"HT_ALPHA0": 0.005, "HT_BETA": 0.00001, "HT_PLATEAU": 0.08, "P_CLEAR_DHT_HT": 0.02},
    {"HT_ALPHA0": 0.008, "HT_BETA": 0.000015, "HT_PLATEAU": 0.12, "P_CLEAR_DHT_HT": 0.04},
    {"HT_ALPHA0": 0.012, "HT_BETA": 0.00003, "HT_PLATEAU": 0.10, "P_CLEAR_DHT_HT": 0.06},
    {"HT_ALPHA0": 0.018, "HT_BETA": 0.00005, "HT_PLATEAU": 0.06, "P_CLEAR_DHT_HT": 0.015},
]


def load_run_v9_module():
    if not RUN_V9_PATH.exists():
        raise FileNotFoundError(f"run_v9.py not found: {RUN_V9_PATH}")
    spec = importlib.util.spec_from_file_location("run_v9_plan_a", RUN_V9_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec from {RUN_V9_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN_V9 = load_run_v9_module()
TumorCA = RUN_V9.TumorCA
Params = RUN_V9.Params
CellType = RUN_V9.CellType
STEP_HOURS_NORMAL = RUN_V9.STEP_HOURS_NORMAL
SIM_T0_DAY = RUN_V9.SIM_T0_DAY
DAYS_PER_STEP = RUN_V9.DAYS_PER_STEP
N_STEPS = RUN_V9.N_STEPS
TREAT_STEP = RUN_V9.TREAT_STEP
OBS_STEPS = RUN_V9.OBS_STEPS


def clip_value(name: str, value: float) -> float:
    bound = SEARCH_BOUNDS[name]
    return float(min(bound["max"], max(bound["min"], value)))


def round_candidate(candidate: dict[str, float]) -> dict[str, float]:
    return {
        "HT_ALPHA0": round(float(candidate["HT_ALPHA0"]), 6),
        "HT_BETA": round(float(candidate["HT_BETA"]), 8),
        "HT_PLATEAU": round(float(candidate["HT_PLATEAU"]), 6),
        "P_CLEAR_DHT_HT": round(float(candidate["P_CLEAR_DHT_HT"]), 6),
    }


def candidate_key(candidate: dict[str, float]) -> tuple[float, float, float, float]:
    rounded = round_candidate(candidate)
    return (
        rounded["HT_ALPHA0"],
        rounded["HT_BETA"],
        rounded["HT_PLATEAU"],
        rounded["P_CLEAR_DHT_HT"],
    )


def lhs_samples(count: int, seed: int) -> list[dict[str, float]]:
    rng = random.Random(seed)
    axes: dict[str, list[float]] = {}
    for name, bound in SEARCH_BOUNDS.items():
        positions = [(i + rng.random()) / count for i in range(count)]
        rng.shuffle(positions)
        values = []
        for pos in positions:
            if bound["scale"] == "log":
                lo = math.log10(bound["min"])
                hi = math.log10(bound["max"])
                raw = 10 ** (lo + pos * (hi - lo))
            else:
                raw = bound["min"] + pos * (bound["max"] - bound["min"])
            values.append(float(raw))
        axes[name] = values

    return [
        {
            "HT_ALPHA0": axes["HT_ALPHA0"][i],
            "HT_BETA": axes["HT_BETA"][i],
            "HT_PLATEAU": axes["HT_PLATEAU"][i],
            "P_CLEAR_DHT_HT": axes["P_CLEAR_DHT_HT"][i],
        }
        for i in range(count)
    ]


def unique_candidates(candidates: list[dict[str, float]]) -> list[dict[str, float]]:
    unique: list[dict[str, float]] = []
    seen = set()
    for candidate in candidates:
        rounded = round_candidate(candidate)
        key = candidate_key(rounded)
        if key in seen:
            continue
        seen.add(key)
        unique.append(rounded)
    return unique


def local_neighbors(parent: dict[str, float], count: int, seed: int) -> list[dict[str, float]]:
    rng = random.Random(seed)
    seen = {candidate_key(parent)}
    out: list[dict[str, float]] = []
    attempts = 0
    while len(out) < count and attempts < count * 40:
        attempts += 1
        candidate = {}
        for name, bound in SEARCH_BOUNDS.items():
            base = float(parent[name])
            if bound["scale"] == "log":
                factor = 10 ** rng.uniform(-0.18, 0.18)
                raw = base * factor
            else:
                span = (bound["max"] - bound["min"]) * 0.18
                raw = base + rng.uniform(-span, span)
            candidate[name] = clip_value(name, raw)
        key = candidate_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        out.append(round_candidate(candidate))
    return out


def build_base_param_kwargs(
    *,
    ht_enabled: bool,
    rt_enabled: bool,
    dose_gy: float | None,
    grid_dim: int,
    grid_size: int,
    init_radius: int,
    use_v9_features: bool,
    rt_delay_steps: int | None,
) -> dict[str, float | int | bool]:
    return {
        "GRID_DIM": grid_dim,
        "GRID_SIZE": grid_size,
        "N_STEPS": N_STEPS,
        "INIT_TUMOR_RADIUS": init_radius,
        "INIT_NORMAL_FRAC": 0.0,
        "P_HYPOXIA_DEATH": 0.05,
        "CLEAR_NECROTIC": 0.0005,
        "USE_SHUFFLE_INWARD": True,
        "SHUFFLE_EVERY_N": 4,
        "SHUFFLE_PROB": 0.1 if grid_dim == 2 else 0.05,
        "USE_DAY3_OFFSET": True,
        "DAY3_OFFSET_DAYS": 3.0,
        "USE_OER_CONTINUOUS": True,
        "USE_PEARCE_R": True,
        "USE_ALPHA_R": True,
        "HT_ENABLED": ht_enabled,
        "HT_TEMP": 47.0,
        "HT_START": TREAT_STEP,
        "HT_DURATION": 1 if ht_enabled else 0,
        "HT_PLATEAU": DEFAULT_OVERRIDES["HT_PLATEAU"],
        "HT_GAMMA_CYCLING": 0.5,
        "HT_GAMMA_G0": 0.01,
        "HT_BETA": DEFAULT_OVERRIDES["HT_BETA"],
        "HT_ALPHA0": DEFAULT_OVERRIDES["HT_ALPHA0"],
        "HT_DEATH_DELAY_HOURS_MEAN": 48.0,
        "HT_DEATH_DELAY_HOURS_STD": 12.0,
        "HT_SUBSTEP_MIN": 1.0,
        "USE_DHT_CLEAR": use_v9_features,
        "P_CLEAR_DHT_HT": DEFAULT_OVERRIDES["P_CLEAR_DHT_HT"] if use_v9_features else 0.0,
        "USE_REOXYGENATION": use_v9_features,
        "REOXY_DHT_THRESH": 1500,
        "REOXY_O2_BOOST": 0.4,
        "RT_ENABLED": rt_enabled,
        "RT_DOSE_GY": dose_gy or 0.0,
        "RT_ALPHA": 0.3,
        "RT_BETA": 0.03,
        "RT_TIME_HOURS": rt_delay_steps or 0,
        "P_MITOTIC_DEATH_LT_DELAY": 0.44,
        "P_MITOTIC_DEATH_GT_DELAY": 0.59,
        "T_DELAY_RT_HOURS": 84.0,
    }


def run_v9_simulation_with_overrides(
    *,
    cem43: int | None,
    dose_gy: float | None,
    seed: int,
    param_overrides: dict[str, float] | None = None,
    rt_delay_steps: int | None = None,
    grid_dim: int = 2,
    grid_size: int = 80,
    init_radius: int | None = None,
    use_v9_features: bool = True,
):
    from tumor_ca.modules import chemo as chemo_mod
    from tumor_ca.modules import hyperthermia as ht_mod
    from tumor_ca.modules import oxygen as ox_mod
    from tumor_ca.modules import radiotherapy as rt_mod
    from tumor_ca.modules import spheroid as sph
    from tumor_ca.modules import vasculature as vasc_mod

    ht_enabled = cem43 is not None
    rt_enabled = dose_gy is not None
    if cem43 is not None:
        cfg = RUN_V9.make_ht_config(cem43)
        ht_duration_min = float(cfg["duration_min"])
    else:
        ht_duration_min = 0.0
    if rt_enabled and rt_delay_steps is None:
        rt_delay_steps = TREAT_STEP
    if init_radius is None:
        init_radius = 12 if grid_dim == 2 else min(grid_size // 6, 18)

    kwargs = build_base_param_kwargs(
        ht_enabled=ht_enabled,
        rt_enabled=rt_enabled,
        dose_gy=dose_gy,
        grid_dim=grid_dim,
        grid_size=grid_size,
        init_radius=init_radius,
        use_v9_features=use_v9_features,
        rt_delay_steps=rt_delay_steps,
    )
    if param_overrides:
        kwargs.update(param_overrides)
    params = Params(**kwargs)
    ca = TumorCA(params=params, step_hours=STEP_HOURS_NORMAL, seed=seed)
    diameters: list[float] = []

    for step in range(N_STEPS):
        ht_minutes_this_step = ht_duration_min if (ht_enabled and step == TREAT_STEP) else None
        ca.c.STEP_HOURS = STEP_HOURS_NORMAL
        ca.ht_delay_mean_steps = int(round(48.0 / STEP_HOURS_NORMAL))
        ca.ht_delay_std_steps = int(round(12.0 / STEP_HOURS_NORMAL))
        ca._prepare_step_environment(step)
        ca._apply_treatment_events(step, ht_minutes_this_step=ht_minutes_this_step)
        ca._update_cells()
        ca._apply_rt_mitotic_death()
        ca._advance_treatment_clocks(step)
        ca.o2 = ox_mod.solve_oxygen(ca.grid, ca.o2, ca.p)
        if use_v9_features and params.USE_REOXYGENATION:
            ca._apply_reoxygenation_boost()
        ca._stats(step)
        diameters.append(float(RUN_V9.diameter_from_grid(ca.grid, include_dying=True)))

    return diameters, ca, params


def group_penalty(pred: list[float], obs: list[float]) -> float:
    if not pred or not obs:
        return 3.0
    penalty = 0.0
    final_ratio = pred[-1] / max(obs[-1], 1.0)
    min_ratio = min(pred) / max(min(obs), 1.0)
    if final_ratio < 0.45:
        penalty += (0.45 - final_ratio) * 8.0
    if min_ratio < 0.30:
        penalty += (0.30 - min_ratio) * 5.0
    if final_ratio > 1.8:
        penalty += (final_ratio - 1.8) * 1.5
    return float(penalty)


def score_group(r2: float, pred: list[float], obs: list[float]) -> tuple[float, float]:
    clipped_r2 = max(-5.0, min(1.0, float(r2)))
    penalty = group_penalty(pred, obs)
    return float(1.0 - clipped_r2 + penalty), penalty


def evaluate_group(
    group: dict[str, object],
    candidate: dict[str, float],
    seeds: list[int],
) -> dict[str, object]:
    runs = []
    for seed in seeds:
        diameters, _, _ = run_v9_simulation_with_overrides(
            cem43=group["cem43"],
            dose_gy=group["dose_gy"],
            seed=seed,
            param_overrides=candidate,
            grid_dim=2,
            grid_size=80,
            use_v9_features=True,
        )
        runs.append(np.array(diameters, dtype=float))

    length = min(len(run) for run in runs)
    avg_series = np.mean([run[:length] for run in runs], axis=0)
    obs = RUN_V9.get_obs_values(str(group["name"]))
    obs_days = RUN_V9.get_obs_days(str(group["name"]))
    obs_indices = [step for step in OBS_STEPS if step < length]
    pred_at_obs = [float(avg_series[step]) for step in obs_indices]
    obs_match = [float(value) for value in obs[: len(pred_at_obs)]]
    r2 = RUN_V9.compute_r2(obs_match, pred_at_obs)
    loss, penalty = score_group(r2, pred_at_obs, obs_match)
    return {
        "name": group["name"],
        "dose_gy": group["dose_gy"],
        "cem43": group["cem43"],
        "weight": group["weight"],
        "seeds": list(seeds),
        "r2": float(r2),
        "loss": float(loss),
        "penalty": float(penalty),
        "pred_at_obs_days": [round(float(day), 3) for day in obs_days[: len(pred_at_obs)]],
        "pred_um": [round(float(value), 3) for value in pred_at_obs],
        "obs_um": [round(float(value), 3) for value in obs_match],
        "terminal_pred_um": round(float(pred_at_obs[-1]), 3),
        "terminal_obs_um": round(float(obs_match[-1]), 3),
    }


def evaluate_candidate(
    candidate: dict[str, float],
    *,
    seeds: list[int],
    include_secondary: bool,
    fixed_overrides: dict[str, float] | None = None,
) -> dict[str, object]:
    started = time.perf_counter()
    effective_candidate = dict(candidate)
    if fixed_overrides:
        effective_candidate.update(fixed_overrides)
    primary_results = [evaluate_group(group, effective_candidate, seeds) for group in PRIMARY_GROUPS]
    secondary_results = [evaluate_group(group, effective_candidate, seeds) for group in SECONDARY_GROUPS] if include_secondary else []

    weighted_loss = 0.0
    total_weight = 0.0
    for result in primary_results:
        weighted_loss += float(result["weight"]) * float(result["loss"])
        total_weight += float(result["weight"])
    aggregate_loss = weighted_loss / total_weight if total_weight else 999.0
    elapsed = time.perf_counter() - started
    all_results = primary_results + secondary_results
    mean_primary_r2 = statistics.fmean(float(item["r2"]) for item in primary_results)
    return {
        "params": round_candidate(candidate),
        "fixed_overrides": fixed_overrides or {},
        "aggregate_loss": round(float(aggregate_loss), 6),
        "mean_primary_r2": round(float(mean_primary_r2), 6),
        "elapsed_sec": round(float(elapsed), 3),
        "primary_groups": primary_results,
        "secondary_groups": secondary_results,
        "all_groups": all_results,
    }


def evaluate_candidates(
    candidates: list[dict[str, float]],
    *,
    seeds: list[int],
    include_secondary: bool,
    stage_name: str,
    fixed_overrides: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    results = []
    for index, candidate in enumerate(candidates, start=1):
        result = evaluate_candidate(
            candidate,
            seeds=seeds,
            include_secondary=include_secondary,
            fixed_overrides=fixed_overrides,
        )
        result["stage"] = stage_name
        result["candidate_index"] = index
        results.append(result)
        print(
            f"[{stage_name}] {index:02d}/{len(candidates):02d} "
            f"loss={result['aggregate_loss']:.4f} "
            f"mean_R2={result['mean_primary_r2']:.4f} "
            f"params={result['params']}"
        )
    results.sort(key=lambda item: (item["aggregate_loss"], -item["mean_primary_r2"]))
    return results


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def flatten_result(result: dict[str, object]) -> dict[str, object]:
    row = {
        "stage": result.get("stage", ""),
        "candidate_index": result.get("candidate_index", ""),
        "aggregate_loss": result["aggregate_loss"],
        "mean_primary_r2": result["mean_primary_r2"],
    }
    row.update(result["params"])
    for group in result["all_groups"]:
        group_name = str(group["name"]).replace(" ", "_").replace("+", "plus")
        row[f"{group_name}_R2"] = group["r2"]
        row[f"{group_name}_loss"] = group["loss"]
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_best_result(result: dict[str, object]) -> list[str]:
    lines = [
        f"- aggregate_loss: {result['aggregate_loss']:.4f}",
        f"- mean_primary_r2: {result['mean_primary_r2']:.4f}",
        (
            "- params: "
            f"HT_ALPHA0={result['params']['HT_ALPHA0']}, "
            f"HT_BETA={result['params']['HT_BETA']}, "
            f"HT_PLATEAU={result['params']['HT_PLATEAU']}, "
            f"P_CLEAR_DHT_HT={result['params']['P_CLEAR_DHT_HT']}"
        ),
    ]
    for group in result["primary_groups"]:
        lines.append(
            f"- {group['name']}: R2={group['r2']:.4f}, "
            f"terminal={group['terminal_pred_um']:.1f}/{group['terminal_obs_um']:.1f} um"
        )
    return lines


def build_summary_markdown(
    *,
    baseline: dict[str, object],
    coarse_results: list[dict[str, object]],
    refine_results: list[dict[str, object]],
    validation_results: list[dict[str, object]],
    total_elapsed: float,
    obs_csv: Path,
) -> str:
    best = validation_results[0]
    lines = [
        "# 方案 A 校准结果",
        "",
        "## 输入",
        f"- 项目: `{PROJECT_ROOT}`",
        f"- 观测 CSV: `{obs_csv}`",
        f"- 总耗时: `{total_elapsed:.1f}s`",
        "",
        "## 基线",
    ]
    lines.extend(summarize_best_result(baseline))
    lines.extend(
        [
            "",
            "## 粗筛最优",
        ]
    )
    lines.extend(summarize_best_result(coarse_results[0]))
    lines.extend(
        [
            "",
            "## 细化最优",
        ]
    )
    lines.extend(summarize_best_result(refine_results[0]))
    lines.extend(
        [
            "",
            "## 3-seed 复核最优",
        ]
    )
    lines.extend(summarize_best_result(best))
    lines.extend(
        [
            "",
            "## 结论",
            (
                "- 若 `HT 240` 与 `2 Gy + 160` 仍显著负 R2，说明高剂量 HT 杀伤曲线仍偏陡，"
                "仅靠这 4 个参数微调不能完全解释 RTHT 偏差。"
            ),
            (
                "- 若 `HT 80` 和 `2 Gy + 80` 有改善而高剂量仍差，偏差来源更像是高剂量 HT 机制缺失，"
                "而不是 RT 参数本身。"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def run_plan_a(
    *,
    out_dir: Path,
    obs_csv: Path,
    coarse_count: int,
    top_k: int,
    refine_per_parent: int,
    validation_top_n: int,
    fixed_overrides: dict[str, float] | None = None,
) -> dict[str, object]:
    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    RUN_V9.configure_observations(str(obs_csv))

    baseline = evaluate_candidate(
        DEFAULT_OVERRIDES,
        seeds=[42],
        include_secondary=True,
        fixed_overrides=fixed_overrides,
    )
    baseline["stage"] = "baseline"
    baseline["candidate_index"] = 0
    print(
        "[baseline] "
        f"loss={baseline['aggregate_loss']:.4f} "
        f"mean_R2={baseline['mean_primary_r2']:.4f}"
    )

    coarse_candidates = unique_candidates(HEURISTIC_CANDIDATES + lhs_samples(coarse_count, seed=20260624))
    coarse_results = evaluate_candidates(
        coarse_candidates,
        seeds=[42],
        include_secondary=False,
        stage_name="coarse",
        fixed_overrides=fixed_overrides,
    )

    refine_candidates: list[dict[str, float]] = []
    for index, parent in enumerate(coarse_results[:top_k], start=1):
        parent_params = parent["params"]
        refine_candidates.extend(local_neighbors(parent_params, refine_per_parent, seed=20260624 + index))
    unique_refine = unique_candidates(refine_candidates)
    refine_results = evaluate_candidates(
        unique_refine,
        seeds=[42],
        include_secondary=False,
        stage_name="refine",
        fixed_overrides=fixed_overrides,
    )

    finalists = [result["params"] for result in refine_results[:validation_top_n]]
    validation_results = evaluate_candidates(
        finalists,
        seeds=[42, 7, 123],
        include_secondary=True,
        stage_name="validate",
        fixed_overrides=fixed_overrides,
    )

    total_elapsed = time.perf_counter() - started
    summary = {
        "project_root": str(PROJECT_ROOT),
        "run_v9_path": str(RUN_V9_PATH),
        "obs_csv": str(obs_csv),
        "search_bounds": SEARCH_BOUNDS,
        "fixed_overrides": fixed_overrides or {},
        "baseline": baseline,
        "coarse_top": coarse_results[: max(5, top_k)],
        "refine_top": refine_results[: max(5, validation_top_n)],
        "validation": validation_results,
        "best_result": validation_results[0],
        "total_elapsed_sec": round(float(total_elapsed), 3),
    }

    write_json(out_dir / "baseline.json", baseline)
    write_json(out_dir / "coarse_results.json", coarse_results)
    write_json(out_dir / "refine_results.json", refine_results)
    write_json(out_dir / "validation_results.json", validation_results)
    write_json(out_dir / "summary.json", summary)
    write_csv(out_dir / "coarse_results.csv", [flatten_result(item) for item in coarse_results])
    write_csv(out_dir / "refine_results.csv", [flatten_result(item) for item in refine_results])
    write_csv(out_dir / "validation_results.csv", [flatten_result(item) for item in validation_results])
    summary_md = build_summary_markdown(
        baseline=baseline,
        coarse_results=coarse_results,
        refine_results=refine_results,
        validation_results=validation_results,
        total_elapsed=total_elapsed,
        obs_csv=obs_csv,
    )
    (out_dir / "summary.md").write_text(summary_md, encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan A recalibration for v9 HT / RTHT.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--obs-csv", type=Path, default=DEFAULT_OBS_CSV)
    parser.add_argument("--coarse-count", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--refine-per-parent", type=int, default=3)
    parser.add_argument("--validation-top-n", type=int, default=3)
    parser.add_argument("--fixed-overrides-json", type=Path, default=None)
    args = parser.parse_args()
    fixed_overrides = {}
    if args.fixed_overrides_json is not None:
        fixed_overrides = json.loads(args.fixed_overrides_json.read_text(encoding="utf-8"))

    summary = run_plan_a(
        out_dir=args.out_dir,
        obs_csv=args.obs_csv,
        coarse_count=args.coarse_count,
        top_k=args.top_k,
        refine_per_parent=args.refine_per_parent,
        validation_top_n=args.validation_top_n,
        fixed_overrides=fixed_overrides,
    )
    best = summary["best_result"]
    print("")
    print("[done] best validated candidate")
    print(json.dumps(best, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
