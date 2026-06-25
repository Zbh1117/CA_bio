from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from calibrate_v9_rtht_plan_a import (
    DEFAULT_OBS_CSV,
    DEFAULT_OVERRIDES,
    PROJECT_ROOT,
    RUN_V9,
    run_v9_simulation_with_overrides,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = WORKSPACE_ROOT / "tmp_v10_m1_ablation"
SEEDS = [42, 7, 123]

GROUPS = [
    {"name": "HT 240 CEM43", "dose_gy": None, "cem43": 240},
    {"name": "2 Gy RT only", "dose_gy": 2, "cem43": None},
    {"name": "2 Gy + 80 CEM43", "dose_gy": 2, "cem43": 80},
    {"name": "2 Gy + 160 CEM43", "dose_gy": 2, "cem43": 160},
]


def evaluate_group(group: dict[str, object], param_overrides: dict[str, object]) -> dict[str, object]:
    runs = []
    for seed in SEEDS:
        diameters, _, _ = run_v9_simulation_with_overrides(
            cem43=group["cem43"],
            dose_gy=group["dose_gy"],
            seed=seed,
            param_overrides=param_overrides,
            grid_dim=2,
            grid_size=80,
            use_v9_features=True,
        )
        runs.append(diameters)
    avg = [sum(values) / len(values) for values in zip(*runs)]
    obs = RUN_V9.get_obs_values(str(group["name"]))
    obs_days = RUN_V9.get_obs_days(str(group["name"]))
    obs_indices = [step for step in RUN_V9.OBS_STEPS if step < len(avg)]
    pred_at_obs = [float(avg[step]) for step in obs_indices]
    obs_match = [float(value) for value in obs[: len(pred_at_obs)]]
    r2 = RUN_V9.compute_r2(obs_match, pred_at_obs)
    return {
        "name": group["name"],
        "r2": float(r2),
        "pred_at_obs_days": [float(day) for day in obs_days[: len(pred_at_obs)]],
        "pred_um": [round(float(value), 3) for value in pred_at_obs],
        "obs_um": [round(float(value), 3) for value in obs_match],
        "terminal_pred_um": round(float(pred_at_obs[-1]), 3),
        "terminal_obs_um": round(float(obs_match[-1]), 3),
    }


def evaluate_candidate(name: str, param_overrides: dict[str, object]) -> dict[str, object]:
    started = time.perf_counter()
    groups = [evaluate_group(group, param_overrides) for group in GROUPS]
    return {
        "name": name,
        "param_overrides": param_overrides,
        "elapsed_sec": round(float(time.perf_counter() - started), 3),
        "groups": groups,
    }


def build_candidates() -> list[tuple[str, dict[str, object]]]:
    candidates = [("baseline_m1_off", dict(DEFAULT_OVERRIDES))]
    for alpha_max in (0.15, 0.30, 0.45, 0.60):
        for cem50 in (40.0, 80.0, 120.0):
            name = f"m1_alpha{alpha_max:.2f}_cem{int(cem50)}"
            overrides = {
                **DEFAULT_OVERRIDES,
                "USE_RTHT_SYNERGY": True,
                "RTHT_SYNERGY_ALPHA_MAX": alpha_max,
                "RTHT_SYNERGY_BETA_MAX": 0.0,
                "RTHT_SYNERGY_CEM50": cem50,
                "RTHT_SYNERGY_DECAY_HOURS": 24.0,
            }
            candidates.append((name, overrides))
    return candidates


def find_group(result: dict[str, object], group_name: str) -> dict[str, object]:
    return next(group for group in result["groups"] if group["name"] == group_name)


def candidate_score(baseline: dict[str, object], result: dict[str, object]) -> float:
    baseline_80 = find_group(baseline, "2 Gy + 80 CEM43")
    result_80 = find_group(result, "2 Gy + 80 CEM43")
    baseline_160 = find_group(baseline, "2 Gy + 160 CEM43")
    result_160 = find_group(result, "2 Gy + 160 CEM43")
    improve_80 = float(result_80["r2"]) - float(baseline_80["r2"])
    worsen_160 = max(0.0, float(baseline_160["r2"]) - float(result_160["r2"]))
    return improve_80 - 0.03 * worsen_160


def summarize_delta(baseline: dict[str, object], result: dict[str, object], group_name: str) -> str:
    b = find_group(baseline, group_name)
    r = find_group(result, group_name)
    return (
        f"- {group_name}: ΔR2={float(r['r2']) - float(b['r2']):+.4f}, "
        f"terminal={b['terminal_pred_um']:.1f}->{r['terminal_pred_um']:.1f} um"
    )


def build_report(results: list[dict[str, object]], best: dict[str, object]) -> str:
    baseline = results[0]
    lines = [
        "# T2 / M1 即时 RT+HT 增敏独立消融验收",
        "",
        "## 设计",
        "- 只启用 `USE_RTHT_SYNERGY`。",
        "- 本轮只扫描 `RTHT_SYNERGY_ALPHA_MAX` 与 `RTHT_SYNERGY_CEM50`。",
        "- 保持 `RTHT_SYNERGY_BETA_MAX = 0.0`，避免在 T2 就引入过强二次项。",
        "- 目的不是最终联合拟合，而是验证 `M1` 能否只动 `RTHT`，并优先改善 `2 Gy + 80 CEM43`。",
        "",
        "## 最优候选",
        f"- name: `{best['name']}`",
        f"- overrides: `{best['param_overrides']}`",
        f"- score: `{best['score']:.4f}`",
        "",
        "## 相对基线变化",
        summarize_delta(baseline, best, "HT 240 CEM43"),
        summarize_delta(baseline, best, "2 Gy RT only"),
        summarize_delta(baseline, best, "2 Gy + 80 CEM43"),
        summarize_delta(baseline, best, "2 Gy + 160 CEM43"),
        "",
        "## 验收判断",
        (
            "- 若 `2 Gy + 80 CEM43` 明显改善、`2 Gy RT only` 基本不动、`HT 240` 不受影响，"
            "则说明 `M1` 作为联合特异性通道成立。"
        ),
        (
            "- 若 `2 Gy + 160 CEM43` 同时恶化，则符合预期：这说明还需要 `M2` 的高剂量保护 / 饱和机制。"
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Review v10 M1 RTHT synergy ablation.")
    parser.add_argument("--obs-csv", type=Path, default=DEFAULT_OBS_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    RUN_V9.configure_observations(str(args.obs_csv))

    results = []
    for name, overrides in build_candidates():
        result = evaluate_candidate(name, overrides)
        results.append(result)
        print(f"[candidate] {name} {result['elapsed_sec']:.1f}s")
        for group in result["groups"]:
            print(f"  {group['name']}: R2={group['r2']:.4f}, terminal={group['terminal_pred_um']:.1f}/{group['terminal_obs_um']:.1f} um")

    baseline = results[0]
    ranked = []
    for result in results[1:]:
        scored = dict(result)
        scored["score"] = round(candidate_score(baseline, result), 6)
        ranked.append(scored)
    ranked.sort(key=lambda item: item["score"], reverse=True)
    best = ranked[0]

    payload = {
        "project_root": str(PROJECT_ROOT),
        "obs_csv": str(args.obs_csv),
        "seeds": SEEDS,
        "baseline": baseline,
        "ranked_candidates": ranked,
        "best_candidate": best,
    }
    (args.out_dir / "results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "report.md").write_text(build_report(results, best), encoding="utf-8")


if __name__ == "__main__":
    main()
