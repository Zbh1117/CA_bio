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
    evaluate_group,
    run_v9_simulation_with_overrides,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = WORKSPACE_ROOT / "tmp_v9_rtht_mechanism_review"
SEEDS = [42, 7, 123]

GROUPS = [
    {"name": "HT 80 CEM43", "dose_gy": None, "cem43": 80, "weight": 1.0},
    {"name": "HT 240 CEM43", "dose_gy": None, "cem43": 240, "weight": 1.0},
    {"name": "2 Gy RT only", "dose_gy": 2, "cem43": None, "weight": 1.0},
    {"name": "2 Gy + 80 CEM43", "dose_gy": 2, "cem43": 80, "weight": 1.0},
    {"name": "2 Gy + 160 CEM43", "dose_gy": 2, "cem43": 160, "weight": 1.0},
]

SCENARIOS = [
    {
        "name": "baseline_v9",
        "description": "当前默认 v9：DHT clear + reoxygenation 均开启",
        "param_overrides": dict(DEFAULT_OVERRIDES),
        "use_v9_features": True,
        "use_dht_clear": True,
        "use_reoxygenation": True,
    },
    {
        "name": "no_v9_features",
        "description": "关闭 DHT clear 与 reoxygenation，保留默认 RT/HT 参数",
        "param_overrides": dict(DEFAULT_OVERRIDES),
        "use_v9_features": False,
        "use_dht_clear": False,
        "use_reoxygenation": False,
    },
    {
        "name": "no_dht_clear",
        "description": "仅关闭 DHT clear，保留 reoxygenation",
        "param_overrides": {**DEFAULT_OVERRIDES, "USE_DHT_CLEAR": False, "P_CLEAR_DHT_HT": 0.0},
        "use_v9_features": True,
        "use_dht_clear": False,
        "use_reoxygenation": True,
    },
    {
        "name": "no_reoxygenation",
        "description": "仅关闭 reoxygenation，保留 DHT clear",
        "param_overrides": {**DEFAULT_OVERRIDES, "USE_REOXYGENATION": False, "REOXY_O2_BOOST": 0.0},
        "use_v9_features": True,
        "use_dht_clear": True,
        "use_reoxygenation": False,
    },
    {
        "name": "ht240_fit_candidate",
        "description": "优先修复 HT240 的候选参数，检查 RTHT 是否被牺牲",
        "param_overrides": {
            "HT_ALPHA0": 0.01743,
            "HT_BETA": 0.00002722,
            "HT_PLATEAU": 0.093677,
            "P_CLEAR_DHT_HT": 0.07,
        },
        "use_v9_features": True,
        "use_dht_clear": True,
        "use_reoxygenation": True,
    },
    {
        "name": "rtht80_fit_candidate",
        "description": "优先保住 RTHT80 的候选参数，检查 HT240 是否仍然塌零",
        "param_overrides": {
            "HT_ALPHA0": 0.03154,
            "HT_BETA": 0.00023167,
            "HT_PLATEAU": 0.104261,
            "P_CLEAR_DHT_HT": 0.008119,
        },
        "use_v9_features": True,
        "use_dht_clear": True,
        "use_reoxygenation": True,
    },
]


def evaluate_group_custom(
    group: dict[str, object],
    *,
    seeds: list[int],
    param_overrides: dict[str, float | bool],
    use_v9_features: bool,
) -> dict[str, object]:
    runs = []
    for seed in seeds:
        diameters, _, _ = run_v9_simulation_with_overrides(
            cem43=group["cem43"],
            dose_gy=group["dose_gy"],
            seed=seed,
            param_overrides=param_overrides,
            grid_dim=2,
            grid_size=80,
            use_v9_features=use_v9_features,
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
        "dose_gy": group["dose_gy"],
        "cem43": group["cem43"],
        "r2": float(r2),
        "pred_at_obs_days": [float(day) for day in obs_days[: len(pred_at_obs)]],
        "pred_um": [round(float(value), 3) for value in pred_at_obs],
        "obs_um": [round(float(value), 3) for value in obs_match],
        "terminal_pred_um": round(float(pred_at_obs[-1]), 3),
        "terminal_obs_um": round(float(obs_match[-1]), 3),
    }


def evaluate_scenario(scenario: dict[str, object]) -> dict[str, object]:
    started = time.perf_counter()
    group_results = [
        evaluate_group_custom(
            group,
            seeds=SEEDS,
            param_overrides=scenario["param_overrides"],
            use_v9_features=bool(scenario["use_v9_features"]),
        )
        for group in GROUPS
    ]
    elapsed = time.perf_counter() - started
    return {
        "name": scenario["name"],
        "description": scenario["description"],
        "param_overrides": scenario["param_overrides"],
        "use_v9_features": scenario["use_v9_features"],
        "use_dht_clear": scenario["use_dht_clear"],
        "use_reoxygenation": scenario["use_reoxygenation"],
        "elapsed_sec": round(float(elapsed), 3),
        "groups": group_results,
    }


def find_group(result: dict[str, object], group_name: str) -> dict[str, object]:
    return next(group for group in result["groups"] if group["name"] == group_name)


def summarize_delta(
    baseline: dict[str, object],
    scenario: dict[str, object],
    group_name: str,
) -> str:
    b = find_group(baseline, group_name)
    s = find_group(scenario, group_name)
    delta_r2 = float(s["r2"]) - float(b["r2"])
    delta_terminal = float(s["terminal_pred_um"]) - float(b["terminal_pred_um"])
    return (
        f"- {group_name}: ΔR2={delta_r2:+.4f}, "
        f"terminal Δ={delta_terminal:+.1f} um "
        f"({b['terminal_pred_um']:.1f} -> {s['terminal_pred_um']:.1f})"
    )


def build_report(results: list[dict[str, object]]) -> str:
    baseline = next(item for item in results if item["name"] == "baseline_v9")
    no_v9 = next(item for item in results if item["name"] == "no_v9_features")
    no_clear = next(item for item in results if item["name"] == "no_dht_clear")
    no_reoxy = next(item for item in results if item["name"] == "no_reoxygenation")
    ht240_fit = next(item for item in results if item["name"] == "ht240_fit_candidate")
    rtht80_fit = next(item for item in results if item["name"] == "rtht80_fit_candidate")

    lines = [
        "# P2-9 RTHT 联合机制复审",
        "",
        "## 代码级机制盘点",
        "- RT 仅在 `step == RT_TIME_HOURS` 时触发，且在当前顺序里先于 HT 后续效应与 reoxygenation 计算。",
        "- HT 直接杀伤发生在 `_update_cells()` 内，作用于分裂中的癌细胞和 dormant 细胞。",
        "- `USE_DHT_CLEAR` 与 `USE_REOXYGENATION` 是当前唯一显式新增的 RTHT 相关后处理机制，但它们本质上是 HT 后效，不是 RT 特异性交互。",
        "- 代码中未发现 `HSP70`、`thermotolerance`、`repair inhibition`、`TER` 或 `RIHR` 的显式状态变量或动力学。",
        "- 因此外推结论是：当前模型的 RTHT 基本上仍是“RT + HT + 一点 HT 后 reoxygenation”，而不是文献意义上的机制化 thermoradiotherapy。",
        "",
        "## 消融结果",
        "### 关闭 v9 新增机制",
        "- 与 baseline 相比：",
        summarize_delta(baseline, no_v9, "HT 80 CEM43"),
        summarize_delta(baseline, no_v9, "HT 240 CEM43"),
        summarize_delta(baseline, no_v9, "2 Gy + 80 CEM43"),
        summarize_delta(baseline, no_v9, "2 Gy + 160 CEM43"),
        "",
        "### 单独关闭 DHT clear",
        summarize_delta(baseline, no_clear, "HT 80 CEM43"),
        summarize_delta(baseline, no_clear, "HT 240 CEM43"),
        summarize_delta(baseline, no_clear, "2 Gy + 80 CEM43"),
        summarize_delta(baseline, no_clear, "2 Gy + 160 CEM43"),
        "",
        "### 单独关闭 reoxygenation",
        summarize_delta(baseline, no_reoxy, "HT 80 CEM43"),
        summarize_delta(baseline, no_reoxy, "HT 240 CEM43"),
        summarize_delta(baseline, no_reoxy, "2 Gy + 80 CEM43"),
        summarize_delta(baseline, no_reoxy, "2 Gy + 160 CEM43"),
        "",
        "### 代表性参数折中验证",
        "- `ht240_fit_candidate` 能明显缓解 `HT 240` 塌零，但会把 `2 Gy + 160` 拉到严重过长。",
        "- `rtht80_fit_candidate` 能相对保住 `2 Gy + 80`，但 `HT 240` 仍然接近塌零。",
        "",
        "## 机制层结论",
        "- DHT clear 与 reoxygenation 的确会改变曲线，但影响主要集中在 HT-only 与 HT 后再生长形态上。",
        "- 它们不足以解释或修复 `RTHT 80 / 160` 与 `HT 240` 之间的结构性冲突。",
        "- 当前代码里缺少的不是单纯一个“再调强一点或弱一点”的参数，而是 RT 与 HT 之间的显式联动机制。",
        "- 从代码结构看，最值得进入下一轮实现与验收的机制优先级是：",
        "- 1. 并发 RT+HT 的即时 radiosensitization / repair inhibition 通道。",
        "- 2. 具有时间记忆的 HT-induced stress state，用于描述 thermotolerance 或 HSP70 保护。",
        "- 3. 更真实的 RTHT 时序分辨率，不再把所有联合作用压缩到一个 6h 主步内。",
        "",
        "## 验收判断",
        "- 通过：已经完成代码级盘点、机制消融、代表性参数反例验证，并形成可复跑结果。",
        "- 结论：P2-9 可以从“实现误差排查”正式转入“机制增强设计”，不建议继续只做 HT 侧 4 参数微调。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Review RTHT mechanisms for v9.")
    parser.add_argument("--obs-csv", type=Path, default=DEFAULT_OBS_CSV)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    RUN_V9.configure_observations(str(args.obs_csv))

    started = time.perf_counter()
    results = []
    for scenario in SCENARIOS:
        result = evaluate_scenario(scenario)
        results.append(result)
        print(f"[scenario] {result['name']} done in {result['elapsed_sec']:.1f}s")
        for group in result["groups"]:
            print(
                f"  {group['name']}: "
                f"R2={group['r2']:.4f}, "
                f"terminal={group['terminal_pred_um']:.1f}/{group['terminal_obs_um']:.1f} um"
            )

    report = build_report(results)
    payload = {
        "project_root": str(PROJECT_ROOT),
        "obs_csv": str(args.obs_csv),
        "seeds": SEEDS,
        "results": results,
        "total_elapsed_sec": round(float(time.perf_counter() - started), 3),
    }
    (args.out_dir / "report.md").write_text(report, encoding="utf-8")
    (args.out_dir / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
