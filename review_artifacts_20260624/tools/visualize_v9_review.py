from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = WORKSPACE_ROOT / "tmp_v9_visual_review"
OBS_DAYS = [4.0, 7.0, 11.0, 14.0, 18.0, 21.0, 25.0]

KEY_GROUPS = [
    "Control",
    "2 Gy RT only",
    "HT 80 CEM43",
    "HT 240 CEM43",
    "2 Gy + 80 CEM43",
    "2 Gy + 160 CEM43",
]

RAW_GROUP_MAP = {
    "Control": "Control",
    "2 Gy RT only": "2 Gy",
    "HT 40 CEM43": "40 CEM43",
    "HT 80 CEM43": "80 CEM43",
    "HT 240 CEM43": "240 CEM43",
    "2 Gy + 40 CEM43": "2 Gy + 40 CEM43",
    "2 Gy + 80 CEM43": "2 Gy + 80 CEM43",
    "2 Gy + 160 CEM43": "2 Gy + 160 CEM43",
    "5 Gy RT only": "5 Gy",
    "10 Gy RT only": "10 Gy",
}

PLOT_ORDER = [
    "baseline_v9",
    "m1_best",
    "m1_plus_ht_recal",
    "no_v9_features",
    "no_dht_clear",
    "no_reoxygenation",
    "ht240_fit_candidate",
    "rtht80_fit_candidate",
]

PLOT_LABELS = {
    "baseline_v9": "v9 baseline",
    "m1_best": "v10 M1 best",
    "m1_plus_ht_recal": "v10 M1 + HT recal",
    "no_v9_features": "no v9 features",
    "no_dht_clear": "no DHT clear",
    "no_reoxygenation": "no reoxygenation",
    "ht240_fit_candidate": "HT240 fit candidate",
    "rtht80_fit_candidate": "RTHT80 fit candidate",
}

PLOT_COLORS = {
    "baseline_v9": "#1f77b4",
    "m1_best": "#ff7f0e",
    "m1_plus_ht_recal": "#d62728",
    "no_v9_features": "#9467bd",
    "no_dht_clear": "#2ca02c",
    "no_reoxygenation": "#8c564b",
    "ht240_fit_candidate": "#17becf",
    "rtht80_fit_candidate": "#e377c2",
}

# These mechanism-focused values were accepted and recorded in the repair log.
MECHANISM_AUDIT_R2 = {
    "baseline_v9": {
        "2 Gy + 80 CEM43": -0.5487,
        "2 Gy + 160 CEM43": -26.5218,
    },
    "m1_best": {
        "2 Gy + 80 CEM43": -0.5046,
        "2 Gy + 160 CEM43": -20.2413,
    },
    "m2_p0.4_c80": {
        "2 Gy + 80 CEM43": -0.3537,
        "2 Gy + 160 CEM43": -24.7701,
    },
    "m2_p0.7_c120": {
        "2 Gy + 80 CEM43": -0.5794,
        "2 Gy + 160 CEM43": -19.8053,
    },
    "m3_m1_rt_before_ht": {
        "2 Gy + 80 CEM43": -0.5686,
        "2 Gy + 160 CEM43": -26.8171,
    },
    "m3_m1_rt_after_ht": {
        "2 Gy + 80 CEM43": -0.5046,
        "2 Gy + 160 CEM43": -20.2413,
    },
    "m3_m2_rt_before_ht": {
        "2 Gy + 80 CEM43": -0.4895,
        "2 Gy + 160 CEM43": -22.4813,
    },
    "m1_plus_ht_recal": {
        "2 Gy + 80 CEM43": -3.5492,
        "2 Gy + 160 CEM43": -53.7022,
    },
}

MECHANISM_LABELS = {
    "baseline_v9": "baseline",
    "m1_best": "M1 best",
    "m2_p0.4_c80": "M2 p0.4/c80",
    "m2_p0.7_c120": "M2 p0.7/c120",
    "m3_m1_rt_before_ht": "M3 M1 RT->HT",
    "m3_m1_rt_after_ht": "M3 M1 HT->RT",
    "m3_m2_rt_before_ht": "M3 M2 RT->HT",
    "m1_plus_ht_recal": "M1 + HT recal",
}


@dataclass
class GroupSeries:
    name: str
    r2: float
    pred_days: List[float]
    pred_um: List[float]
    obs_um: List[float]
    terminal_pred_um: float
    terminal_obs_um: float


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _group_map_from_entries(entries: Iterable[dict]) -> Dict[str, GroupSeries]:
    groups: Dict[str, GroupSeries] = {}
    for item in entries:
        groups[item["name"]] = GroupSeries(
            name=item["name"],
            r2=float(item["r2"]),
            pred_days=[float(v) for v in item["pred_at_obs_days"]],
            pred_um=[float(v) for v in item["pred_um"]],
            obs_um=[float(v) for v in item["obs_um"]],
            terminal_pred_um=float(item["terminal_pred_um"]),
            terminal_obs_um=float(item["terminal_obs_um"]),
        )
    return groups


def _load_model_variants() -> Dict[str, Dict[str, GroupSeries]]:
    mech = _load_json(WORKSPACE_ROOT / "tmp_v9_rtht_mechanism_review_run1" / "results.json")
    mech_map = {
        item["name"]: _group_map_from_entries(item["groups"])
        for item in mech["results"]
    }

    ht_recal = _load_json(WORKSPACE_ROOT / "tmp_v10_ht_recalibration_m1" / "summary.json")
    calibration = _load_json(WORKSPACE_ROOT / "tmp_v9_calibration_planA_run1" / "summary.json")

    variants: Dict[str, Dict[str, GroupSeries]] = {
        "baseline_v9": _group_map_from_entries(calibration["baseline"]["all_groups"]),
        "no_v9_features": mech_map["no_v9_features"],
        "no_dht_clear": mech_map["no_dht_clear"],
        "no_reoxygenation": mech_map["no_reoxygenation"],
        "ht240_fit_candidate": mech_map["ht240_fit_candidate"],
        "rtht80_fit_candidate": mech_map["rtht80_fit_candidate"],
        "m1_best": _group_map_from_entries(ht_recal["baseline"]["all_groups"]),
        "m1_plus_ht_recal": _group_map_from_entries(ht_recal["best_result"]["all_groups"]),
        "ht_only_best": _group_map_from_entries(calibration["best_result"]["all_groups"]),
    }
    control_series = variants["baseline_v9"]["Control"]
    for model_key, groups in variants.items():
        if "Control" not in groups:
            groups["Control"] = control_series
    return variants


def _resample_series(raw_days: Iterable[float], raw_values: Iterable[float]) -> np.ndarray:
    x = np.array(list(raw_days), dtype=float)
    y = np.array(list(raw_values), dtype=float)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    return np.interp(np.array(OBS_DAYS, dtype=float), x, y)


def _load_observation_data() -> tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
    csv_path = WORKSPACE_ROOT / "data" / "literature" / "bruningk2019" / "extracted" / "all_points.csv"
    df = pd.read_csv(csv_path)
    raw_grouped: Dict[str, pd.DataFrame] = {}
    sampled_grouped: Dict[str, pd.DataFrame] = {}
    for display_name, raw_name in RAW_GROUP_MAP.items():
        group_df = (
            df[df["treatment_group"] == raw_name]
            .sort_values("x_day")
            .reset_index(drop=True)
        )
        raw_grouped[display_name] = group_df
        sampled_grouped[display_name] = pd.DataFrame(
            {
                "x_day": OBS_DAYS,
                "y_diameter_um": _resample_series(group_df["x_day"], group_df["y_diameter_um"]),
            }
        )
    return df, raw_grouped, sampled_grouped


def _prepare_metric_tables(
    variants: Dict[str, Dict[str, GroupSeries]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    r2_rows = []
    terminal_rows = []
    for model_key, groups in variants.items():
        for group_name in KEY_GROUPS:
            series = groups[group_name]
            r2_rows.append(
                {
                    "model": model_key,
                    "group": group_name,
                    "r2": series.r2,
                }
            )
            terminal_rows.append(
                {
                    "model": model_key,
                    "group": group_name,
                    "terminal_error_um": series.terminal_pred_um - series.terminal_obs_um,
                }
            )
    return pd.DataFrame(r2_rows), pd.DataFrame(terminal_rows)


def _draw_heatmap(ax: plt.Axes, data: pd.DataFrame, vmin: float, vmax: float, cmap: str, fmt: str) -> None:
    arr = data.to_numpy(dtype=float)
    im = ax.imshow(arr, aspect="auto", vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(data.shape[1]), data.columns, rotation=35, ha="right")
    ax.set_yticks(range(data.shape[0]), data.index)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = arr[i, j]
            if np.isnan(value):
                text = "NA"
                color = "#333333"
            else:
                text = format(value, fmt)
                color = "white" if abs(value) > (vmax - vmin) * 0.35 else "#111111"
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color=color)
    return im


def _save_main_trajectory_figure(
    variants: Dict[str, Dict[str, GroupSeries]],
    raw_grouped: Dict[str, pd.DataFrame],
    sampled_grouped: Dict[str, pd.DataFrame],
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    groups = KEY_GROUPS
    compare_models = ["baseline_v9", "m1_best", "m1_plus_ht_recal"]
    for ax, group_name in zip(axes.flat, groups):
        raw_df = raw_grouped[group_name]
        sampled_df = sampled_grouped[group_name]
        ax.scatter(
            raw_df["x_day"],
            raw_df["y_diameter_um"],
            s=26,
            color="#a0a0a0",
            alpha=0.75,
            label="digitized raw points",
        )
        ax.scatter(
            sampled_df["x_day"],
            sampled_df["y_diameter_um"],
            s=48,
            color="#111111",
            marker="D",
            label="7-point resampled obs",
        )
        for model_key in compare_models:
            series = variants[model_key][group_name]
            ax.plot(
                series.pred_days,
                series.pred_um,
                linewidth=2.3,
                color=PLOT_COLORS[model_key],
                label=PLOT_LABELS[model_key],
            )
        ax.set_title(group_name)
        ax.set_xlabel("day")
        ax.set_ylabel("diameter (um)")
        ax.grid(alpha=0.25, linewidth=0.6)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=5, frameon=False, bbox_to_anchor=(0.5, 1.03))
    out_path = OUT_DIR / "fig_main_trajectories.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_r2_heatmap(r2_df: pd.DataFrame) -> Path:
    pivot = (
        r2_df[r2_df["model"].isin(PLOT_ORDER)]
        .pivot(index="model", columns="group", values="r2")
        .loc[PLOT_ORDER, KEY_GROUPS]
        .rename(index=PLOT_LABELS)
    )
    fig, ax = plt.subplots(figsize=(11.5, 5.8), constrained_layout=True)
    im = _draw_heatmap(ax, pivot, vmin=-60.0, vmax=1.0, cmap="RdYlBu_r", fmt=".2f")
    ax.set_title("Supplementary Figure S1. R2 heatmap across model variants")
    cbar = fig.colorbar(im, ax=ax, shrink=0.92)
    cbar.set_label("R2")
    out_path = OUT_DIR / "supp_s1_r2_heatmap.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_terminal_error_chart(terminal_df: pd.DataFrame) -> Path:
    plot_df = terminal_df[terminal_df["model"].isin(PLOT_ORDER)].copy()
    plot_df["model_label"] = plot_df["model"].map(PLOT_LABELS)
    plot_df["group"] = pd.Categorical(plot_df["group"], KEY_GROUPS, ordered=True)
    plot_df["model_label"] = pd.Categorical(
        plot_df["model_label"],
        [PLOT_LABELS[k] for k in PLOT_ORDER],
        ordered=True,
    )

    fig, ax = plt.subplots(figsize=(14, 6.5), constrained_layout=True)
    width = 0.1
    x = np.arange(len(KEY_GROUPS))
    for idx, model_key in enumerate(PLOT_ORDER):
        model_label = PLOT_LABELS[model_key]
        values = (
            plot_df[plot_df["model_label"] == model_label]
            .sort_values("group")["terminal_error_um"]
            .to_numpy(dtype=float)
        )
        ax.bar(
            x + (idx - (len(PLOT_ORDER) - 1) / 2) * width,
            values,
            width=width,
            label=model_label,
            color=PLOT_COLORS[model_key],
            alpha=0.9,
        )
    ax.axhline(0.0, color="#222222", linewidth=1.0)
    ax.set_xticks(x, KEY_GROUPS, rotation=25, ha="right")
    ax.set_ylabel("terminal prediction error (um)")
    ax.set_title("Supplementary Figure S2. Terminal diameter error by model and treatment")
    ax.legend(ncols=4, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    out_path = OUT_DIR / "supp_s2_terminal_error.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_raw_vs_resampled_figure(
    raw_grouped: Dict[str, pd.DataFrame], sampled_grouped: Dict[str, pd.DataFrame]
) -> Path:
    group_names = list(RAW_GROUP_MAP.keys())
    fig, axes = plt.subplots(2, 5, figsize=(18, 8), constrained_layout=True)
    for ax, group_name in zip(axes.flat, group_names):
        raw_df = raw_grouped[group_name]
        sampled_df = sampled_grouped[group_name]
        ax.plot(raw_df["x_day"], raw_df["y_diameter_um"], color="#9aa0a6", linewidth=1.1, alpha=0.8)
        ax.scatter(raw_df["x_day"], raw_df["y_diameter_um"], color="#5f6368", s=20, alpha=0.8, label="raw")
        ax.scatter(
            sampled_df["x_day"],
            sampled_df["y_diameter_um"],
            color="#111111",
            marker="D",
            s=34,
            label="resampled",
        )
        ax.set_title(group_name)
        ax.set_xlabel("day")
        ax.set_ylabel("diameter (um)")
        ax.grid(alpha=0.22, linewidth=0.6)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=2, frameon=False, bbox_to_anchor=(0.5, 1.03))
    out_path = OUT_DIR / "supp_s3_raw_vs_resampled.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _save_mechanism_matrix() -> Path:
    matrix_df = pd.DataFrame(MECHANISM_AUDIT_R2).T.loc[list(MECHANISM_LABELS)].rename(index=MECHANISM_LABELS)
    matrix_df = matrix_df[["2 Gy + 80 CEM43", "2 Gy + 160 CEM43"]]
    fig, ax = plt.subplots(figsize=(7.5, 5.5), constrained_layout=True)
    im = _draw_heatmap(ax, matrix_df, vmin=-55.0, vmax=0.0, cmap="YlOrRd_r", fmt=".2f")
    ax.set_title("Supplementary Figure S4. Mechanism ablation matrix on RTHT-sensitive groups")
    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label("R2")
    out_path = OUT_DIR / "supp_s4_mechanism_matrix.png"
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _write_metrics_tables(r2_df: pd.DataFrame, terminal_df: pd.DataFrame) -> None:
    r2_df.to_csv(OUT_DIR / "model_group_r2.csv", index=False, encoding="utf-8-sig")
    terminal_df.to_csv(OUT_DIR / "model_group_terminal_error.csv", index=False, encoding="utf-8-sig")


def _write_report(
    figure_paths: Dict[str, Path],
    r2_df: pd.DataFrame,
    terminal_df: pd.DataFrame,
    obs_df: pd.DataFrame,
) -> Path:
    worst_r2_row = r2_df.sort_values("r2").iloc[0]
    best_r2_row = r2_df.sort_values("r2", ascending=False).iloc[0]
    worst_terminal = terminal_df.iloc[terminal_df["terminal_error_um"].abs().argmax()]
    group_counts = (
        obs_df.groupby("treatment_group")
        .size()
        .sort_index()
        .to_dict()
    )

    lines = [
        "# v9 可视化与审查报告",
        "",
        "## 输出文件",
    ]
    for label, path in figure_paths.items():
        lines.append(f"- `{label}`: `{path}`")

    lines += [
        "",
        "## 图注",
        f"- 主图 `fig_main_trajectories`：对 6 个关键处理组叠加展示原始图片抽提点、当前 7 个统一观测日重采样点，以及 `v9 baseline`、`v10 M1 best`、`v10 M1 + HT recal` 三个代表模型轨迹。它直接回答“当前偏差来自 HT-only 还是 RTHT 联合机制”。",
        f"- 补图 `supp_s1_r2_heatmap`：按“模型版本 × 处理组”展示 R² 热图，用来快速定位哪些机制或调参只是在转移误差，而不是真正提升整体一致性。",
        f"- 补图 `supp_s2_terminal_error`：展示各模型在终点直径上的预测偏差（pred - obs）。正值表示高估肿瘤残留或再增长，负值表示过度杀伤 / 过早清零。",
        f"- 补图 `supp_s3_raw_vs_resampled`：逐组对照原始抽提点与统一 7 点重采样结果，审查数据压缩是否扭曲原始时间走势。",
        f"- 补图 `supp_s4_mechanism_matrix`：汇总 `M1/M2/M3` 在两组 RTHT 敏感组上的 R²，专门检查“中剂量联合改善”与“高剂量联合解耦”是否能同时成立。",
        "",
        "## 生物学洞见",
        "- `Control` 与 `2 Gy RT only` 在多个版本下都保持高 R²，说明基础增殖和纯 RT 路径已经相对稳定，当前主偏差不在肿瘤自然生长主时标。",
        "- `HT 240 CEM43` 与 `2 Gy + 160 CEM43` 是最强冲突源。基线模型容易把高热组推向过早塌零，而一旦单独重标定 HT-only 参数，又会把联合组拉成明显过长再增长，说明问题更像“RTHT 联合动力学缺失”，而不是单纯 HT 杀伤强度不对。",
        "- `M1` 能改善 `2 Gy + 80 CEM43` 而基本不动 `RT only`，支持“即时 radiosensitization / repair inhibition”方向成立；但它无法同时修好 `HT 240` 和 `RTHT 160`，说明联合机制不能只有一个单调增强通道。",
        "- `M2` 在 `80` 与 `160` 之间制造了可观察的剂量门控，提示高热端可能存在 stress-memory / thermotolerance / protection-like 饱和效应；不过当前参数下它更像是在两端搬运误差，而不是完成解耦。",
        "- `M3` 让 `RT before HT` 与 `HT before RT` 真正产生差异，说明项目里此前最关键的“时序压缩”问题已经被技术上打开。下一轮若继续推进机制，应优先围绕事件级 repair window 和 delayed death/clearance，而不是继续只拧 4 个 HT 参数。",
        "",
        "## 数据审查摘要",
        f"- 当前数字化数据共 `{len(obs_df)}` 个点，覆盖 `{len(group_counts)}` 个处理组：`{group_counts}`。",
        "- 数据来源为截图半自动抽提，`y_sem_um` 目前为空；适合用于模型对照与机制筛查，但不应被误写成出版社原始测量表。",
        "- 当前统一观测日为 `4, 7, 11, 14, 18, 21, 25` 天，使用 `piecewise_linear_clamped` 重采样，与现行 `run_v9.py` 一致。",
        "",
        "## 关键数值提示",
        f"- 当前最差 R²: `{worst_r2_row['model']}` / `{worst_r2_row['group']}` = `{worst_r2_row['r2']:.4f}`。",
        f"- 当前最好 R²: `{best_r2_row['model']}` / `{best_r2_row['group']}` = `{best_r2_row['r2']:.4f}`。",
        f"- 最大终点偏差: `{worst_terminal['model']}` / `{worst_terminal['group']}` = `{worst_terminal['terminal_error_um']:.2f} um`。",
    ]

    report_path = OUT_DIR / "visual_review_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    variants = _load_model_variants()
    obs_df, raw_grouped, sampled_grouped = _load_observation_data()
    r2_df, terminal_df = _prepare_metric_tables(variants)
    _write_metrics_tables(r2_df, terminal_df)

    figure_paths = {
        "fig_main_trajectories": _save_main_trajectory_figure(variants, raw_grouped, sampled_grouped),
        "supp_s1_r2_heatmap": _save_r2_heatmap(r2_df),
        "supp_s2_terminal_error": _save_terminal_error_chart(terminal_df),
        "supp_s3_raw_vs_resampled": _save_raw_vs_resampled_figure(raw_grouped, sampled_grouped),
        "supp_s4_mechanism_matrix": _save_mechanism_matrix(),
    }
    report_path = _write_report(figure_paths, r2_df, terminal_df, obs_df)

    print("Generated visual review artifacts:")
    for label, path in figure_paths.items():
        print(f"  - {label}: {path}")
    print(f"  - report: {report_path}")


if __name__ == "__main__":
    main()
