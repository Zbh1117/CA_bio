from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path(r"E:\桌面2.0\裁剪工具\v9_3d_preview_out")

CELL_COLORS = {
    0: np.array([0.98, 0.98, 0.98]),  # EMPTY
    2: np.array([0.90, 0.30, 0.24]),  # CANCER
    3: np.array([0.96, 0.84, 0.26]),  # DORMANT
    7: np.array([1.00, 0.55, 0.00]),  # DYING_HT
}

SCATTER_STYLE = {
    2: {"color": "#E64B35", "label": "Cancer", "size": 5, "alpha": 0.55},
    3: {"color": "#FFD92F", "label": "Dormant", "size": 5, "alpha": 0.40},
    7: {"color": "#FF7F00", "label": "DYING_HT", "size": 5, "alpha": 0.35},
}


def load_snapshot_bundle(grid_size: int):
    npz_path = OUT_DIR / f"v9_preview_{grid_size}cubed_snapshots.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {npz_path}")
    z = np.load(npz_path, allow_pickle=True)
    return z["snapshots"].item(), [tuple(x) for x in z["groups"].tolist()], z["time_points"].tolist()


def occupied_mask(grid: np.ndarray) -> np.ndarray:
    return (grid == 2) | (grid == 3) | (grid == 7)


def centroid_slice_index(grid: np.ndarray, axis: int = 0) -> int:
    coords = np.argwhere(occupied_mask(grid))
    if len(coords) == 0:
        return grid.shape[axis] // 2
    return int(np.clip(np.round(coords[:, axis].mean()), 0, grid.shape[axis] - 1))


def categorical_slice_rgb(grid: np.ndarray, axis: int = 0, index: int | None = None) -> np.ndarray:
    if index is None:
        index = centroid_slice_index(grid, axis=axis)
    if axis == 0:
        sl = grid[index, :, :]
    elif axis == 1:
        sl = grid[:, index, :]
    else:
        sl = grid[:, :, index]
    rgb = np.zeros(sl.shape + (3,), dtype=float)
    rgb[:] = CELL_COLORS[0]
    for ct in (7, 3, 2):
        rgb[sl == ct] = CELL_COLORS[ct]
    return rgb


def render_slice_preview(grid_size: int):
    snapshots, groups, time_points = load_snapshot_bundle(grid_size)
    t0 = time.time()
    fig, axes = plt.subplots(len(groups), len(time_points), figsize=(12, 15))
    if len(groups) == 1:
        axes = np.array([axes])
    for i, (name, _) in enumerate(groups):
        for j, step in enumerate(time_points):
            ax = axes[i, j]
            grid = snapshots[name]["grids"][j]
            rgb = categorical_slice_rgb(grid, axis=0)
            ax.imshow(rgb, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                day = 3.0 + step * 0.25
                ax.set_title(f"t={step} step (day {day:.1f})", fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(name, fontsize=11, fontweight="bold")
    plt.suptitle(
        f"v9 2D central-slice preview ({grid_size}^3 grid)\nCancer(red) + Dormant(yellow) + DYING_HT(orange)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    out_png = OUT_DIR / f"v9_preview_{grid_size}cubed_2d_slices.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {"mode": "2d_slices", "grid_size": grid_size, "figure": str(out_png), "render_s": time.time() - t0}


def subsample_coords(coords: np.ndarray, max_points: int, seed: int = 42) -> np.ndarray:
    if len(coords) <= max_points:
        return coords
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(coords), size=max_points, replace=False)
    return coords[idx]


def render_scatter_preview(grid_size: int, max_points_per_type: int = 6000):
    snapshots, groups, time_points = load_snapshot_bundle(grid_size)
    t0 = time.time()
    fig = plt.figure(figsize=(16, 20))
    for i, (name, _) in enumerate(groups):
        for j, step in enumerate(time_points):
            ax = fig.add_subplot(len(groups), len(time_points), i * len(time_points) + j + 1, projection="3d")
            grid = snapshots[name]["grids"][j]
            for ct in (2, 3, 7):
                coords = np.argwhere(grid == ct)
                coords = subsample_coords(coords, max_points_per_type, seed=42 + ct + j)
                if len(coords) == 0:
                    continue
                style = SCATTER_STYLE[ct]
                ax.scatter(coords[:, 2], coords[:, 1], coords[:, 0], s=style["size"], c=style["color"], alpha=style["alpha"], linewidths=0)
            gs = grid.shape[0]
            ax.set_xlim(0, gs)
            ax.set_ylim(0, gs)
            ax.set_zlim(0, gs)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=18, azim=42)
            if i == 0:
                day = 3.0 + step * 0.25
                ax.set_title(f"t={step} step (day {day:.1f})", fontsize=11, fontweight="bold")
            if j == 0:
                ax.set_ylabel(name, fontsize=11, fontweight="bold")
    plt.suptitle(
        f"v9 3D point-lattice preview ({grid_size}^3 grid)\nSubsampled scatter of Cancer / Dormant / DYING_HT",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    out_png = OUT_DIR / f"v9_preview_{grid_size}cubed_3d_points.png"
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {"mode": "3d_points", "grid_size": grid_size, "figure": str(out_png), "render_s": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-size", type=int, default=50)
    ap.add_argument("--modes", nargs="+", default=["2d", "points"], choices=["2d", "points"])
    args = ap.parse_args()

    results = []
    if "2d" in args.modes:
        results.append(render_slice_preview(args.grid_size))
    if "points" in args.modes:
        results.append(render_scatter_preview(args.grid_size))

    summary_path = OUT_DIR / f"v9_preview_{args.grid_size}cubed_alt_preview_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
