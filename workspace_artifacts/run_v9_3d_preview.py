from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.ndimage import distance_transform_edt
from skimage import measure


BIOAI_ROOT = Path(r"E:\桌面2.0\bioai\v9_code_bundle\v9_code_bundle")
OUT_DIR = Path(__file__).resolve().parent / "v9_3d_preview_out"
TIME_POINTS = [24, 56, 87]


def reconfigure_stdio():
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def load_run_v9():
    script_path = BIOAI_ROOT / "scripts" / "run_v9.py"
    if str(BIOAI_ROOT) not in sys.path:
        sys.path.insert(0, str(BIOAI_ROOT))
    spec = importlib.util.spec_from_file_location("run_v9", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render_preview(rv9, snapshots, groups, time_points, grid_size, out_png):
    from tumor_ca.viz.vol_render import PAPER_CMAP

    def volume_render_celltype_fixed(ax, grid, ct, color, n_layers=6, alpha_inner=0.4,
                                     alpha_outer=0.05, downsample_max=2000):
        solid = (grid == ct).astype(np.float32)
        if solid.sum() < 50:
            return
        dist = distance_transform_edt(solid)
        d_max = float(dist.max())
        if d_max < 0.5:
            return

        max_level = max(d_max - 1e-3, 0.5)
        levels = np.linspace(0.5, max_level, n_layers)
        for level in levels:
            try:
                verts, faces, _, _ = measure.marching_cubes(dist, level=level)
            except (ValueError, RuntimeError):
                continue
            if len(verts) < 4 or len(faces) < 4:
                continue
            if len(verts) > downsample_max:
                step = max(1, len(verts) // downsample_max)
                keep_idx = np.arange(0, len(verts), step)
                verts_sub = verts[keep_idx]
                remap = -np.ones(len(verts), dtype=int)
                remap[keep_idx] = np.arange(len(keep_idx))
                new_faces = remap[faces]
                valid = np.all(new_faces >= 0, axis=1)
                faces_sub = new_faces[valid]
            else:
                verts_sub = verts
                faces_sub = faces
            if len(verts_sub) < 4 or len(faces_sub) < 4:
                continue
            alpha = alpha_outer + (alpha_inner - alpha_outer) * (level / d_max)
            mesh = Poly3DCollection(verts_sub[faces_sub], alpha=alpha, linewidths=0)
            mesh.set_facecolor(color)
            mesh.set_edgecolor(color)
            ax.add_collection3d(mesh)

    fig = plt.figure(figsize=(18, 20))
    n_groups = len(groups)
    n_t = len(time_points)
    gs = int(snapshots[groups[0][0]]["grids"][0].shape[0])
    for i, (name, _) in enumerate(groups):
        for j, t in enumerate(time_points):
            ax = fig.add_subplot(n_groups, n_t, i * n_t + j + 1, projection="3d")
            grid = snapshots[name]["grids"][j]
            volume_render_celltype_fixed(ax, grid, 2, PAPER_CMAP[2], n_layers=6, alpha_inner=0.78, alpha_outer=0.10)
            volume_render_celltype_fixed(ax, grid, 3, PAPER_CMAP[3], n_layers=4, alpha_inner=0.48, alpha_outer=0.06)
            volume_render_celltype_fixed(ax, grid, 7, PAPER_CMAP[7], n_layers=4, alpha_inner=0.42, alpha_outer=0.06)
            ax.set_xlim(0, gs)
            ax.set_ylim(0, gs)
            ax.set_zlim(0, gs)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=20, azim=45)
            if j == 0:
                ax.set_ylabel(name, fontsize=11, fontweight="bold")
            if i == 0:
                ax.set_title(f"t={t} step (day {t * rv9.DAYS_PER_STEP + rv9.SIM_T0_DAY:.1f})",
                             fontsize=11, fontweight="bold")
    plt.suptitle(
        f"v9 3D preview ({grid_size}^3 grid)\nCancer(red) + Dormant(yellow) + DYING_HT(orange)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_one(grid_size: int):
    rv9 = load_run_v9()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rv9.OUT = str(OUT_DIR)
    t0 = time.time()
    snapshots, groups, time_points = rv9.step3_large_3d_grid(grid_size=grid_size)
    np.savez_compressed(
        OUT_DIR / f"v9_preview_{grid_size}cubed_snapshots.npz",
        snapshots=snapshots,
        groups=np.array(groups, dtype=object),
        time_points=np.array(time_points, dtype=int),
    )
    out_png = OUT_DIR / f"v9_preview_{grid_size}cubed_3d_snapshots.png"
    render_preview(rv9, snapshots, groups, time_points, grid_size, out_png)

    summary = {}
    for name, _ in groups:
        grid = snapshots[name]["grids"][-1]
        coords = np.argwhere((grid == 2) | (grid == 3) | (grid == 7))
        diameter_um = 0.0 if len(coords) < 5 else float(np.linalg.norm(coords - coords.mean(0), axis=1).max() * 2 * 12.0)
        summary[name] = {
            "final_cancer": int(np.sum(grid == 2)),
            "final_dht": int(np.sum(grid == 7)),
            "final_diameter_um": diameter_um,
        }

    payload = {
        "grid_size": grid_size,
        "runtime_s": time.time() - t0,
        "figure": str(out_png),
        "summary": summary,
    }
    (OUT_DIR / f"v9_preview_{grid_size}cubed_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def rerender_from_snapshots(grid_size: int):
    rv9 = load_run_v9()
    npz_path = OUT_DIR / f"v9_preview_{grid_size}cubed_snapshots.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Snapshot file not found: {npz_path}")
    z = np.load(npz_path, allow_pickle=True)
    snapshots = z["snapshots"].item()
    groups = [tuple(item) for item in z["groups"].tolist()]
    time_points = z["time_points"].tolist()
    out_png = OUT_DIR / f"v9_preview_{grid_size}cubed_3d_snapshots.png"
    render_preview(rv9, snapshots, groups, time_points, grid_size, out_png)
    summary_path = OUT_DIR / f"v9_preview_{grid_size}cubed_summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "grid_size": grid_size,
        "figure": str(out_png),
        "summary": {},
    }


def main():
    reconfigure_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid-sizes", type=int, nargs="+", default=[50, 80],
                    help="3D preview grid sizes to run, e.g. --grid-sizes 80")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip a grid size if its summary JSON already exists")
    ap.add_argument("--rerender-only", action="store_true",
                    help="Reuse saved snapshots and only regenerate PNGs")
    args = ap.parse_args()
    results = []
    for grid_size in args.grid_sizes:
        summary_path = OUT_DIR / f"v9_preview_{grid_size}cubed_summary.json"
        if args.rerender_only:
            results.append(rerender_from_snapshots(grid_size))
            continue
        if args.skip_existing and summary_path.exists():
            results.append(json.loads(summary_path.read_text(encoding="utf-8")))
            continue
        results.append(run_one(grid_size))
    (OUT_DIR / "v9_preview_index.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
