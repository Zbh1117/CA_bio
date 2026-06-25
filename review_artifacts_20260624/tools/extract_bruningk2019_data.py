from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class PanelConfig:
    figure: str
    panel: str
    treatment_group: str
    image_path: Path
    crop: tuple[int, int, int, int]
    x_day_range: tuple[float, float]
    y_diameter_range: tuple[float, float]
    dy_max: float
    cluster_dx: float
    axis_rect: tuple[int, int, int, int] | None = None
    exclude_rects: tuple[tuple[int, int, int, int], ...] = ()
    hough_param2: float = 10.0
    min_dist: float = 11.0
    min_radius: int = 4
    max_radius: int = 8
    black_rgb_max: int = 105
    min_black_ratio: float = 0.12


def _interp_red_curve(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    red_mask = (
        (crop[:, :, 0] > 180)
        & (crop[:, :, 1] < 140)
        & (crop[:, :, 2] < 140)
    )
    ys, xs = np.where(red_mask)
    if len(xs) == 0:
        raise RuntimeError("No red simulation curve detected")

    red_y_by_x: dict[int, float] = {}
    for x in np.unique(xs):
        red_y_by_x[int(x)] = float(np.median(ys[xs == x]))
    red_x = np.array(sorted(red_y_by_x), dtype=float)
    red_y = np.array([red_y_by_x[int(x)] for x in red_x], dtype=float)
    return red_x, red_y


def _interp_red_y(red_x: np.ndarray, red_y: np.ndarray, x: float) -> float:
    if x <= red_x[0]:
        return float(red_y[0])
    if x >= red_x[-1]:
        return float(red_y[-1])
    return float(np.interp(x, red_x, red_y))


def _axis_rect(cfg: PanelConfig, crop_shape: tuple[int, int, int]) -> tuple[int, int, int, int]:
    if cfg.axis_rect is not None:
        return cfg.axis_rect
    height, width = crop_shape[:2]
    return (0, 0, width - 1, height - 1)


def _is_in_excluded_rect(cfg: PanelConfig, x_px: float, y_px: float) -> bool:
    for x0, y0, x1, y1 in cfg.exclude_rects:
        if x0 <= x_px <= x1 and y0 <= y_px <= y1:
            return True
    return False


def _circle_black_ratio(
    crop: np.ndarray,
    x_px: float,
    y_px: float,
    radius: float,
    black_rgb_max: int,
) -> float:
    r = max(3.0, radius * 0.85)
    x0 = max(0, int(np.floor(x_px - r)))
    x1 = min(crop.shape[1], int(np.ceil(x_px + r + 1)))
    y0 = max(0, int(np.floor(y_px - r)))
    y1 = min(crop.shape[0], int(np.ceil(y_px + r + 1)))
    region = crop[y0:y1, x0:x1]
    if region.size == 0:
        return 0.0

    yy, xx = np.mgrid[y0:y1, x0:x1]
    disk = ((xx - x_px) ** 2 + (yy - y_px) ** 2) <= (r ** 2)
    if not np.any(disk):
        return 0.0

    black_mask = np.all(region <= black_rgb_max, axis=2)
    return float(np.mean(black_mask[disk]))


def extract_panel_points(cfg: PanelConfig) -> list[dict]:
    img = np.array(Image.open(cfg.image_path).convert("RGB"))
    x0, y0, x1, y1 = cfg.crop
    crop = img[y0:y1, x0:x1]
    red_x, red_y = _interp_red_curve(crop)
    axis_x0, axis_y0, axis_x1, axis_y1 = _axis_rect(cfg, crop.shape)

    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=cfg.min_dist,
        param1=80,
        param2=cfg.hough_param2,
        minRadius=cfg.min_radius,
        maxRadius=cfg.max_radius,
    )

    candidates: list[tuple[float, float, float, float, float]] = []
    if circles is not None:
        for circle in circles[0]:
            x_px, y_px, radius = map(float, circle)
            if (
                x_px < 8
                or x_px > crop.shape[1] - 8
                or y_px < 8
                or y_px > crop.shape[0] - 8
            ):
                continue
            if not (axis_x0 <= x_px <= axis_x1 and axis_y0 <= y_px <= axis_y1):
                continue
            if _is_in_excluded_rect(cfg, x_px, y_px):
                continue
            dy = abs(y_px - _interp_red_y(red_x, red_y, x_px))
            black_ratio = _circle_black_ratio(crop, x_px, y_px, radius, cfg.black_rgb_max)
            if dy < cfg.dy_max and black_ratio >= cfg.min_black_ratio:
                candidates.append((x_px, y_px, radius, dy, black_ratio))

    candidates.sort(key=lambda item: item[0])
    clusters: list[list[tuple[float, float, float, float, float]]] = []
    for item in candidates:
        if not clusters or (item[0] - clusters[-1][-1][0]) > cfg.cluster_dx:
            clusters.append([item])
        else:
            clusters[-1].append(item)

    selected = [
        sorted(cluster, key=lambda item: (-item[4], item[3], -item[2]))[0]
        for cluster in clusters
    ]

    axis_width = max(1, axis_x1 - axis_x0)
    axis_height = max(1, axis_y1 - axis_y0)
    x_min, x_max = cfg.x_day_range
    y_min, y_max = cfg.y_diameter_range

    rows: list[dict] = []
    for idx, (x_px, y_px, radius, dy, black_ratio) in enumerate(selected, start=1):
        x_day = x_min + ((x_px - axis_x0) / axis_width) * (x_max - x_min)
        y_diameter = y_max - ((y_px - axis_y0) / axis_height) * (y_max - y_min)
        rows.append(
            {
                "paper_id": "bruningk2019",
                "figure": cfg.figure,
                "panel": cfg.panel,
                "treatment_group": cfg.treatment_group,
                "point_index": idx,
                "x_day": round(x_day, 3),
                "y_diameter_um": round(y_diameter, 3),
                "y_sem_um": "",
                "source_type": "semi_auto_digitized_from_png",
                "extraction_method": "opencv_houghcircles_black_marker_prioritized",
                "image_file": str(cfg.image_path),
                "pixel_x": round(x_px, 2),
                "pixel_y": round(y_px, 2),
                "pixel_radius": round(radius, 2),
                "red_curve_distance_px": round(dy, 2),
                "black_ratio": round(black_ratio, 3),
                "notes": "Preliminary extraction from screenshot; review before quantitative publication use.",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "paper_id",
        "figure",
        "panel",
        "treatment_group",
        "point_index",
        "x_day",
        "y_diameter_um",
        "y_sem_um",
        "source_type",
        "extraction_method",
        "image_file",
        "pixel_x",
        "pixel_y",
        "pixel_radius",
        "red_curve_distance_px",
        "black_ratio",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_debug_overlay(path: Path, cfg: PanelConfig, rows: list[dict]) -> None:
    img = Image.open(cfg.image_path).convert("RGB").crop(cfg.crop)
    draw = ImageDraw.Draw(img)
    axis_x0, axis_y0, axis_x1, axis_y1 = _axis_rect(cfg, np.array(img).shape)
    draw.rectangle((axis_x0, axis_y0, axis_x1, axis_y1), outline=(0, 180, 255), width=1)
    for row in rows:
        x = float(row["pixel_x"])
        y = float(row["pixel_y"])
        idx = row["point_index"]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=(0, 255, 255), width=2)
        draw.text((x + 6, y - 8), str(idx), fill=(0, 120, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "data" / "literature" / "bruningk2019"
    extracted_dir = root / "extracted"
    review_dir = root / "review_overlays"

    fig5 = root / "source_fig5A.png"
    fig6 = root / "source_fig6.png"
    if not fig5.exists() or not fig6.exists():
        raise FileNotFoundError(
            "Expected source_fig5A.png and source_fig6.png under data/literature/bruningk2019/"
        )

    configs = [
        PanelConfig(
            figure="fig5",
            panel="A",
            treatment_group="Control",
            image_path=fig5,
            crop=(35, 15, 340, 262),
            x_day_range=(4.0, 25.0),
            y_diameter_range=(200.0, 800.0),
            dy_max=28.0,
            cluster_dx=9.0,
            axis_rect=None,
            hough_param2=10.0,
            min_dist=10.0,
            min_radius=4,
            max_radius=8,
            black_rgb_max=120,
            min_black_ratio=0.12,
        ),
        PanelConfig(
            "fig6",
            "top",
            "10 Gy",
            fig6,
            (85, 38, 446, 372),
            (4.0, 25.0),
            (100.0, 800.0),
            32.0,
            9.0,
            hough_param2=9.0,
            min_dist=9.0,
            min_radius=3,
            max_radius=8,
            black_rgb_max=105,
            min_black_ratio=0.12,
        ),
        PanelConfig(
            "fig6",
            "top",
            "5 Gy",
            fig6,
            (456, 38, 821, 372),
            (4.0, 25.0),
            (100.0, 800.0),
            40.0,
            6.0,
            hough_param2=9.0,
            min_dist=9.0,
            min_radius=3,
            max_radius=8,
            black_rgb_max=105,
            min_black_ratio=0.12,
        ),
        PanelConfig(
            "fig6",
            "top",
            "2 Gy",
            fig6,
            (835, 38, 1199, 372),
            (4.0, 25.0),
            (100.0, 800.0),
            36.0,
            8.0,
            hough_param2=9.0,
            min_dist=9.0,
            min_radius=3,
            max_radius=8,
            black_rgb_max=105,
            min_black_ratio=0.12,
        ),
        PanelConfig(
            "fig6",
            "middle",
            "240 CEM43",
            fig6,
            (85, 414, 446, 755),
            (4.0, 25.0),
            (100.0, 800.0),
            65.0,
            7.0,
            exclude_rects=((145, 0, 310, 45),),
            hough_param2=9.0,
            min_dist=9.0,
            min_radius=3,
            max_radius=8,
            black_rgb_max=105,
            min_black_ratio=0.12,
        ),
        PanelConfig(
            "fig6",
            "middle",
            "80 CEM43",
            fig6,
            (456, 414, 821, 755),
            (4.0, 25.0),
            (100.0, 800.0),
            72.0,
            7.0,
            hough_param2=9.0,
            min_dist=9.0,
            min_radius=3,
            max_radius=8,
            black_rgb_max=105,
            min_black_ratio=0.12,
        ),
        PanelConfig(
            "fig6",
            "middle",
            "40 CEM43",
            fig6,
            (835, 414, 1199, 755),
            (4.0, 25.0),
            (100.0, 800.0),
            62.0,
            7.0,
            hough_param2=9.0,
            min_dist=9.0,
            min_radius=3,
            max_radius=8,
            black_rgb_max=105,
            min_black_ratio=0.12,
        ),
        PanelConfig(
            "fig6",
            "bottom",
            "2 Gy + 160 CEM43",
            fig6,
            (85, 792, 446, 1126),
            (4.0, 25.0),
            (100.0, 800.0),
            34.0,
            7.0,
            exclude_rects=((145, 0, 310, 45),),
            hough_param2=9.0,
            min_dist=9.0,
            min_radius=3,
            max_radius=8,
            black_rgb_max=105,
            min_black_ratio=0.12,
        ),
        PanelConfig(
            "fig6",
            "bottom",
            "2 Gy + 80 CEM43",
            fig6,
            (456, 792, 821, 1126),
            (4.0, 25.0),
            (100.0, 800.0),
            72.0,
            7.0,
            hough_param2=9.0,
            min_dist=9.0,
            min_radius=3,
            max_radius=8,
            black_rgb_max=105,
            min_black_ratio=0.12,
        ),
        PanelConfig(
            "fig6",
            "bottom",
            "2 Gy + 40 CEM43",
            fig6,
            (835, 792, 1199, 1126),
            (4.0, 25.0),
            (100.0, 800.0),
            62.0,
            7.0,
            hough_param2=9.0,
            min_dist=9.0,
            min_radius=3,
            max_radius=8,
            black_rgb_max=105,
            min_black_ratio=0.12,
        ),
    ]

    grouped: dict[str, list[dict]] = {
        "fig5_untreated_growth.csv": [],
        "fig6_top.csv": [],
        "fig6_middle.csv": [],
        "fig6_bottom.csv": [],
        "all_points.csv": [],
    }
    summary: dict[str, dict] = {}

    for cfg in configs:
        rows = extract_panel_points(cfg)
        summary[f"{cfg.figure}_{cfg.treatment_group}"] = {
            "points": len(rows),
            "image_file": str(cfg.image_path),
            "panel": cfg.panel,
        }
        safe_name = cfg.treatment_group.replace(" ", "_").replace("+", "plus")
        write_debug_overlay(review_dir / f"{cfg.figure}_{cfg.panel}_{safe_name}.png", cfg, rows)
        if cfg.figure == "fig5":
            grouped["fig5_untreated_growth.csv"].extend(rows)
        elif cfg.panel == "top":
            grouped["fig6_top.csv"].extend(rows)
        elif cfg.panel == "middle":
            grouped["fig6_middle.csv"].extend(rows)
        elif cfg.panel == "bottom":
            grouped["fig6_bottom.csv"].extend(rows)
        grouped["all_points.csv"].extend(rows)

    for filename, rows in grouped.items():
        write_csv(extracted_dir / filename, rows)

    metadata = {
        "paper_id": "bruningk2019",
        "title": "A cellular automaton model for spheroid response to radiation and hyperthermia treatments",
        "doi": "10.1038/s41598-019-54117-x",
        "source_images": [str(fig5), str(fig6)],
        "data_status": "preliminary_semiautomatic_digitization_from_screenshots",
        "notes": [
            "Values were extracted from screenshots provided by the user, not directly from publisher source data.",
            "Source screenshots were copied into this workspace under ASCII file names to avoid Windows path encoding issues.",
            "Black experimental markers are prioritized over the red simulation line, but manual review is still recommended.",
            "y_sem_um is intentionally left blank in this first pass.",
            "Review recommended before publication or final benchmarking.",
        ],
        "summary": summary,
    }
    root.mkdir(parents=True, exist_ok=True)
    with (root / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
