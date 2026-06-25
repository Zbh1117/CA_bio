"""阶段 F 可视化模块 (VIZ-1/2/3):
- VIZ-1 体积渲染 (实心球体感)
- VIZ-2 O2 场等值面 (marching_cubes)
- VIZ-3 多模态切片 RGB 融合 (Cancer+O2+Chemo)
"""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure
from scipy.ndimage import distance_transform_edt, gaussian_filter
from ..core.enums import CellType

# 8 色配色 (ColorBrewer Set1 + 灰)
PAPER_CMAP = {
    0: '#FFFFFF',  # EMPTY
    1: '#66C2A5',  # NORMAL
    2: '#E64B35',  # CANCER (红)
    3: '#FFD92F',  # DORMANT (黄)
    4: '#888888',  # DEAD (灰)
    5: '#984EA3',  # VESSEL (紫)
    6: '#4DAF4A',  # DYING_CHEMO (浅绿)
    7: '#FF7F00',  # DYING_HT (橙)
}


# ============== VIZ-1: 体积渲染 ==============

def volume_render_celltype(ax, grid, ct, color, n_layers=8, alpha_inner=0.4, alpha_outer=0.05,
                           downsample_max=2000):
    """对 CellType ct 做 alpha 体积渲染 (内实外虚)

    用 marching_cubes 提取不同等值面, 内层高 alpha, 外层低 alpha, 形成实心球体感
    """
    solid = (grid == ct).astype(np.float32)
    if solid.sum() < 50:
        return
    # 距离变换: 内部距离
    dist = distance_transform_edt(solid)
    d_max = dist.max()
    if d_max < 0.5:
        return

    for level in np.linspace(d_max / n_layers, d_max, n_layers):
        try:
            verts, faces, _, _ = measure.marching_cubes(solid, level=level)
        except (ValueError, RuntimeError):
            continue
        if len(verts) < 4:
            continue
        # 降采样面以加速 (安全: 用 step 抽点, 同步重映射 face index)
        if len(verts) > downsample_max:
            step = max(1, len(verts) // downsample_max)
            keep_idx = np.arange(0, len(verts), step)
            verts_sub = verts[keep_idx]
            # 重新映射 face 索引: -1 表示被丢弃的顶点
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
        # alpha 随 level 衰减
        alpha = alpha_outer + (alpha_inner - alpha_outer) * (level / d_max)
        # 构造面
        mesh = Poly3DCollection(verts_sub[faces_sub], alpha=alpha, linewidths=0)
        mesh.set_facecolor(color)
        mesh.set_edgecolor(color)
        ax.add_collection3d(mesh)


# ============== VIZ-2: O2 场等值面 ==============

def render_o2_isosurface(ax, o2_field, levels=(0.3, 0.6, 0.9), cmap='viridis',
                          downsample_max=3000):
    """对 O2 场做等值面渲染

    levels: 多个等值面水平 (归一化 0-1)
    cmap: matplotlib colormap 名称
    """
    o2_smooth = gaussian_filter(o2_field, sigma=0.5)
    cmap_obj = plt.get_cmap(cmap)
    for i, level in enumerate(levels):
        try:
            verts, faces, _, _ = measure.marching_cubes(o2_smooth, level=level)
        except (ValueError, RuntimeError):
            continue
        if len(verts) < 4 or len(faces) < 4:
            continue
        if len(verts) > downsample_max:
            step = max(1, len(verts) // downsample_max)
            keep_idx = np.arange(0, len(verts), step)
            n_total = max(keep_idx[-1] + 1, faces.max() + 1)
            verts = verts[keep_idx]
            remap = -np.ones(n_total, dtype=int)
            remap[keep_idx] = np.arange(len(keep_idx))
            new_faces = remap[faces]
            valid = np.all(new_faces >= 0, axis=1)
            faces = new_faces[valid] if len(faces) > 0 else faces
        if len(faces) < 4:
            continue
        color = cmap_obj(level)
        alpha = 0.3 - i * 0.08
        mesh = Poly3DCollection(verts[faces], alpha=alpha, linewidths=0)
        mesh.set_facecolor(color)
        mesh.set_edgecolor(color)
        ax.add_collection3d(mesh)


# ============== VIZ-3: 多模态切片 RGB 融合 ==============

def render_multimodal_slice(ax, grid, o2_field, chemo_field=None, slice_axis=2,
                            slice_idx=None):
    """多模态切片 RGB 融合

    R 通道: Cancer (0/1 mask)
    G 通道: O2 场 (归一化 0-1)
    B 通道: Chemo 浓度 (归一化, 若有)
    """
    if slice_idx is None:
        slice_idx = grid.shape[slice_axis] // 2

    # 取切片
    if slice_axis == 0:
        g_slice = grid[slice_idx, :, :]
        o2_slice = o2_field[slice_idx, :, :]
        chemo_slice = chemo_field[slice_idx, :, :] if chemo_field is not None else None
    elif slice_axis == 1:
        g_slice = grid[:, slice_idx, :]
        o2_slice = o2_field[:, slice_idx, :]
        chemo_slice = chemo_field[:, slice_idx, :] if chemo_field is not None else None
    else:
        g_slice = grid[:, :, slice_idx]
        o2_slice = o2_field[:, :, slice_idx]
        chemo_slice = chemo_field[:, :, slice_idx] if chemo_field is not None else None

    # R: cancer
    r = ((g_slice == CellType.CANCER) | (g_slice == CellType.DORMANT)).astype(float)
    # G: O2 (归一化)
    g = np.clip(o2_slice, 0, 1)
    # B: chemo
    if chemo_slice is not None:
        b = np.clip(chemo_slice / max(chemo_slice.max(), 1e-6), 0, 1)
    else:
        b = np.zeros_like(r)

    rgb = np.stack([r, g, b], axis=-1)
    ax.imshow(rgb, interpolation='nearest', aspect='equal')
    ax.set_xticks([])
    ax.set_yticks([])
