"""可视化模块 - 阶段 C7"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


COLORS = {
    'Baseline': '#2C3E50',
    'Chemo_Emax': '#27AE60',
    'Chemo_LQ': '#16A085',
    'Hyperthermia': '#E67E22',
    'Combination': '#E74C3C',
}


def plot_comparison_5exp(agg_results, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    for label, agg in agg_results.items():
        steps = agg['steps']
        m = agg['mean']; s = agg['std']
        c = COLORS.get(label, '#333')

        # 癌细胞
        axes[0, 0].plot(steps, m['cancer'], '-', color=c, lw=2.5, label=label)
        axes[0, 0].fill_between(steps,
            np.array(m['cancer'])-np.array(s['cancer']),
            np.array(m['cancer'])+np.array(s['cancer']),
            color=c, alpha=0.15)

        # 总肿瘤
        total = [c+d+dc+dh for c,d,dc,dh in zip(m['cancer'], m['dormant'],
                  m['dying_chemo'], m['dying_ht'])]
        total_s = [(sc**2+sd**2+sdc**2+sdh**2)**0.5 for sc,sd,sdc,sdh in zip(
            s['cancer'], s['dormant'], s['dying_chemo'], s['dying_ht'])]
        axes[0, 1].plot(steps, total, '-', color=c, lw=2.5, label=label)
        axes[0, 1].fill_between(steps,
            np.array(total)-np.array(total_s),
            np.array(total)+np.array(total_s),
            color=c, alpha=0.15)

        # 正常细胞
        axes[1, 0].plot(steps, m['normal'], '-', color=c, lw=2.5, label=label)
        axes[1, 0].fill_between(steps,
            np.array(m['normal'])-np.array(s['normal']),
            np.array(m['normal'])+np.array(s['normal']),
            color=c, alpha=0.15)

        # O2 mmHg
        axes[1, 1].plot(steps, m['o2_mmhg_mean'], '-', color=c, lw=2.5, label=label)
        axes[1, 1].fill_between(steps,
            np.array(m['o2_mmhg_mean'])-np.array(s['o2_mmhg_mean']),
            np.array(m['o2_mmhg_mean'])+np.array(s['o2_mmhg_mean']),
            color=c, alpha=0.15)

    axes[0, 0].set(xlabel='Step', ylabel='Cancer Cell Count',
                   title='Active Cancer Cells (mean ± std, 3 seeds)')
    axes[0, 1].set(xlabel='Step', ylabel='Total Tumor Burden',
                   title='Total Tumor Burden')
    axes[1, 0].set(xlabel='Step', ylabel='Normal Cell Count',
                   title='Normal Cells')
    axes[1, 1].set(xlabel='Step', ylabel='Mean pO2 (mmHg)',
                   title='Mean Oxygen (mmHg)')
    for ax in axes.flat:
        ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    plt.suptitle('v4 Modular Model: 5-Experiment Comparison (3 seeds)',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()


def plot_sobol_bars(sobol_result, out_path, top_n=10):
    """Sobol S1 + ST 横向条形图"""
    names = sobol_result['names']
    S1 = np.array(sobol_result['S1'])
    ST = np.array(sobol_result['ST'])
    order = np.argsort(ST)[::-1][:top_n]
    n_order = [names[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(order))
    w = 0.4
    ax.barh(x - w/2, S1[order], height=w, color='#3498DB', label='S1 (一阶)')
    ax.barh(x + w/2, ST[order], height=w, color='#E74C3C', label='ST (总阶)')
    ax.set_yticks(x)
    ax.set_yticklabels(n_order)
    ax.invert_yaxis()
    ax.set_xlabel('Sobol Index')
    ax.set_title('全局敏感度: 总肿瘤负荷 (Top 10)', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()


def plot_calib_validation(calib_result, out_path):
    """校准-验证曲线"""
    best = calib_result['best_params']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].set_title(f"校准: 240 CEM43\n最优参数: α₀={best['HT_ALPHA0']:.4f}, "
                      f"β={best['HT_BETA']:.5f}, S_plateau={best['HT_PLATEAU']:.4f}",
                      fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Step'); axes[0].set_ylabel('Tumor Burden')
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title('验证: 80/40 CEM43 (用校准参数)', fontsize=11, fontweight='bold')
    for label, vals in calib_result['valid_results'].items():
        axes[1].plot(vals, '-', lw=2, label=f'{label} CEM43')
    axes[1].set_xlabel('Step'); axes[1].set_ylabel('Tumor Burden')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close()
