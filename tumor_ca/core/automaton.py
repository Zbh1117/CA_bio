"""鏍稿績 CA 寮曟搸: 2D/3D 缁熶竴鎺ュ彛 (闃舵 C1 瀹炴柦)"""
import numpy as np
import os, json
from scipy.ndimage import (
    convolve, gaussian_filter, maximum_filter, minimum_filter, label
)
from .constants import Constants
from .params import Params
from .enums import CellType, CellPhase, NEIGHBORS_2D, NEIGHBORS_3D
from ..modules import oxygen as ox_mod
from ..modules import chemo as chemo_mod
from ..modules import hyperthermia as ht_mod
from ..modules import vasculature as vasc_mod
from ..modules import cell_cycle as cycle_mod


class TumorCA:
    """2D/3D 缁熶竴 CA 寮曟搸 - 閫氳繃 GRID_DIM 鍒囨崲"""
    def __init__(self, params=None, constants=None, seed=42, step_hours=None):
        self.p = params or Params()
        self.p.validate()
        if constants is not None:
            self.c = constants
        elif step_hours is not None:
            self.c = Constants()
            self.c.STEP_HOURS = step_hours
        else:
            self.c = Constants()
        if self.c.STEP_HOURS <= 0:
            raise ValueError(f"step_hours must be > 0, got {self.c.STEP_HOURS!r}")
        self.dim = self.p.GRID_DIM
        self.S = self.p.GRID_SIZE
        np.random.seed(seed)

        if self.dim not in (2, 3):
            raise ValueError(f"GRID_DIM must be 2 or 3, got {self.dim}")

        # 缃戞牸褰㈢姸
        shape = (self.S,) * self.dim
        self.grid = np.full(shape, CellType.EMPTY, dtype=np.int8)
        self.dormant_counter = np.zeros(shape, dtype=np.int16)
        self.cell_phase = np.full(shape, CellPhase.G0, dtype=np.int8)
        self.cell_timer = np.zeros(shape, dtype=np.int16)
        self.ht_death_timer = np.zeros(shape, dtype=np.int16)

        self.vegf = np.zeros(shape)
        self.chemo = np.zeros(shape)
        self.o2 = np.zeros(shape)
        self.temperature = np.full(shape, self.p.HT_AMBIENT, dtype=float)
        self.cem43 = np.zeros(shape)
        self.cem43_avg = 0.0

        # v8 RT 鐘舵€?(run() 鍜屽閮ㄥ惊鐜兘闇€瑕?
        self.dying_rt_mask = np.zeros(shape, dtype=bool)
        self.hours_since_rt = 0.0
        self.hours_since_ht = 0.0
        self.recent_ht_effect = 0.0
        self.ht_synergy_memory = 0.0
        self.ht_stress_memory = 0.0

        # 寤惰繜姝ユ暟
        self.ht_delay_mean_steps = max(1, int(round(
            self.p.HT_DEATH_DELAY_HOURS_MEAN / self.c.STEP_HOURS)))
        self.ht_delay_std_steps = max(1, int(round(
            self.p.HT_DEATH_DELAY_HOURS_STD / self.c.STEP_HOURS)))

        self.history = []

        self._init_vasculature()
        self._init_tumor()
        self._init_normal()
        cycle_mod.init_cell_cycle(self.cell_timer, self.cell_phase, self.grid, self.p)
        self.o2 = ox_mod.solve_oxygen(self.grid, self.o2, self.p)

    # ============= 鍒濆鍖?=============

    def _random_mask(self, prob):
        return np.random.random(self.grid.shape) < prob

    def _init_vasculature(self):
        n = int(self.grid.size * self.p.VESSEL_DENSITY)
        idx = np.random.choice(self.grid.size, n, replace=False)
        self.grid.flat[idx] = CellType.VESSEL

    def _init_tumor(self):
        c = self.S // 2
        r = self.p.INIT_TUMOR_RADIUS
        if self.dim == 2:
            Y, X = np.ogrid[:self.S, :self.S]
            mask = (X - c)**2 + (Y - c)**2 <= r * r
        else:  # 3D 球体
            Z, Y, X = np.ogrid[:self.S, :self.S, :self.S]
            mask = (X - c)**2 + (Y - c)**2 + (Z - c)**2 <= r * r
        empty_mask = mask & (self.grid == CellType.EMPTY)
        self.grid[empty_mask] = CellType.CANCER

    def _init_normal(self):
        empty = (self.grid == CellType.EMPTY)
        if self.p.INIT_NORMAL_FRAC <= 0:
            return
        fill = self._random_mask(self.p.INIT_NORMAL_FRAC)
        self.grid[empty & fill] = CellType.NORMAL

    # ============= 閭诲煙璁℃暟 (鍚戦噺鍖? 缁村害鏃犲叧) =============

    def _count_neighbors_fast(self):
        """Count local neighbors with zero-padded boundaries (no periodic wraparound)."""
        if self.dim == 2:
            kernel = np.ones((3, 3), dtype=np.int8)
            kernel[1, 1] = 0
        else:
            kernel = np.ones((3, 3, 3), dtype=np.int8)
            kernel[1, 1, 1] = 0

        normal_mask = (self.grid == CellType.NORMAL).astype(np.int16)
        cancer_mask = ((self.grid == CellType.CANCER) | (self.grid == CellType.DORMANT)).astype(np.int16)
        n = convolve(normal_mask, kernel, mode='constant', cval=0)
        c = convolve(cancer_mask, kernel, mode='constant', cval=0)
        return n, c

    # ============= 缁嗚優鏇存柊 =============

    def _reset_rtht_mechanism_state(self):
        self.hours_since_ht = 0.0
        self.recent_ht_effect = 0.0
        self.ht_synergy_memory = 0.0
        self.ht_stress_memory = 0.0

    def _decay_rtht_mechanism_state(self):
        dt_hours = float(self.c.STEP_HOURS)
        if self.p.RTHT_SYNERGY_DECAY_HOURS > 0:
            decay = np.exp(-dt_hours / self.p.RTHT_SYNERGY_DECAY_HOURS)
            self.recent_ht_effect *= decay
            self.ht_synergy_memory *= decay
        if self.p.HT_STRESS_DECAY_HOURS > 0:
            decay = np.exp(-dt_hours / self.p.HT_STRESS_DECAY_HOURS)
            self.ht_stress_memory *= decay

    def _update_rtht_mechanism_state(self, step):
        ht_active = self.p.HT_ENABLED and (self.p.HT_START <= step < self.p.HT_START + self.p.HT_DURATION)
        if not ht_active:
            self._decay_rtht_mechanism_state()
            return

        self.hours_since_ht = 0.0
        recent_cem43 = float(self.cem43_avg)
        if self.p.RTHT_SYNERGY_CEM50 > 0:
            self.recent_ht_effect = recent_cem43 / (recent_cem43 + self.p.RTHT_SYNERGY_CEM50)
        else:
            self.recent_ht_effect = 0.0
        self.ht_synergy_memory = self.recent_ht_effect
        if self.p.HT_STRESS_RISE_CEM50 > 0:
            self.ht_stress_memory = recent_cem43 / (recent_cem43 + self.p.HT_STRESS_RISE_CEM50)
        else:
            self.ht_stress_memory = 0.0

    def _get_rtht_context(self):
        return {
            'ht_synergy_memory': float(self.ht_synergy_memory),
            'ht_stress_memory': float(self.ht_stress_memory),
        }

    def _should_use_rtht_event_scheduler(self, step):
        if not self.p.USE_RTHT_EVENT_SCHEDULER:
            return False
        if not (self.p.RT_ENABLED and self.p.HT_ENABLED):
            return False
        return step == self.p.RT_TIME_HOURS == self.p.HT_START

    def _validate_rtht_scheduler_window(self, total_ht_minutes):
        step_minutes = float(self.c.STEP_HOURS) * 60.0
        total_ht_minutes = float(total_ht_minutes)
        if total_ht_minutes < 0.0:
            raise ValueError(f"HT duration within step must be >= 0, got {total_ht_minutes!r}")
        end_min = float(self.p.HT_WITHIN_STEP_START_MIN) + total_ht_minutes
        if end_min > step_minutes + 1e-9:
            raise ValueError(
                "HT within-step window exceeds the physical step: "
                f"start={self.p.HT_WITHIN_STEP_START_MIN}, duration={total_ht_minutes}, "
                f"step_minutes={step_minutes}"
            )

    def _apply_ht_field(self, step, active_minutes=None):
        self.temperature, self.cem43, self.cem43_avg = ht_mod.update_temperature(
            self.temperature,
            self.cem43,
            self.p,
            self.c,
            step,
            active_minutes=active_minutes,
        )
        self._update_rtht_mechanism_state(step)

    def _apply_rt_event(self, step):
        from ..modules import radiotherapy as rt_mod

        self.dying_rt_mask = rt_mod.apply_rt(
            self.grid,
            self.o2,
            self.cell_phase,
            self.dying_rt_mask,
            self.p,
            self.c,
            step,
            self.hours_since_rt,
            rtht_context=self._get_rtht_context(),
        )

    def _apply_rt_mitotic_death(self):
        from ..modules import radiotherapy as rt_mod

        if not (self.p.RT_ENABLED and self.dying_rt_mask.any()):
            return
        mito_dead = rt_mod.check_mitotic_death(
            self.dying_rt_mask,
            self.cell_phase,
            self.p,
            self.hours_since_rt,
            rtht_context=self._get_rtht_context(),
        )
        if mito_dead.any():
            self.grid[mito_dead] = CellType.EMPTY
            self.dying_rt_mask[mito_dead] = False

    def _advance_treatment_clocks(self, step):
        if self.p.RT_ENABLED and step >= self.p.RT_TIME_HOURS:
            self.hours_since_rt += self.c.STEP_HOURS
        if self.p.HT_ENABLED:
            if self.p.HT_START <= step < self.p.HT_START + self.p.HT_DURATION:
                self.hours_since_ht = 0.0
            else:
                self.hours_since_ht += self.c.STEP_HOURS

    def _apply_reoxygenation_boost(self):
        if not self.p.USE_REOXYGENATION:
            return
        from ..core.enums import CellType as CT

        dht_count = int(np.sum(self.grid == CT.DYING_HT))
        if not (0 < dht_count < self.p.REOXY_DHT_THRESH):
            return

        side = self.S
        if self.dim == 3:
            cz = cy = cx = side // 2
            z, y, x = np.ogrid[:side, :side, :side]
            center_mask = (z - cz)**2 + (y - cy)**2 + (x - cx)**2 <= (side // 4)**2
        else:
            cy = cx = side // 2
            y, x = np.ogrid[:side, :side]
            center_mask = (y - cy)**2 + (x - cx)**2 <= (side // 4)**2
        self.o2[center_mask] = np.minimum(1.0, self.o2[center_mask] + self.p.REOXY_O2_BOOST)

    def _prepare_step_environment(self, step):
        from ..modules import spheroid as sph_mod

        self.chemo = chemo_mod.update_chemo_field(self.chemo, self.grid, self.p, step)
        self.vegf = vasc_mod.update_vegf(self.vegf, self.grid, self.o2, self.p)
        self.grid = vasc_mod.angiogenesis(self.grid, self.vegf, self.p)
        self.grid = sph_mod.shuffle_inward(self.grid, self.p, step)

    def _apply_treatment_events(self, step, ht_minutes_this_step=None):
        if self._should_use_rtht_event_scheduler(step) and ht_minutes_this_step is not None:
            total_ht_minutes = float(ht_minutes_this_step)
            self._validate_rtht_scheduler_window(total_ht_minutes)
            step_minutes = float(self.c.STEP_HOURS) * 60.0
            rt_minutes = float(self.p.RT_WITHIN_STEP_FRACTION) * step_minutes
            ht_start_min = float(self.p.HT_WITHIN_STEP_START_MIN)
            pre_rt_minutes = min(max(rt_minutes - ht_start_min, 0.0), total_ht_minutes)
            post_rt_minutes = max(0.0, total_ht_minutes - pre_rt_minutes)
            if pre_rt_minutes > 0.0:
                self._apply_ht_field(step, active_minutes=pre_rt_minutes)
            self._apply_rt_event(step)
            if post_rt_minutes > 0.0:
                self._apply_ht_field(step, active_minutes=post_rt_minutes)
            return

        self._apply_ht_field(step, active_minutes=ht_minutes_this_step)
        self._apply_rt_event(step)

    def _update_cells(self):
        p = self.p
        new_grid = self.grid.copy()
        new_counter = self.dormant_counter.copy()
        new_timer = self.cell_timer.copy()
        new_phase = self.cell_phase.copy()
        new_ht_timer = self.ht_death_timer.copy()

        # 娲昏穬缁嗚優浣嶇疆
        live_types = (CellType.NORMAL, CellType.CANCER, CellType.DORMANT,
                      CellType.DYING_CHEMO, CellType.DYING_HT)
        live_mask = np.isin(self.grid, live_types)
        if not np.any(live_mask):
            self.grid = new_grid; self.dormant_counter = new_counter
            self.cell_timer = new_timer; self.cell_phase = new_phase
            self.ht_death_timer = new_ht_timer
            return

        # 涓€娆℃€ц绠楁墍鏈夋牸鐐圭殑 N/C 閭诲煙 (缁村害鏃犲叧)
        n_nb, c_nb = self._count_neighbors_fast()
        # 闃堝€? cancer 澶氱敤 CT1 (浣?, normal 澶氱敤 NT2 (楂?
        # 閲嶅啓涓? if c_nb > n_nb: T_low (CT1/NT1) else T_high (CT2/NT2)
        thresh = np.where(c_nb > n_nb,
                          np.where(self.grid == CellType.NORMAL, p.NT1, p.CT1),
                          np.where(self.grid == CellType.NORMAL, p.NT2, p.CT2))

        # 閫愭牸鐐瑰鐞?(鍚戦噺鍖? 涓嶅啀 cell-by-cell shuffle)
        cancer_mask = (self.grid == CellType.CANCER)
        normal_mask = (self.grid == CellType.NORMAL)
        dormant_mask = (self.grid == CellType.DORMANT)
        dying_ht_mask = (self.grid == CellType.DYING_HT)
        dying_chemo_mask = (self.grid == CellType.DYING_CHEMO)

        # --- DYING_HT 鍊掕鏃?---
        new_ht_timer[dying_ht_mask] -= 1
        gone_ht = dying_ht_mask & (new_ht_timer <= 0)
        new_grid[gone_ht] = CellType.EMPTY
        new_timer[gone_ht] = 0
        new_phase[gone_ht] = CellPhase.G0

        # --- DYING_CHEMO 璁℃暟 ---
        new_timer[dying_chemo_mask] += 1
        gone_chemo = dying_chemo_mask & (new_timer >= p.CELL_CYCLE_LENGTH)
        new_grid[gone_chemo] = CellType.EMPTY
        new_timer[gone_chemo] = 0
        new_phase[gone_chemo] = CellPhase.G0
        # 鍦?remaining dying_chemo 涓婃洿鏂?phase
        alive_dying_chemo = dying_chemo_mask & ~gone_chemo
        if np.any(alive_dying_chemo):
            prog = new_timer[alive_dying_chemo].astype(float) / p.CELL_CYCLE_LENGTH
            phases = np.full(int(np.sum(alive_dying_chemo)), CellPhase.G1, dtype=np.int8)
            phases[prog >= p.PHASE_G1_END] = CellPhase.S
            phases[prog >= p.PHASE_S_END] = CellPhase.G2
            phases[prog >= p.PHASE_G2_END] = CellPhase.M
            new_phase[alive_dying_chemo] = phases

        # --- NORMAL: 缂烘哀姝讳骸 + 娌荤枟姣掓€?+ 鍒嗚 ---
        o2 = self.o2
        normal_oxy_dead = normal_mask & (o2 < thresh)
        new_grid[normal_oxy_dead] = CellType.EMPTY
        normal_alive = normal_mask & ~normal_oxy_dead
        if p.CHEMO_ENABLED:
            tox = (np.random.random(self.grid.shape) <
                   p.NORMAL_CHEMO_TOXICITY * self.chemo)
            new_grid[normal_alive & tox] = CellType.EMPTY
            normal_alive = normal_alive & ~tox
        if p.HT_ENABLED and self.cem43_avg > 0:
            tox = (np.random.random(self.grid.shape) <
                   p.NORMAL_HT_TOXICITY * self.cem43_avg)
            new_grid[normal_alive & tox] = CellType.EMPTY
            normal_alive = normal_alive & ~tox
        # NORMAL 鍒嗚
        self._divide_vec(normal_alive, CellType.NORMAL, new_grid, new_timer, new_phase)

        # --- CANCER: 缂烘哀 鈫?dormant / 鍛ㄦ湡鎺ㄨ繘 / 鍒嗚 / 娌荤枟姝讳骸 ---
        # 缂烘哀杞崲 (娉ㄦ剰: 鍙杩樺湪 grid 閲岀殑 cancer, 涓嶅寘鎷笂闈㈣鏀圭殑)
        cancer_mask = (self.grid == CellType.CANCER)  # 鍘?grid
        oxy_dead = cancer_mask & (o2 < thresh)
        new_grid[oxy_dead] = CellType.DORMANT
        new_counter[oxy_dead] = 0
        new_phase[oxy_dead] = CellPhase.G0
        # 瀵屾哀缁х画
        cancer_alive = cancer_mask & ~oxy_dead
        new_timer[cancer_alive] += 1
        prog = np.zeros_like(new_timer, dtype=float)
        prog[cancer_alive] = new_timer[cancer_alive].astype(float) / p.CELL_CYCLE_LENGTH
        phases = np.full(self.grid.shape, CellPhase.G1, dtype=np.int8)
        phases[prog >= p.PHASE_G1_END] = CellPhase.S
        phases[prog >= p.PHASE_S_END] = CellPhase.G2
        phases[prog >= p.PHASE_G2_END] = CellPhase.M
        new_phase[cancer_alive] = phases[cancer_alive]

        # 鍒嗚鐐? timer >= CYCLE_LENGTH
        divide_mask = cancer_alive & (new_timer >= p.CELL_CYCLE_LENGTH)
        if p.CHEMO_ENABLED and np.any(divide_mask):
            cell_o2 = o2[divide_mask]
            cell_chemo = self.chemo[divide_mask]
            cell_phase = new_phase[divide_mask]
            from ..modules.chemo import survival_fraction
            s_chemo = np.array([
                survival_fraction(dc, o, ph, p, self.c, self.cem43_avg)
                for dc, o, ph in zip(cell_chemo, cell_o2, cell_phase)
            ])
            rand = np.random.random(s_chemo.shape)
            chemo_kill = rand > s_chemo
            n_kill = int(np.sum(chemo_kill))
            if n_kill > 0:
                full_idx_tuple = np.where(divide_mask)
                kill_slices = tuple(arr[chemo_kill] for arr in full_idx_tuple)
                new_grid[kill_slices] = CellType.DYING_CHEMO
                new_timer[kill_slices] = 0
                new_phase[kill_slices] = CellPhase.G1
            divide_mask[divide_mask] = ~chemo_kill
        if p.HT_ENABLED and np.any(divide_mask):
            from ..modules.hyperthermia import survival_fraction as sf_ht
            cell_t43 = self.cem43[divide_mask]
            cell_phase = new_phase[divide_mask]
            s_ht = np.array([sf_ht(t, ph, p) for t, ph in zip(cell_t43, cell_phase)])
            rand = np.random.random(s_ht.shape)
            ht_kill = rand > s_ht
            n_kill = int(np.sum(ht_kill))
            if n_kill > 0:
                full_idx_tuple = np.where(divide_mask)
                kill_slices = tuple(arr[ht_kill] for arr in full_idx_tuple)
                new_grid[kill_slices] = CellType.DYING_HT
                delay = np.maximum(1, np.random.normal(
                    self.ht_delay_mean_steps, self.ht_delay_std_steps,
                    size=n_kill)).astype(np.int16)
                new_ht_timer[kill_slices] = delay
            divide_mask[divide_mask] = ~ht_kill

        # 浣欎笅鐨?cancer 鍒嗚
        self._divide_vec(divide_mask, CellType.CANCER, new_grid, new_timer, new_phase)
        new_timer[divide_mask] = 0
        new_phase[divide_mask] = CellPhase.G1

        # --- DORMANT: 璁℃椂 / 杞洖 cancer (瀵屾哀) / 鐑枟鏉€浼?/ 姝讳骸 ---
        thresh_d = np.where(c_nb > n_nb, p.CT1, p.CT2)
        dormant_alive = dormant_mask
        # 瀵屾哀鍞ら啋
        wake = dormant_alive & (o2 >= thresh_d)
        new_grid[wake] = CellType.CANCER
        new_counter[wake] = 0
        new_timer[wake] = 0
        new_phase[wake] = CellPhase.G1
        # 浠嶅湪 dormant
        still_dormant = dormant_alive & ~wake
        new_counter[still_dormant] += 1
        # 闀挎湡浼戠湢姝讳骸 (Q_LIMIT)
        long_dead = still_dormant & (new_counter >= p.Q_LIMIT)
        new_grid[long_dead] = CellType.EMPTY
        still_dormant = still_dormant & ~long_dead

        # 闃舵 E1: 楗ラタ-姝讳骸 (Br眉ningk 2019 p_hypoxiaDeath=0.01)
        if p.P_HYPOXIA_DEATH > 0 and np.any(still_dormant):
            rand = np.random.random(self.grid.shape)
            starve_kill = still_dormant & (rand < p.P_HYPOXIA_DEATH)
            new_grid[starve_kill] = CellType.EMPTY
            still_dormant = still_dormant & ~starve_kill

        clear_ch = np.zeros(self.grid.shape, dtype=bool)
        clear_ht = np.zeros(self.grid.shape, dtype=bool)

        # 闃舵 E1: 鍧忔-娓呴櫎 (Br眉ningk 2019 p_clearNecrotic=0.001)
        if p.CLEAR_NECROTIC > 0:
            dying_chemo = new_grid == CellType.DYING_CHEMO
            dying_ht = new_grid == CellType.DYING_HT
            rand = np.random.random(self.grid.shape)
            clear_ch = dying_chemo & (rand < p.CLEAR_NECROTIC)
            clear_ht = dying_ht & (rand < p.CLEAR_NECROTIC)
            new_grid[clear_ch | clear_ht] = CellType.EMPTY

        # 闃舵 G (v9): 澧炲己鐨?DHT 涓诲姩鍚炲櫖 (BR19 鎻忚堪 phagocytosis)
        if p.USE_DHT_CLEAR and p.P_CLEAR_DHT_HT > 0:
            dht_mask = new_grid == CellType.DYING_HT
            if np.any(dht_mask):
                rand = np.random.random(self.grid.shape)
                # DHT 鍛ㄥ洿 cancer 瓒婂皯, 娓呴櫎瓒婂揩 (妯℃嫙 macrophage infiltration)
                n_nb_dht, _ = self._count_neighbors_fast()
                dht_isolated = dht_mask & (n_nb_dht < 3)
                p_clear = p.P_CLEAR_DHT_HT * np.where(dht_isolated, 2.0, 1.0)
                clear_dht = dht_mask & (rand < p_clear)
                new_grid[clear_dht] = CellType.EMPTY
        still_dormant = still_dormant & ~(clear_ch | clear_ht)
        # 鐑枟瀵?dormant
        if p.HT_ENABLED and np.any(still_dormant):
            from ..modules.hyperthermia import survival_fraction as sf_ht
            cell_t43 = self.cem43[still_dormant]
            s_ht = np.array([sf_ht(t, CellPhase.G0, p) for t in cell_t43])
            rand = np.random.random(s_ht.shape)
            ht_kill = rand > s_ht
            n_kill = int(np.sum(ht_kill))
            if n_kill > 0:
                full_idx_tuple = np.where(still_dormant)
                kill_slices = tuple(arr[ht_kill] for arr in full_idx_tuple)
                new_grid[kill_slices] = CellType.DYING_HT
                delay = np.maximum(1, np.random.normal(
                    self.ht_delay_mean_steps, self.ht_delay_std_steps,
                    size=n_kill)).astype(np.int16)
                new_ht_timer[kill_slices] = delay

        # 鍐欏洖
        self.grid = new_grid
        self.dormant_counter = new_counter
        self.cell_timer = new_timer
        self.cell_phase = new_phase
        self.ht_death_timer = new_ht_timer

    def _divide_vec(self, mask, cell_type, new_grid, new_timer, new_phase):
        """Choose one local empty target per dividing cell."""
        if not np.any(mask):
            return
        nb = NEIGHBORS_2D if self.dim == 2 else NEIGHBORS_3D
        coords = np.argwhere(mask)
        if len(coords) == 0:
            return
        order = np.random.permutation(len(coords))
        for idx in order:
            src = coords[idx]
            candidates = []
            for offset in nb:
                tgt = tuple(int(src[ax] + offset[ax]) for ax in range(self.dim))
                if any(tgt[ax] < 0 or tgt[ax] >= self.grid.shape[ax] for ax in range(self.dim)):
                    continue
                if new_grid[tgt] != CellType.EMPTY:
                    continue
                candidates.append(tgt)
            if not candidates:
                continue

            o2_vals = np.array([self.o2[tgt] for tgt in candidates], dtype=float)
            best_o2 = float(np.max(o2_vals))
            best_targets = [tgt for tgt, val in zip(candidates, o2_vals) if np.isclose(val, best_o2)]
            target_pos = best_targets[np.random.randint(len(best_targets))]

            new_grid[target_pos] = cell_type
            if cell_type == CellType.CANCER:
                new_timer[target_pos] = 0
                new_phase[target_pos] = CellPhase.G1

    # ============= 缁熻涓庡彲瑙嗗寲 =============

    def _stats(self, step):
        h = {
            'step': step,
            'normal': int(np.sum(self.grid == CellType.NORMAL)),
            'cancer': int(np.sum(self.grid == CellType.CANCER)),
            'dormant': int(np.sum(self.grid == CellType.DORMANT)),
            'dying_chemo': int(np.sum(self.grid == CellType.DYING_CHEMO)),
            'dying_ht': int(np.sum(self.grid == CellType.DYING_HT)),
            'vessel': int(np.sum(self.grid == CellType.VESSEL)),
            'o2_mean': float(np.mean(self.o2)),
            'o2_min': float(np.min(self.o2)),
            'o2_mmhg_mean': float(np.mean(self.o2) * self.c.P_VESSEL_MMHG),
            'chemo_mean': float(np.mean(self.chemo)) if self.p.CHEMO_ENABLED else 0,
            'cem43_max': float(np.max(self.cem43)) if self.p.HT_ENABLED else 0,
            'cem43_mean': float(np.mean(self.cem43)) if self.p.HT_ENABLED else 0,
            'rtht_synergy_memory': float(self.ht_synergy_memory),
            'rtht_stress_memory': float(self.ht_stress_memory),
        }
        self.history.append(h)
        return h

    def _visual(self):
        cmap = {
            CellType.EMPTY: [0.95, 0.95, 0.95],
            CellType.NORMAL: [0.20, 0.60, 0.86],
            CellType.CANCER: [0.90, 0.30, 0.24],
            CellType.DORMANT: [0.95, 0.61, 0.07],
            CellType.VESSEL: [0.60, 0.35, 0.71],
            CellType.DYING_CHEMO: [0.55, 0.83, 0.55],
            CellType.DYING_HT: [1.0, 0.65, 0.0],
        }
        if self.dim == 2:
            vis = np.zeros((self.S, self.S, 3))
            for t, c in cmap.items():
                mask = (self.grid == t)
                for ch in range(3):
                    vis[:, :, ch] = np.where(mask, c[ch], vis[:, :, ch])
            return vis
        else:
            # 3D: 鐢?max-pool 鎶曞奖鍒?z=0 骞抽潰 (鍙栨瘡鍒楁渶娣辫壊)
            vis = np.full((self.S, self.S, 3), 0.95)
            for t, c in cmap.items():
                if t == CellType.EMPTY:
                    continue
                mask = (self.grid == t)  # (S,S,S)
                for ch, color in enumerate(c):
                    # 娌?z 鍙?max 鎶曞奖
                    proj = np.max(mask, axis=2) * color
                    vis[:, :, ch] = np.minimum(vis[:, :, ch], proj + (1-proj)*vis[:,:,ch]*(1-color))
                    # 绠€鍖? 鐩存帴瑕嗙洊 (later types win)
                    # 鐢ㄦ洿绋冲仴鐨勬柟寮? cancer 浼樺厛
                    if t in (CellType.CANCER, CellType.DYING_HT, CellType.DORMANT):
                        vis[:, :, ch] = np.where(proj > 0, color, vis[:, :, ch])
            return vis

    # ============= 涓诲惊鐜?=============

    def run(self, save_every=5, out_dir="./out", verbose=False):
        os.makedirs(out_dir, exist_ok=True)
        snaps = []
        self.dying_rt_mask = np.zeros(self.grid.shape, dtype=bool)
        
        # v8: RT 初始化
        self.hours_since_rt = 0.0
        self._reset_rtht_mechanism_state()
        # HT 寤惰繜姝ユ暟 (鍦?run() 涓噸鏂拌绠? 浠ラ槻 params 鏀瑰彉)
        self.ht_delay_mean_steps = max(1, int(round(
            self.p.HT_DEATH_DELAY_HOURS_MEAN / self.c.STEP_HOURS)))
        self.ht_delay_std_steps = max(1, int(round(
            self.p.HT_DEATH_DELAY_HOURS_STD / self.c.STEP_HOURS)))
        for step in range(self.p.N_STEPS):
            ht_minutes_this_step = None
            if self.p.HT_ENABLED and self.p.HT_START <= step < self.p.HT_START + self.p.HT_DURATION:
                ht_minutes_this_step = float(self.p.HT_WITHIN_STEP_DURATION_MIN)
            self._prepare_step_environment(step)
            self._apply_treatment_events(step, ht_minutes_this_step=ht_minutes_this_step)
            # v8: 鑷村瘑鐞冧綋鍚戝唴閲嶆帓 (Bruningk 2019)
            # v8: RT 鏉€浼?(鍦?RT_TIME_HOURS 鏃跺埢)
            self._update_cells()
            # v8: mitotic death for RT-dying cells
            self._apply_rt_mitotic_death()
            # v8: hours_since_rt 绱
            self._advance_treatment_clocks(step)
            self.o2 = ox_mod.solve_oxygen(self.grid, self.o2, self.p)
            self._apply_reoxygenation_boost()

            if self._should_use_rtht_event_scheduler(step):
                # T1 scaffold only: the scheduler flag is wired but still falls back to legacy ordering.
                pass
            self._stats(step)
            if verbose and (step % 5 == 0 or step == self.p.N_STEPS - 1):
                s = self.history[-1]
                print(f"step {step:3d}  N={s['normal']:5d}  C={s['cancer']:4d}  "
                      f"D={s['dormant']:3d}  DC={s['dying_chemo']:2d}  DH={s['dying_ht']:2d}  "
                      f"V={s['vessel']:3d}  o2={s['o2_mean']:.3f}")
            if step % save_every == 0 or step == self.p.N_STEPS - 1:
                snaps.append((step, self._visual().copy()))
        with open(f"{out_dir}/history.json", 'w') as f:
            json.dump(self.history, f, indent=2)
        return self.history, snaps


