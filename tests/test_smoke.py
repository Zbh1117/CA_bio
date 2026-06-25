import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tumor_ca import CellPhase, CellType, Params, TumorCA
from tumor_ca.core.constants import Constants
from tumor_ca.modules.hyperthermia import update_temperature
from tumor_ca.modules.radiotherapy import (
    apply_rt,
    effective_mitotic_death_prob,
    effective_rt_lq_params,
)


class SmokeTests(unittest.TestCase):
    def test_run_with_clear_necrotic_zero_does_not_crash(self):
        params = Params(
            GRID_DIM=2,
            GRID_SIZE=24,
            N_STEPS=2,
            INIT_TUMOR_RADIUS=3,
            CLEAR_NECROTIC=0.0,
        )
        ca = TumorCA(params=params, step_hours=6.0, seed=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            history, snaps = ca.run(save_every=1, out_dir=tmpdir, verbose=False)
            self.assertEqual(len(history), params.N_STEPS)
            self.assertGreaterEqual(len(snaps), 1)
            self.assertTrue((Path(tmpdir) / "history.json").exists())

    def test_ht_active_minutes_preserves_physical_duration(self):
        params = Params(
            HT_ENABLED=True,
            HT_START=0,
            HT_DURATION=1,
            HT_SUBSTEP_MIN=1.0,
            HT_TEMP=47.0,
            HT_AMBIENT=37.0,
            HT_DIFF_SIGMA=0.0,
            USE_PEARCE_R=False,
            CEM43_R_FORMULA="constant",
            CEM43_R_AT_43=0.5,
        )
        constants = Constants(STEP_HOURS=6.0)
        temperature = np.full((3, 3), params.HT_AMBIENT, dtype=float)
        cem43 = np.zeros((3, 3), dtype=float)
        _, cem43_out, cem43_avg = update_temperature(
            temperature,
            cem43,
            params,
            constants,
            step=0,
            active_minutes=15.0,
        )
        self.assertTrue(np.allclose(cem43_out, 240.0))
        self.assertAlmostEqual(cem43_avg, 240.0, places=6)

    def test_rt_triggers_only_at_configured_step(self):
        params = Params(
            RT_ENABLED=True,
            RT_DOSE_GY=2.0,
            RT_TIME_HOURS=3,
            RT_ALPHA=10.0,
            RT_BETA=1.0,
        )
        constants = Constants(STEP_HOURS=6.0)
        grid = np.array([[CellType.CANCER]], dtype=np.int8)
        o2 = np.array([[1.0]], dtype=float)
        phases = np.array([[CellPhase.G1]], dtype=np.int8)
        base_mask = np.zeros_like(grid, dtype=bool)

        with patch("numpy.random.random", return_value=1.0):
            before = apply_rt(grid, o2, phases, base_mask.copy(), params, constants, step=2, hours_since_rt=0.0)
            at_time = apply_rt(grid, o2, phases, base_mask.copy(), params, constants, step=3, hours_since_rt=0.0)

        self.assertFalse(bool(before[0, 0]))
        self.assertTrue(bool(at_time[0, 0]))

    def test_rtht_scaffold_defaults_do_not_change_rt_params(self):
        params = Params(
            RT_ENABLED=True,
            RT_DOSE_GY=2.0,
            USE_RTHT_SYNERGY=False,
            USE_HT_STRESS_MEMORY=False,
        )
        alpha_eff, beta_eff = effective_rt_lq_params(
            params,
            rtht_context={'ht_synergy_memory': 1.0, 'ht_stress_memory': 1.0},
        )
        self.assertEqual(alpha_eff, params.RT_ALPHA)
        self.assertEqual(beta_eff, params.RT_BETA)

    def test_rtht_synergy_increases_rt_alpha_when_enabled(self):
        params = Params(
            RT_ENABLED=True,
            RT_DOSE_GY=2.0,
            USE_RTHT_SYNERGY=True,
            RTHT_SYNERGY_ALPHA_MAX=0.5,
            RTHT_SYNERGY_BETA_MAX=0.0,
        )
        alpha_eff, beta_eff = effective_rt_lq_params(
            params,
            rtht_context={'ht_synergy_memory': 0.8, 'ht_stress_memory': 0.0},
        )
        self.assertGreater(alpha_eff, params.RT_ALPHA)
        self.assertEqual(beta_eff, params.RT_BETA)

    def test_rtht_synergy_increases_mitotic_death_when_enabled(self):
        params = Params(
            RT_ENABLED=True,
            RT_DOSE_GY=2.0,
            USE_RTHT_SYNERGY=True,
            RTHT_SYNERGY_MITOTIC_MAX=0.6,
        )
        base = effective_mitotic_death_prob(params, hours_since_rt=0.0, rtht_context=None)
        boosted = effective_mitotic_death_prob(
            params,
            hours_since_rt=0.0,
            rtht_context={"ht_synergy_memory": 1.0, "ht_stress_memory": 0.0},
        )
        self.assertGreater(boosted, base)
        self.assertLessEqual(boosted, 1.0)

    def test_tumorca_initializes_rtht_scaffold_state(self):
        params = Params(GRID_DIM=2, GRID_SIZE=24, N_STEPS=1, INIT_TUMOR_RADIUS=3)
        ca = TumorCA(params=params, step_hours=6.0, seed=1)
        self.assertEqual(ca.hours_since_ht, 0.0)
        self.assertEqual(ca.recent_ht_effect, 0.0)
        self.assertEqual(ca.ht_synergy_memory, 0.0)
        self.assertEqual(ca.ht_stress_memory, 0.0)

    def test_event_scheduler_can_keep_rt_before_ht(self):
        params = Params(
            GRID_DIM=2,
            GRID_SIZE=24,
            N_STEPS=1,
            INIT_TUMOR_RADIUS=3,
            HT_ENABLED=True,
            HT_START=0,
            HT_DURATION=1,
            HT_WITHIN_STEP_START_MIN=60.0,
            HT_WITHIN_STEP_DURATION_MIN=15.0,
            RT_ENABLED=True,
            RT_DOSE_GY=2.0,
            RT_TIME_HOURS=0,
            USE_RTHT_EVENT_SCHEDULER=True,
            RT_WITHIN_STEP_FRACTION=0.0,
            USE_RTHT_SYNERGY=True,
        )
        ca = TumorCA(params=params, step_hours=6.0, seed=1)
        ca._prepare_step_environment(0)
        with patch("tumor_ca.modules.radiotherapy.apply_rt", return_value=ca.dying_rt_mask.copy()) as mocked:
            ca._apply_treatment_events(0, ht_minutes_this_step=15.0)
        context = mocked.call_args.kwargs["rtht_context"]
        self.assertEqual(context["ht_synergy_memory"], 0.0)

    def test_event_scheduler_can_apply_ht_before_rt(self):
        params = Params(
            GRID_DIM=2,
            GRID_SIZE=24,
            N_STEPS=1,
            INIT_TUMOR_RADIUS=3,
            HT_ENABLED=True,
            HT_START=0,
            HT_DURATION=1,
            HT_WITHIN_STEP_START_MIN=0.0,
            HT_WITHIN_STEP_DURATION_MIN=15.0,
            RT_ENABLED=True,
            RT_DOSE_GY=2.0,
            RT_TIME_HOURS=0,
            USE_RTHT_EVENT_SCHEDULER=True,
            RT_WITHIN_STEP_FRACTION=0.25,
            USE_RTHT_SYNERGY=True,
        )
        ca = TumorCA(params=params, step_hours=6.0, seed=1)
        ca._prepare_step_environment(0)
        with patch("tumor_ca.modules.radiotherapy.apply_rt", return_value=ca.dying_rt_mask.copy()) as mocked:
            ca._apply_treatment_events(0, ht_minutes_this_step=15.0)
        context = mocked.call_args.kwargs["rtht_context"]
        self.assertGreater(context["ht_synergy_memory"], 0.0)


class RunV9TimeAxisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo_root = Path(__file__).resolve().parents[1]
        script_path = repo_root / "scripts" / "run_v9.py"
        spec = importlib.util.spec_from_file_location("run_v9_for_tests", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        cls.run_v9 = module

    def test_terminal_day_is_included_in_sampling_grid(self):
        m = self.run_v9
        self.assertEqual(m.N_STEPS, 89)
        self.assertEqual(m.OBS_STEPS[-1], 88)
        self.assertAlmostEqual(m.SIM_T0_DAY + (m.N_STEPS - 1) * m.DAYS_PER_STEP, 25.0)


if __name__ == "__main__":
    unittest.main()
