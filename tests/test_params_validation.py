import unittest

from tumor_ca import Params, TumorCA
from tumor_ca.core.constants import Constants


class ParamsValidationTests(unittest.TestCase):
    def test_reject_invalid_probability(self):
        with self.assertRaisesRegex(ValueError, "CLEAR_NECROTIC"):
            Params(CLEAR_NECROTIC=1.5)

    def test_reject_invalid_phase_boundaries(self):
        with self.assertRaisesRegex(ValueError, "phase boundaries"):
            Params(PHASE_G1_END=0.8, PHASE_S_END=0.7, PHASE_G2_END=0.9)

    def test_reject_unknown_chemo_model(self):
        with self.assertRaisesRegex(ValueError, "CHEMO_MODEL"):
            Params(CHEMO_MODEL="mystery")

    def test_mutated_params_are_checked_on_tumorca_init(self):
        p = Params()
        p.GRID_DIM = 4
        with self.assertRaisesRegex(ValueError, "GRID_DIM"):
            TumorCA(params=p)

    def test_reject_nonpositive_step_hours(self):
        with self.assertRaisesRegex(ValueError, "step_hours"):
            TumorCA(params=Params(), constants=Constants(STEP_HOURS=0.0))

    def test_reject_invalid_rtht_within_step_fraction(self):
        with self.assertRaisesRegex(ValueError, "RT_WITHIN_STEP_FRACTION"):
            Params(RT_WITHIN_STEP_FRACTION=1.5)

    def test_reject_nonpositive_rtht_synergy_decay(self):
        with self.assertRaisesRegex(ValueError, "RTHT_SYNERGY_DECAY_HOURS"):
            Params(RTHT_SYNERGY_DECAY_HOURS=0.0)

    def test_reject_invalid_rtht_mitotic_max(self):
        with self.assertRaisesRegex(ValueError, "RTHT_SYNERGY_MITOTIC_MAX"):
            Params(RTHT_SYNERGY_MITOTIC_MAX=1.5)


if __name__ == "__main__":
    unittest.main()
