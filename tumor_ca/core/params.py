"""Parameter configuration for the tumor CA model."""

from dataclasses import dataclass


@dataclass
class Params:
    # Grid
    GRID_DIM: int = 2
    GRID_SIZE: int = 80
    N_STEPS: int = 80

    # Oxygen
    D_P: float = 0.15
    K_N: float = 0.06
    K_T: float = 0.06
    P_VESSEL: float = 1.0
    O2_TOL: float = 1e-4
    O2_MAX_ITER: int = 2000
    PO2_NORMOXIC_MMHG: float = 11.0
    OER_MAX: float = 3.0

    # Physical oxygen calibration
    USE_PHYSICAL_O2: bool = False
    D_O2_M2_S: float = 3.8e-9
    OCR_MMHG_S: float = 22.1
    VOXEL_M: float = 12e-6

    # Day-3 experimental offset
    USE_DAY3_OFFSET: bool = False
    DAY3_OFFSET_DAYS: float = 3.0

    # Initial tumor
    INIT_TUMOR_RADIUS: int = 5
    INIT_NORMAL_FRAC: float = 0.0

    # Spheroid compaction
    USE_SHUFFLE_INWARD: bool = False
    SHUFFLE_EVERY_N: int = 4
    SHUFFLE_PROB: float = 0.1
    USE_OER_CONTINUOUS: bool = True

    # Competition thresholds
    NT1: float = 0.20
    NT2: float = 2.0
    CT1: float = 0.03
    CT2: float = 0.08
    Q_LIMIT: int = 20

    # Hypoxia / necrosis
    P_HYPOXIA_DEATH: float = 0.0
    CLEAR_NECROTIC: float = 0.0
    STARVATION_GAMMA: float = 0.0

    # Vasculature
    VESSEL_DENSITY: float = 0.028
    VEGF_SECRETE: float = 0.06
    VEGF_DECAY: float = 0.93
    VEGF_DIFF_SIGMA: float = 0.7
    ANGIO_THRESHOLD: float = 0.5
    MAX_NEW_VESSELS: int = 2

    # Cell cycle
    CELL_CYCLE_LENGTH: int = 6
    PHASE_G1_END: float = 0.50
    PHASE_S_END: float = 0.70
    PHASE_G2_END: float = 0.90

    # Chemotherapy
    CHEMO_ENABLED: bool = False
    CHEMO_START: int = 15
    CHEMO_DURATION: int = 18
    CHEMO_CONC: float = 0.5
    CHEMO_DECAY: float = 0.93
    CHEMO_DIFF_SIGMA: float = 0.6
    CHEMO_MODEL: str = "emax"
    CHEMO_ALPHA: float = 0.8
    CHEMO_BETA: float = 0.3
    CHEMO_EMAX_K: float = 1.5
    CHEMO_EMAX_H: float = 1.2
    CHEMO_IC50: float = 0.2
    GAMMA_S: float = 1.0
    GAMMA_G1G2M: float = 0.7
    GAMMA_G0: float = 0.3

    # Hyperthermia
    HT_ENABLED: bool = False
    HT_START: int = 20
    HT_DURATION: int = 10
    HT_SUBSTEP_MIN: float = 1.0
    HT_TEMP: float = 47.0
    HT_AMBIENT: float = 37.0
    HT_DIFF_SIGMA: float = 1.5
    CEM43_R_FORMULA: str = "constant"
    USE_DHT_CLEAR: bool = True
    P_CLEAR_DHT_HT: float = 0.04
    P_CLEAR_DCH: float = 0.04
    USE_REOXYGENATION: bool = True
    REOXY_DHT_THRESH: int = 1500
    REOXY_O2_BOOST: float = 0.4
    GRID_SIZE_3D: int = 100
    ENABLE_200_CUBED: bool = False
    CEM43_R_BELOW_43: float = 0.25
    CEM43_R_AT_43: float = 0.5
    HT_BETA: float = 0.0005
    HT_ALPHA0: float = 0.08
    HT_PLATEAU: float = 0.01
    HT_GAMMA_CYCLING: float = 1.0
    HT_GAMMA_G0: float = 0.33
    HT_DEATH_DELAY_HOURS_MEAN: float = 48.0
    HT_DEATH_DELAY_HOURS_STD: float = 12.0

    # Toxicity / interaction
    NORMAL_CHEMO_TOXICITY: float = 0.05
    NORMAL_HT_TOXICITY: float = 0.001
    THERMAL_CHEMO_KAPPA: float = 0.02

    # Feature flags
    USE_ADAPTIVE_VASCULATURE: bool = False
    USE_PEARCE_R: bool = False
    USE_SOBOL: bool = False
    USE_ALPHA_R: bool = True

    # Radiotherapy
    RT_ENABLED: bool = False
    RT_DOSE_GY: float = 0.0
    RT_ALPHA: float = 0.3
    RT_BETA: float = 0.03
    RT_TIME_HOURS: int = 0
    P_MITOTIC_DEATH_LT_DELAY: float = 0.44
    P_MITOTIC_DEATH_GT_DELAY: float = 0.59
    T_DELAY_RT_HOURS: float = 84.0
    USE_RTHT_SYNERGY: bool = False
    RTHT_SYNERGY_ALPHA_MAX: float = 0.0
    RTHT_SYNERGY_BETA_MAX: float = 0.0
    RTHT_SYNERGY_MITOTIC_MAX: float = 0.0
    RTHT_SYNERGY_CEM50: float = 80.0
    RTHT_SYNERGY_DECAY_HOURS: float = 24.0
    USE_HT_STRESS_MEMORY: bool = False
    HT_STRESS_RISE_CEM50: float = 120.0
    HT_STRESS_DECAY_HOURS: float = 48.0
    HT_STRESS_RT_PROTECTION_MAX: float = 0.0
    USE_RTHT_EVENT_SCHEDULER: bool = False
    RT_WITHIN_STEP_FRACTION: float = 0.0
    HT_WITHIN_STEP_START_MIN: float = 0.0
    HT_WITHIN_STEP_DURATION_MIN: float = 15.0

    def __post_init__(self):
        self.validate()

    def validate(self):
        def require(condition, message):
            if not condition:
                raise ValueError(message)

        def is_int_like(value):
            return isinstance(value, int) and not isinstance(value, bool)

        def check_int(name, value, *, min_value=None, allowed=None):
            require(is_int_like(value), f"{name} must be an integer, got {value!r}")
            if allowed is not None:
                require(value in allowed, f"{name} must be one of {sorted(allowed)}, got {value!r}")
            if min_value is not None:
                require(value >= min_value, f"{name} must be >= {min_value}, got {value!r}")

        def check_real(name, value, *, min_value=None, max_value=None, strictly_positive=False):
            require(isinstance(value, (int, float)) and not isinstance(value, bool),
                    f"{name} must be numeric, got {value!r}")
            value = float(value)
            require(value == value and value not in (float("inf"), float("-inf")),
                    f"{name} must be finite, got {value!r}")
            if strictly_positive:
                require(value > 0.0, f"{name} must be > 0, got {value!r}")
            if min_value is not None:
                require(value >= min_value, f"{name} must be >= {min_value}, got {value!r}")
            if max_value is not None:
                require(value <= max_value, f"{name} must be <= {max_value}, got {value!r}")

        def check_prob(name, value):
            check_real(name, value, min_value=0.0, max_value=1.0)

        check_int("GRID_DIM", self.GRID_DIM, allowed={2, 3})
        check_int("GRID_SIZE", self.GRID_SIZE, min_value=8)
        check_int("N_STEPS", self.N_STEPS, min_value=1)
        check_int("O2_MAX_ITER", self.O2_MAX_ITER, min_value=1)
        check_int("SHUFFLE_EVERY_N", self.SHUFFLE_EVERY_N, min_value=1)
        check_int("Q_LIMIT", self.Q_LIMIT, min_value=0)
        check_int("MAX_NEW_VESSELS", self.MAX_NEW_VESSELS, min_value=0)
        check_int("CELL_CYCLE_LENGTH", self.CELL_CYCLE_LENGTH, min_value=1)
        check_int("CHEMO_START", self.CHEMO_START, min_value=0)
        check_int("CHEMO_DURATION", self.CHEMO_DURATION, min_value=0)
        check_int("HT_START", self.HT_START, min_value=0)
        check_int("HT_DURATION", self.HT_DURATION, min_value=0)
        check_int("REOXY_DHT_THRESH", self.REOXY_DHT_THRESH, min_value=0)
        check_int("GRID_SIZE_3D", self.GRID_SIZE_3D, min_value=8)
        check_int("RT_TIME_HOURS", self.RT_TIME_HOURS, min_value=0)
        check_int("INIT_TUMOR_RADIUS", self.INIT_TUMOR_RADIUS, min_value=1)

        require(self.INIT_TUMOR_RADIUS * 2 < self.GRID_SIZE,
                f"INIT_TUMOR_RADIUS must fit inside GRID_SIZE, got radius={self.INIT_TUMOR_RADIUS}, size={self.GRID_SIZE}")

        for name in (
            "D_P", "K_N", "K_T", "P_VESSEL", "O2_TOL", "PO2_NORMOXIC_MMHG", "OER_MAX",
            "D_O2_M2_S", "OCR_MMHG_S", "VOXEL_M", "DAY3_OFFSET_DAYS", "NT1", "NT2",
            "CT1", "CT2", "STARVATION_GAMMA", "VEGF_SECRETE", "VEGF_DIFF_SIGMA",
            "ANGIO_THRESHOLD", "CHEMO_CONC", "CHEMO_DIFF_SIGMA", "CHEMO_ALPHA",
            "CHEMO_BETA", "CHEMO_EMAX_K", "CHEMO_EMAX_H", "CHEMO_IC50", "GAMMA_S",
            "GAMMA_G1G2M", "GAMMA_G0", "HT_SUBSTEP_MIN", "HT_TEMP", "HT_AMBIENT",
            "HT_DIFF_SIGMA", "REOXY_O2_BOOST", "CEM43_R_BELOW_43", "CEM43_R_AT_43",
            "HT_BETA", "HT_ALPHA0", "HT_GAMMA_CYCLING", "HT_GAMMA_G0",
            "HT_DEATH_DELAY_HOURS_MEAN", "HT_DEATH_DELAY_HOURS_STD", "THERMAL_CHEMO_KAPPA",
            "RT_DOSE_GY", "RT_ALPHA", "RT_BETA", "T_DELAY_RT_HOURS",
            "RTHT_SYNERGY_ALPHA_MAX", "RTHT_SYNERGY_BETA_MAX", "RTHT_SYNERGY_CEM50",
            "RTHT_SYNERGY_DECAY_HOURS", "HT_STRESS_RISE_CEM50", "HT_STRESS_DECAY_HOURS",
            "HT_WITHIN_STEP_START_MIN", "HT_WITHIN_STEP_DURATION_MIN",
        ):
            check_real(name, getattr(self, name), min_value=0.0)

        check_real("O2_TOL", self.O2_TOL, strictly_positive=True)
        check_real("D_O2_M2_S", self.D_O2_M2_S, strictly_positive=True)
        check_real("OCR_MMHG_S", self.OCR_MMHG_S, strictly_positive=True)
        check_real("VOXEL_M", self.VOXEL_M, strictly_positive=True)
        check_real("HT_SUBSTEP_MIN", self.HT_SUBSTEP_MIN, strictly_positive=True)
        check_real("CEM43_R_BELOW_43", self.CEM43_R_BELOW_43, strictly_positive=True, max_value=1.0)
        check_real("CEM43_R_AT_43", self.CEM43_R_AT_43, strictly_positive=True, max_value=1.0)
        check_real("OER_MAX", self.OER_MAX, min_value=1.0)
        check_real("RTHT_SYNERGY_CEM50", self.RTHT_SYNERGY_CEM50, strictly_positive=True)
        check_real("RTHT_SYNERGY_DECAY_HOURS", self.RTHT_SYNERGY_DECAY_HOURS, strictly_positive=True)
        check_real("HT_STRESS_RISE_CEM50", self.HT_STRESS_RISE_CEM50, strictly_positive=True)
        check_real("HT_STRESS_DECAY_HOURS", self.HT_STRESS_DECAY_HOURS, strictly_positive=True)

        for name in (
            "INIT_NORMAL_FRAC", "SHUFFLE_PROB", "P_HYPOXIA_DEATH", "CLEAR_NECROTIC",
            "VESSEL_DENSITY", "VEGF_DECAY", "CHEMO_DECAY", "P_CLEAR_DHT_HT", "P_CLEAR_DCH",
            "HT_PLATEAU", "NORMAL_CHEMO_TOXICITY", "NORMAL_HT_TOXICITY",
            "P_MITOTIC_DEATH_LT_DELAY", "P_MITOTIC_DEATH_GT_DELAY",
            "HT_STRESS_RT_PROTECTION_MAX", "RT_WITHIN_STEP_FRACTION",
            "RTHT_SYNERGY_MITOTIC_MAX",
        ):
            check_prob(name, getattr(self, name))

        require(0.0 < self.PHASE_G1_END < self.PHASE_S_END < self.PHASE_G2_END < 1.0,
                "Cell-cycle phase boundaries must satisfy 0 < PHASE_G1_END < PHASE_S_END < PHASE_G2_END < 1")

        require(self.CHEMO_MODEL in {"emax", "lq"},
                f"CHEMO_MODEL must be 'emax' or 'lq', got {self.CHEMO_MODEL!r}")
        require(self.CEM43_R_FORMULA in {"constant", "pearce2019"},
                f"CEM43_R_FORMULA must be 'constant' or 'pearce2019', got {self.CEM43_R_FORMULA!r}")

        if self.CHEMO_ENABLED:
            require(self.CHEMO_DURATION > 0, "CHEMO_DURATION must be > 0 when CHEMO_ENABLED=True")
        if self.HT_ENABLED:
            require(self.HT_DURATION > 0, "HT_DURATION must be > 0 when HT_ENABLED=True")
            require(self.HT_TEMP >= self.HT_AMBIENT,
                    f"HT_TEMP must be >= HT_AMBIENT, got {self.HT_TEMP} < {self.HT_AMBIENT}")
        if self.RT_ENABLED:
            require(self.RT_DOSE_GY > 0.0, "RT_DOSE_GY must be > 0 when RT_ENABLED=True")

        return self
