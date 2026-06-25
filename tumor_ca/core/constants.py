"""物理常量 (阶段 A1)"""
from dataclasses import dataclass

DEFAULT_STEP_HOURS = 6.0


@dataclass
class Constants:
    VOXEL_UM: float = 12.0
    STEP_HOURS: float = DEFAULT_STEP_HOURS
    P_VESSEL_MMHG: float = 100.0
    P_BOUNDARY_MMHG: float = 100.0
    T_REF_C: float = 43.0
    HCT116_DOUBLING_H: float = 28.0
