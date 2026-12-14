"""Shared numeric constants for transparent DM follow (02 / hybrid)."""

DM_ABORT_NM = 0.6
K_MIN, K_MAX = 0.3, 20.0
SETTLE_BEFORE_MOVE_S = 0.5
MAX_ELBOW_SPEED_DEG_S = 20.0
MAX_AMP_DEG = 75.0
HANDOFF_RAMP_NM_S = 0.3
BACKOFF_RAMP_S = 0.5
FRIC_SMOOTH_DEG_S = 0.5
SLACK_ERR_FACTOR = 2.0
SPEED_WINDOW = 5
TAKEUP_RAMP_NM_S = 0.15
TAKEUP_KD = 0.5
TAKEUP_MAX_SPEED_DEG_S = 30.0
STALL_WINDOW_S = 1.0
STALL_DEG = 0.3

# DM-side cable+spring stiffness [N·m/rad spool]: 04 stiff mid linear fits
# (hardware/best_for_pydrake/: dm03 16-08-22, dm04 16-54-37).
KS_NM_PER_RAD = {0x03: 0.448, 0x04: 0.418}
# Unloaded spring body length [m] (Meshcat viz / docs); dynamics use stretch only.
SPRING_L0_M = 0.04751

# CSV extras when Drake exo shadow is active (appended to 02 CSV_FIELDS).
DRAKE_SHADOW_FIELDS = (
    "drake_exo_net_elbow_nm",
    "drake_dm03_tau_mit_nm",
    "drake_dm04_tau_mit_nm",
    "drake_dm03_tau_ff_nm",
    "drake_dm04_tau_ff_nm",
    "drake_dm03_handoff_nm",
    "drake_dm04_handoff_nm",
    "drake_dm03_tension_nm",
    "drake_dm04_tension_nm",
)
