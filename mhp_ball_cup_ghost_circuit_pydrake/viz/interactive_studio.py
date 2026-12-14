"""Real-time PyDrake + Meshcat studio backend for MHP Passive-Wrist + Ball-Cup-Rail.

Runs a dedicated 50 Hz PyDrake/Meshcat simulation & visualization worker thread
with two seamless operating modes:
  - ``manual``: Interactive jogging via +Y rail IK slider, raw shoulder/elbow joint
    sliders (with live wrist-gap readout & 1-click IK snap), cup pendulum slider,
    and Damiao preload preview.
  - ``auto``: Continuous closed-loop PyDrake physics rollout running forward passes
    across the solenoid brake zone with online RBF Feedback-Error-Learning (FEL)
    and smooth minimum-jerk return strokes, plus real-time lighting/camera control.
"""

from __future__ import annotations

import copy
import threading
import time
from typing import Any

import numpy as np
from pydrake.all import (
    DiagramBuilder,
    Meshcat,
    MeshcatVisualizer,
    MeshcatVisualizerParams,
    RigidTransform,
    Simulator,
)

from actuators.pydrake_elbow_plant import motor_friction_nm
from ball_cup_plant.composite_plant import (
    WRIST_PIVOT_WORLD_0,
    build_mhp_ball_cup_plant,
    compute_arm_wrist_world,
    ik_arm_for_slider_y,
    make_dm_exo_twin,
    set_closed_loop_state,
)
from ball_cup_plant.demo_rollout import (
    DelayedState,
    DemoPassSpec,
    MhpRBFFeedforward,
    bump_zone_interval,
    cart_in_bump_zone,
    minjerk_y_profile,
    solenoid_brake_force,
)
from mhp_cable import (
    build_lower_cable_config,
    build_upper_cable_config,
    compute_passive_wrist_yaw_deg,
)
from viz.meshcat_demo import AnimatedMhpCableRig


CAMERA_PRESETS: dict[str, tuple[list[float], list[float]]] = {
    "iso": ([1.06, -0.60, 0.72], [0.36, 0.04, 0.16]),
    "springs": ([0.46, -0.34, 0.42], [0.20, -0.02, 0.19]),
    "wrist_cup": ([0.84, -0.28, 0.34], [0.56, 0.04, 0.14]),
    "elbow_top": ([0.28, -0.28, 0.72], [0.26, -0.04, 0.15]),
    "rail_side": ([1.12, 0.12, 0.24], [0.56, 0.12, 0.14]),
}

LIGHTING_PRESETS: dict[str, dict[str, Any]] = {
    "midnight": {
        "preset": "midnight",
        "top_color": "#162238",
        "bottom_color": "#090d16",
        "ambient": 0.72,
        "key": 1.35,
        "rim": 0.85,
        "fill": 0.65,
        "spot": 22.0,
        "azimuth_deg": 42.0,
        "elevation_m": 2.10,
        "shadows": True,
        "grid": True,
        "axes": False,
        "cables": True,
    },
    "daylight": {
        "preset": "daylight",
        "top_color": "#dbeafe",
        "bottom_color": "#94a3b8",
        "ambient": 0.88,
        "key": 1.45,
        "rim": 0.70,
        "fill": 0.80,
        "spot": 16.0,
        "azimuth_deg": 35.0,
        "elevation_m": 2.30,
        "shadows": True,
        "grid": True,
        "axes": False,
        "cables": True,
    },
    "warm": {
        "preset": "warm",
        "top_color": "#29201b",
        "bottom_color": "#120e0c",
        "ambient": 0.62,
        "key": 1.55,
        "rim": 1.05,
        "fill": 0.45,
        "spot": 28.0,
        "azimuth_deg": 58.0,
        "elevation_m": 1.95,
        "shadows": True,
        "grid": True,
        "axes": False,
        "cables": True,
    },
    "cyber": {
        "preset": "cyber",
        "top_color": "#0f172a",
        "bottom_color": "#1e1b4b",
        "ambient": 0.55,
        "key": 1.65,
        "rim": 1.40,
        "fill": 0.50,
        "spot": 32.0,
        "azimuth_deg": 125.0,
        "elevation_m": 2.20,
        "shadows": True,
        "grid": True,
        "axes": False,
        "cables": True,
    },
}


def _hex_to_rgb01(hex_str: str) -> list[float]:
    s = str(hex_str).strip().lstrip("#")
    if len(s) != 6:
        return [0.09, 0.13, 0.22]
    return [int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]


class InteractiveStudioEngine:
    """Thread-safe live PyDrake + Meshcat robotics studio engine."""

    _FWD_DURATION_S = 3.00
    _FWD_MOVE_S = 2.40
    _RET_DURATION_S = 1.60
    _RET_MOVE_S = 1.30

    def __init__(self, meshcat_port: int | None = 7091) -> None:
        self.dt = 0.002
        self.frame_dt = 0.020  # 50 Hz publish cadence

        if meshcat_port is not None:
            try:
                self.meshcat = Meshcat(port=int(meshcat_port))
            except RuntimeError:
                self.meshcat = Meshcat()
        else:
            self.meshcat = Meshcat()

        builder = DiagramBuilder()
        self.cp, builder = build_mhp_ball_cup_plant(
            time_step=self.dt, with_scene_graph=True, builder=builder
        )
        assert self.cp.scene_graph is not None
        vis_params = MeshcatVisualizerParams()
        vis_params.publish_period = self.frame_dt
        self.visualizer = MeshcatVisualizer.AddToBuilder(
            builder, self.cp.scene_graph.get_query_output_port(), self.meshcat, vis_params
        )
        self.diagram = builder.Build()

        self.lower_cfg = build_lower_cable_config()
        self.upper_cfg = build_upper_cable_config()
        self.cable_rig = AnimatedMhpCableRig(
            self.meshcat, self.lower_cfg, self.upper_cfg, bump_y=0.26, bump_width=0.045
        )

        # Control & lighting parameters (single lock guards state snapshot & command queue)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._cmd_queue: list[tuple[dict[str, Any], threading.Event]] = []

        self.mode: str = "manual"
        self.paused: bool = False
        self.ik_coupled: bool = True
        self.camera_preset: str = "iso"

        self.spec = DemoPassSpec()
        self.sim_speed: float = 1.0
        self.dtheta_deg: float = 4.50
        self.kd_esc: float = float(self.spec.kd_esc_nm_s_per_rad)
        self.dm_kd: float = float(self.spec.dm_kd_nm_s_per_rad)
        self.brake_N: float = float(self.spec.brake_N)
        self.bump_y_mm: float = float(self.spec.bump_y * 1000.0)
        self.lighting: dict[str, Any] = dict(LIGHTING_PRESETS["midnight"])

        # Manual targets (initialize smoothly at y_slider = 120 mm)
        q_init, ok = ik_arm_for_slider_y(0.120)
        if not ok:
            q_init = np.zeros(2, dtype=float)
        self._man_y_m: float = 0.120
        self._man_q1: float = float(q_init[0])
        self._man_q2: float = float(q_init[1])
        self._man_ball_rad: float = 0.0
        self._man_q2_prev: float = float(q_init[1])

        # Plant / simulator state (strictly owned by _worker_loop after start())
        self.sim: Simulator | None = None
        self.ctx = None
        self.pctx = None
        self.vctx = None
        self.ff = MhpRBFFeedforward()
        self.dm_exo = make_dm_exo_twin(
            np.deg2rad(self.dtheta_deg),
            ks_nm_per_rad=self.spec.ks_dm_nm_per_rad,
            dm_kp=self.spec.dm_kp,
            dm_kd=self.dm_kd,
            use_friction=True,
        )
        self.delay_buf = DelayedState(delay_s=self.spec.delay_s, dt=self.dt)
        self.rng = np.random.default_rng(100)
        self._ou_f: float = 0.0
        self._q_des_seed: tuple[float, float] = (float(q_init[0]), float(q_init[1]))

        # Autonomous pass/return state
        self._auto_phase: str = "forward"  # "forward" | "return"
        self._phase_t: float = 0.0
        self._pass_index: int = 1
        self._sim_time: float = 0.0
        self._pass_trace: dict[str, list[float]] = self._empty_pass_trace()
        self._pass_history: list[dict[str, Any]] = []

        self._init_simulator(y_slider=self._man_y_m, theta_ball=0.0)
        self._apply_lighting_to_meshcat()
        self._apply_camera_to_meshcat(self.camera_preset)
        self._publish_frame()

        self._state: dict[str, Any] = self._build_state_snapshot(y_des_m=self._man_y_m)

    @property
    def meshcat_url(self) -> str:
        return str(self.meshcat.web_url())

    @staticmethod
    def _empty_pass_trace() -> dict[str, list[float]]:
        return {k: [] for k in ("y_slider", "y_des", "q2_rad", "dq2_rad_s", "tau1_pd", "tau2_pd", "tau_assist", "ball_deg")}

    def run_forever(self) -> None:
        """Run the 50 Hz PyDrake + Meshcat loop on the caller thread (must match Meshcat's thread)."""
        self._worker_loop()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def enqueue_command(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Queue a UI control command and return the updated snapshot once applied."""
        done = threading.Event()
        with self._lock:
            self._cmd_queue.append((dict(payload), done))
        self._wake_event.set()
        done.wait(timeout=2.0)
        return self.get_state()

    def _init_simulator(self, *, y_slider: float, theta_ball: float) -> None:
        self.sim = Simulator(self.diagram)
        self.sim.set_publish_every_time_step(False)
        self.ctx = self.sim.get_mutable_context()
        self.ctx.SetTime(0.0)
        self.pctx = self.cp.plant.GetMyMutableContextFromRoot(self.ctx)
        self.vctx = self.visualizer.GetMyContextFromRoot(self.ctx)
        q_arm = set_closed_loop_state(
            self.cp,
            self.pctx,
            y_slider=float(np.clip(y_slider, -0.10, 0.42)),
            theta_ball=float(theta_ball),
            q_seed=self._q_des_seed,
        )
        self.cp.plant.get_actuation_input_port().FixValue(
            self.pctx, np.zeros(self.cp.plant.num_actuators())
        )
        self.cp.plant.get_applied_generalized_force_input_port().FixValue(
            self.pctx, np.zeros(self.cp.plant.num_velocities())
        )
        self.sim.Initialize()

        self.dm_exo = make_dm_exo_twin(
            float(np.deg2rad(self.dtheta_deg)),
            ks_nm_per_rad=self.spec.ks_dm_nm_per_rad,
            dm_kp=self.spec.dm_kp,
            dm_kd=float(self.dm_kd),
            use_friction=True,
        )
        self.dm_exo.reset(float(q_arm[1]), t0=0.0)
        # Settle preload cleanly at stationary equilibrium so t=0 tensions reflect dtheta
        for k_s in range(6):
            self.dm_exo.step(float(q_arm[1]), 0.0, self.dt, 0.002 * (k_s + 1), q_cmd=float(q_arm[1]), dq_cmd=0.0)
        self.delay_buf = DelayedState(delay_s=self.spec.delay_s, dt=self.dt)
        self._ou_f = 0.0
        self._q_des_seed = (float(q_arm[0]), float(q_arm[1]))

    def _apply_camera_to_meshcat(self, preset: str) -> None:
        if preset not in CAMERA_PRESETS:
            preset = "iso"
        cam, tgt = CAMERA_PRESETS[preset]
        self.camera_preset = preset
        self.meshcat.SetCameraPose(camera_in_world=cam, target_in_world=tgt)

    def _apply_lighting_to_meshcat(self) -> None:
        L = self.lighting
        mc = self.meshcat
        mc.SetProperty("/Background", "top_color", _hex_to_rgb01(L["top_color"]))
        mc.SetProperty("/Background", "bottom_color", _hex_to_rgb01(L["bottom_color"]))

        az = float(np.deg2rad(float(L["azimuth_deg"])))
        elev = float(L["elevation_m"])
        r_orbit = 2.10
        key_pos = [0.36 + r_orbit * float(np.cos(az)), r_orbit * float(np.sin(az)), elev]
        rim_pos = [0.36 - r_orbit * float(np.cos(az)), -r_orbit * float(np.sin(az)), max(0.6, 0.85 * elev)]
        spot_pos = [0.36 + 0.65 * float(np.cos(az)), 0.10 + 0.65 * float(np.sin(az)), max(0.8, elev)]

        mc.SetProperty("/Lights/AmbientLight/<object>", "intensity", float(L["ambient"]))
        mc.SetProperty("/Lights/FillLight/<object>", "intensity", float(L["fill"]))

        mc.SetProperty("/Lights/PointLightPositiveX/<object>", "intensity", float(L["key"]))
        mc.SetProperty("/Lights/PointLightPositiveX/<object>", "castShadow", bool(L["shadows"]))
        mc.SetTransform("/Lights/PointLightPositiveX", RigidTransform(key_pos))

        mc.SetProperty("/Lights/PointLightNegativeX/<object>", "intensity", float(L["rim"]))
        mc.SetProperty("/Lights/PointLightNegativeX/<object>", "castShadow", bool(L["shadows"]))
        mc.SetTransform("/Lights/PointLightNegativeX", RigidTransform(rim_pos))

        spot_i = float(L["spot"])
        mc.SetProperty("/Lights/SpotLight", "visible", spot_i > 0.05)
        mc.SetProperty("/Lights/SpotLight/<object>", "intensity", spot_i)
        mc.SetProperty("/Lights/SpotLight/<object>", "castShadow", bool(L["shadows"]))
        mc.SetTransform("/Lights/SpotLight", RigidTransform(spot_pos))

        mc.SetProperty("/Grid", "visible", bool(L["grid"]))
        mc.SetProperty("/Axes", "visible", bool(L["axes"]))
        self.cable_rig.set_cables_visible(bool(L["cables"]))

    def _apply_manual_pose(self, settle_dm: bool = True) -> None:
        assert self.pctx is not None
        if self.ik_coupled:
            y_m = float(np.clip(self._man_y_m, -0.10, 0.42))
            q_arm, ok = ik_arm_for_slider_y(y_m, q_seed=self._q_des_seed)
            if ok:
                self._man_q1 = float(q_arm[0])
                self._man_q2 = float(q_arm[1])
                self._q_des_seed = (self._man_q1, self._man_q2)
            self._man_y_m = y_m
        q = self.cp.plant.GetPositions(self.pctx).copy()
        v = np.zeros(self.cp.plant.num_velocities(), dtype=float)
        q[self.cp.q1_idx] = float(np.clip(self._man_q1, np.deg2rad(-65.0), np.deg2rad(90.0)))
        q[self.cp.q2_idx] = float(np.clip(self._man_q2, np.deg2rad(-85.0), np.deg2rad(65.0)))
        q[self.cp.y_idx] = float(np.clip(self._man_y_m, -0.10, 0.42))
        q[self.cp.theta_idx] = float(np.clip(self._man_ball_rad, np.deg2rad(-60.0), np.deg2rad(60.0)))
        self.cp.plant.SetPositions(self.pctx, q)
        self.cp.plant.SetVelocities(self.pctx, v)

        if settle_dm:
            dq2_est = float(np.clip((q[self.cp.q2_idx] - self._man_q2_prev) / self.frame_dt, -2.5, 2.5))
            self._man_q2_prev = float(q[self.cp.q2_idx])
            self.dm_exo.cc_rad = max(float(np.deg2rad(self.dtheta_deg)), 0.0)
            self.dm_exo.dm_kd = float(self.dm_kd)
            self.dm_exo.step(
                float(q[self.cp.q2_idx]),
                dq2_est,
                self.frame_dt,
                self._sim_time,
                q_cmd=float(q[self.cp.q2_idx]),
                dq_cmd=0.0,
            )

    def _process_command(self, cmd: dict[str, Any]) -> None:
        action = str(cmd.get("action", "")).strip()
        if action == "set_mode":
            target_mode = "auto" if cmd.get("mode") == "auto" else "manual"
            if target_mode == "manual" and self.mode != "manual":
                assert self.pctx is not None
                qv = self.cp.plant.GetPositions(self.pctx)
                self._man_q1 = float(qv[self.cp.q1_idx])
                self._man_q2 = float(qv[self.cp.q2_idx])
                self._man_y_m = float(qv[self.cp.y_idx])
                self._man_ball_rad = float(qv[self.cp.theta_idx])
                self._man_q2_prev = self._man_q2
                self.ik_coupled = True
                self.mode = "manual"
                self.paused = False
            elif target_mode == "auto" and self.mode != "auto":
                self.mode = "auto"
                self.paused = False
                self._auto_phase = "forward"
                self._phase_t = 0.0
                self._pass_trace = self._empty_pass_trace()
                self._init_simulator(y_slider=self.spec.y_start, theta_ball=0.0)
                self._sim_time = 0.0
        elif action == "jog_rail":
            self.mode = "manual"
            self.ik_coupled = True
            self._man_y_m = float(np.clip(float(cmd.get("y_mm", 120.0)) / 1000.0, -0.10, 0.42))
            self._apply_manual_pose()
        elif action == "jog_joints":
            self.mode = "manual"
            self.ik_coupled = False
            if "q1_deg" in cmd:
                self._man_q1 = float(np.deg2rad(np.clip(float(cmd["q1_deg"]), -60.0, 85.0)))
            if "q2_deg" in cmd:
                self._man_q2 = float(np.deg2rad(np.clip(float(cmd["q2_deg"]), -80.0, 60.0)))
            if "y_mm" in cmd:
                self._man_y_m = float(np.clip(float(cmd["y_mm"]) / 1000.0, -0.10, 0.42))
            self._apply_manual_pose()
        elif action == "jog_ball":
            self.mode = "manual"
            self._man_ball_rad = float(np.deg2rad(np.clip(float(cmd.get("ball_deg", 0.0)), -45.0, 45.0)))
            self._apply_manual_pose(settle_dm=False)
        elif action == "snap_ik":
            self.mode = "manual"
            self.ik_coupled = True
            self._apply_manual_pose()
        elif action == "home_pose":
            self.mode = "manual"
            self.ik_coupled = True
            self._man_y_m = 0.020
            self._man_ball_rad = 0.0
            self._apply_manual_pose()
        elif action == "flick_ball":
            assert self.pctx is not None
            if self.mode == "auto":
                vv = self.cp.plant.GetVelocities(self.pctx).copy()
                vv[self.cp.vtheta_idx] += 4.2
                self.cp.plant.SetVelocities(self.pctx, vv)
            else:
                self._man_ball_rad = float(np.deg2rad(22.0))
                self._apply_manual_pose(settle_dm=False)
        elif action == "set_params":
            if "paused" in cmd:
                self.paused = bool(cmd["paused"])
            if "dtheta_deg" in cmd:
                self.dtheta_deg = float(np.clip(float(cmd["dtheta_deg"]), 0.0, 10.0))
                self.dm_exo.cc_rad = float(np.deg2rad(self.dtheta_deg))
                if self.mode == "manual" and self.pctx is not None:
                    q2 = float(self.cp.plant.GetPositions(self.pctx)[self.cp.q2_idx])
                    self.dm_exo.reset(q2, t0=self._sim_time)
                    for k_s in range(6):
                        self.dm_exo.step(q2, 0.0, self.dt, self._sim_time + 0.002 * (k_s + 1), q_cmd=q2, dq_cmd=0.0)
            if "kd_esc" in cmd:
                self.kd_esc = float(np.clip(float(cmd["kd_esc"]), 0.0, 2.5))
            if "dm_kd" in cmd:
                self.dm_kd = float(np.clip(float(cmd["dm_kd"]), 0.0, 3.5))
                self.dm_exo.dm_kd = self.dm_kd
            if "brake_N" in cmd:
                self.brake_N = float(np.clip(float(cmd["brake_N"]), 0.0, 30.0))
            if "bump_y_mm" in cmd:
                self.bump_y_mm = float(np.clip(float(cmd["bump_y_mm"]), 80.0, 340.0))
            if "sim_speed" in cmd:
                self.sim_speed = float(np.clip(float(cmd["sim_speed"]), 0.25, 2.5))
        elif action == "apply_preset":
            presets = {
                "untuned": (0.55, 0.08, 0.20),
                "tuned": (4.50, 0.80, 1.50),
                "stiff": (7.50, 1.20, 2.10),
            }
            p_name = str(cmd.get("preset", "tuned"))
            if p_name in presets:
                dth, kesc, dmk = presets[p_name]
                self._process_command(
                    {"action": "set_params", "dtheta_deg": dth, "kd_esc": kesc, "dm_kd": dmk}
                )
        elif action == "reset_fel":
            self.ff = MhpRBFFeedforward()
            self._pass_history = []
            self._pass_index = 1
            if self.mode == "auto":
                self._auto_phase = "forward"
                self._phase_t = 0.0
                self._pass_trace = self._empty_pass_trace()
                self._init_simulator(y_slider=self.spec.y_start, theta_ball=0.0)
                self._sim_time = 0.0
        elif action == "set_lighting":
            preset = cmd.get("preset")
            if isinstance(preset, str) and preset in LIGHTING_PRESETS:
                self.lighting = dict(LIGHTING_PRESETS[preset])
            for key in (
                "top_color",
                "bottom_color",
                "ambient",
                "key",
                "rim",
                "fill",
                "spot",
                "azimuth_deg",
                "elevation_m",
                "shadows",
                "grid",
                "axes",
                "cables",
            ):
                if key in cmd:
                    self.lighting[key] = cmd[key]
                    if key in ("top_color", "bottom_color", "ambient", "key", "rim", "fill", "spot", "azimuth_deg", "elevation_m") and not preset:
                        self.lighting["preset"] = "custom"
            self._apply_lighting_to_meshcat()
        elif action == "set_camera":
            self._apply_camera_to_meshcat(str(cmd.get("preset", "iso")))

    def _step_auto(self) -> float:
        assert self.sim is not None and self.ctx is not None and self.pctx is not None
        bump_y = float(self.bump_y_mm) / 1000.0
        z_a, z_b = bump_zone_interval(bump_y, self.spec.bump_width)
        kp = np.array(self.spec.kp_arm, dtype=float)
        kd = np.array(self.spec.kd_arm, dtype=float)
        n_sub = max(1, min(int(round(self.frame_dt * self.sim_speed / self.dt)), 25))
        y_des = self.spec.y_start

        for _ in range(n_sub):
            if self._auto_phase == "forward":
                y_des = minjerk_y_profile(
                    self._phase_t, self.spec.y_start, self.spec.y_end, self._FWD_MOVE_S
                )
            else:
                y_des = minjerk_y_profile(
                    self._phase_t, self.spec.y_end, self.spec.y_start, self._RET_MOVE_S
                )

            qd_next, ok_ik = ik_arm_for_slider_y(y_des, q_seed=self._q_des_seed)
            if ok_ik:
                dqd = (qd_next - np.array(self._q_des_seed, dtype=float)) / self.dt
                self._q_des_seed = (float(qd_next[0]), float(qd_next[1]))
            else:
                qd_next = np.array(self._q_des_seed, dtype=float)
                dqd = np.zeros(2, dtype=float)

            qv = self.cp.plant.GetPositions(self.pctx)
            vv = self.cp.plant.GetVelocities(self.pctx)
            q1, q2 = float(qv[self.cp.q1_idx]), float(qv[self.cp.q2_idx])
            y_sl, th_b = float(qv[self.cp.y_idx]), float(qv[self.cp.theta_idx])
            dq1, dq2, vy_sl = float(vv[self.cp.v1_idx]), float(vv[self.cp.v2_idx]), float(vv[self.cp.vy_idx])

            q_del, v_del = self.delay_buf.push(np.array([q1, q2]), np.array([dq1, dq2]))
            tau_pd = kp * (qd_next - q_del) + kd * (dqd - v_del)
            in_z = cart_in_bump_zone(y_sl, z_a, z_b)
            tau_ff = (
                self.ff(q2, dq2)
                if (self._auto_phase == "forward" and 0.04 < y_sl < 0.34)
                else np.zeros(2, dtype=float)
            )
            tau_vol = tau_pd + tau_ff
            if self.spec.motor_noise_sigma > 0.0:
                tau_vol = tau_vol + self.spec.motor_noise_sigma * np.abs(tau_vol) * self.rng.standard_normal(2)

            tau_exo = self.dm_exo.step(
                q2, dq2, self.dt, self._sim_time, q_cmd=float(qd_next[1]), dq_cmd=float(dqd[1])
            )
            snap = self.dm_exo.snapshot()
            t03, t04 = float(snap["dm03_tension_nm"]), float(snap["dm04_tension_nm"])
            tau_wrap_fric = -float(self.spec.mu_pulley_wrap) * (t03 + t04) * float(np.tanh(dq2 / 0.05))
            tau_ak_esc = float(self.kd_esc) * (float(dqd[1]) - dq2)
            tau_ak_fric = motor_friction_nm(
                float(tau_vol[1]),
                dq2,
                tau_c=0.06,
                tau_s=0.08,
                b_visc=self.cp.overlay.b_visc,
                dq_stick=self.cp.overlay.dq_stick,
            )

            u_act = np.zeros(self.cp.plant.num_actuators(), dtype=float)
            u_act[self.cp.act_q1_idx] = float(np.clip(tau_vol[0], -28.0, 28.0))
            u_act[self.cp.act_q2_idx] = float(
                np.clip(tau_vol[1] + tau_ak_esc - tau_ak_fric + tau_exo + tau_wrap_fric, -24.0, 24.0)
            )
            self.cp.plant.get_actuation_input_port().FixValue(self.pctx, u_act)

            if self._auto_phase == "forward":
                self._ou_f = (
                    self._ou_f
                    - 8.0 * self._ou_f * self.dt
                    + self.spec.ou_force_sigma_N * np.sqrt(self.dt) * float(self.rng.standard_normal())
                )
                f_brk = solenoid_brake_force(
                    y_sl, vy_sl, z_a, z_b, normal_N=self.brake_N, mu=self.spec.brake_mu, viscous=self.spec.brake_viscous
                )
                if in_z and self.spec.divergent_k != 0.0:
                    f_brk += float(self.spec.divergent_k) * (y_sl - bump_y)
                f_rail = f_brk + self._ou_f
            else:
                f_rail = 0.0

            gen_f = np.zeros(self.cp.plant.num_velocities(), dtype=float)
            gen_f[self.cp.vy_idx] = float(f_rail)
            self.cp.plant.get_applied_generalized_force_input_port().FixValue(self.pctx, gen_f)

            self.sim.AdvanceTo(float(self.ctx.get_time()) + self.dt)
            self._sim_time += self.dt
            self._phase_t += self.dt

            if self._auto_phase == "forward":
                self._pass_trace["y_slider"].append(y_sl)
                self._pass_trace["y_des"].append(y_des)
                self._pass_trace["q2_rad"].append(q2)
                self._pass_trace["dq2_rad_s"].append(dq2)
                self._pass_trace["tau1_pd"].append(float(tau_pd[0]))
                self._pass_trace["tau2_pd"].append(float(tau_pd[1]))
                self._pass_trace["tau_assist"].append(float(tau_exo + tau_ak_esc))
                self._pass_trace["ball_deg"].append(float(np.degrees(th_b)))

                if self._phase_t >= self._FWD_DURATION_S:
                    tr = self._pass_trace
                    log = {k: np.asarray(v, dtype=float) for k, v in tr.items()}
                    log["peak_ball_deg"] = float(np.max(np.abs(log["ball_deg"]))) if len(log["ball_deg"]) else 0.0
                    in_m = (log["y_slider"] >= z_a) & (log["y_slider"] <= z_b)
                    rmse_mm = (
                        float(np.sqrt(np.mean(((log["y_slider"] - log["y_des"])[in_m] * 1000.0) ** 2)))
                        if np.any(in_m)
                        else 0.0
                    )
                    learned = self.ff.learn_from_pass(log)
                    self._pass_history.append(
                        {
                            "pass": int(self._pass_index),
                            "peak_ball_deg": round(log["peak_ball_deg"], 2),
                            "zone_rmse_mm": round(rmse_mm, 2),
                            "fel_updated": bool(learned),
                        }
                    )
                    if len(self._pass_history) > 12:
                        self._pass_history = self._pass_history[-12:]
                    self._auto_phase = "return"
                    self._phase_t = 0.0
            else:
                if self._phase_t >= self._RET_DURATION_S:
                    self._pass_index += 1
                    self._auto_phase = "forward"
                    self._phase_t = 0.0
                    self._pass_trace = self._empty_pass_trace()

        return y_des

    def _publish_frame(self) -> None:
        assert self.pctx is not None and self.vctx is not None
        qv = self.cp.plant.GetPositions(self.pctx)
        q1, q2 = float(qv[self.cp.q1_idx]), float(qv[self.cp.q2_idx])
        y_sl = float(qv[self.cp.y_idx])
        bump_y = float(self.bump_y_mm) / 1000.0
        z_a, z_b = bump_zone_interval(bump_y, self.spec.bump_width)
        in_z = cart_in_bump_zone(y_sl, z_a, z_b)
        snap = self.dm_exo.snapshot()

        self.cable_rig.update(
            q1,
            q2,
            stretch_dm03_rad=float(snap["dm03_stretch_rad"]),
            stretch_dm04_rad=float(snap["dm04_stretch_rad"]),
            slack_dm03=bool(snap["dm03_slack"] > 0.5),
            slack_dm04=bool(snap["dm04_slack"] > 0.5),
            bump_y=bump_y,
            in_zone=in_z,
            time_in_recording=None,
        )
        self.visualizer.ForcedPublish(self.vctx)

    def _build_state_snapshot(self, y_des_m: float) -> dict[str, Any]:
        assert self.pctx is not None
        qv = self.cp.plant.GetPositions(self.pctx)
        vv = self.cp.plant.GetVelocities(self.pctx)
        q1, q2 = float(qv[self.cp.q1_idx]), float(qv[self.cp.q2_idx])
        y_sl, th_b = float(qv[self.cp.y_idx]), float(qv[self.cp.theta_idx])
        vy_sl = float(vv[self.cp.vy_idx])

        target_wrist = np.array([WRIST_PIVOT_WORLD_0[0], WRIST_PIVOT_WORLD_0[1] + y_sl], dtype=float)
        wrist_gap_mm = float(np.linalg.norm(compute_arm_wrist_world(q1, q2) - target_wrist)) * 1000.0

        bump_y = float(self.bump_y_mm) / 1000.0
        z_a, z_b = bump_zone_interval(bump_y, self.spec.bump_width)
        in_z = cart_in_bump_zone(y_sl, z_a, z_b)
        snap = self.dm_exo.snapshot()

        return {
            "mode": self.mode,
            "paused": bool(self.paused),
            "ik_coupled": bool(self.ik_coupled),
            "auto_phase": self._auto_phase if self.mode == "auto" else "manual",
            "pass_index": int(self._pass_index),
            "sim_time": round(float(self._sim_time), 3),
            "meshcat_url": self.meshcat_url,
            "camera_preset": self.camera_preset,
            "y_mm": round(y_sl * 1000.0, 2),
            "y_des_mm": round(float(y_des_m) * 1000.0, 2),
            "vy_mm_s": round(vy_sl * 1000.0, 1),
            "q1_deg": round(float(np.degrees(q1)), 2),
            "q2_deg": round(float(np.degrees(q2)), 2),
            "wrist_yaw_deg": round(float(compute_passive_wrist_yaw_deg(q1, q2)), 2),
            "wrist_gap_mm": round(wrist_gap_mm, 3),
            "ball_deg": round(float(np.degrees(th_b)), 2),
            "in_brake_zone": bool(in_z),
            "dm03_tension_nm": round(float(snap["dm03_tension_nm"]), 3),
            "dm04_tension_nm": round(float(snap["dm04_tension_nm"]), 3),
            "dm03_slack": bool(snap["dm03_slack"] > 0.5),
            "dm04_slack": bool(snap["dm04_slack"] > 0.5),
            "dtheta_deg": round(float(self.dtheta_deg), 2),
            "kd_esc": round(float(self.kd_esc), 2),
            "dm_kd": round(float(self.dm_kd), 2),
            "brake_N": round(float(self.brake_N), 1),
            "bump_y_mm": round(float(self.bump_y_mm), 1),
            "sim_speed": round(float(self.sim_speed), 2),
            "lighting": copy.deepcopy(self.lighting),
            "pass_history": copy.deepcopy(self._pass_history),
        }

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            with self._lock:
                cmds = self._cmd_queue
                self._cmd_queue = []

            for cmd, _ in cmds:
                try:
                    self._process_command(cmd)
                except Exception as exc:
                    print(f"[studio_engine] command error: {exc}", flush=True)

            y_des = self._man_y_m
            if self.mode == "auto" and not self.paused:
                y_des = self._step_auto()
            elif self.mode == "manual" and not self.paused:
                self._sim_time += self.frame_dt

            self._publish_frame()
            snapshot = self._build_state_snapshot(y_des_m=y_des)
            with self._lock:
                self._state = snapshot

            for _, done in cmds:
                done.set()

            elapsed = time.perf_counter() - t0
            rem = self.frame_dt - elapsed
            if rem > 0.001 and not self._stop_event.is_set():
                self._wake_event.wait(timeout=rem)
                self._wake_event.clear()
