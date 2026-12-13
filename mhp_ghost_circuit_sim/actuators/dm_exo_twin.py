"""Damiao exo spool twin for elbow_low_tension Meshcat 06.

Models each DM like the AK60 twin: MIT + Karnopp friction + cable spring load,
then maps cable tension to elbow torque (antagonistic).

Plant numbers (sources):
  - Inertia: ``low_tension_damiao/config/plant_calibration_splits_dm_*.json``
    J = N^2 Jr + J_spool with N=10, Jr=3e-5, J_spool=5e-5 → 0.00305
  - Cable ks: stiff-spring mid linear fits from ``04`` HW
    ``data/.../hardware/best_for_pydrake/`` (DM03≈0.45, DM04≈0.42);
    older 02 mid-fits were 0.85 / 0.52
  - In-rig Coulomb (higher than free-spool sysid): take-up notes in 02
    DM03 ~0.35-0.40, DM04 ~0.15-0.20 N·m — defaults below sit in that band
  - Free-spool sysid (reference only): DM03 tau_c~0.13 tau_s~0.21; DM04 tau_c~0.11 tau_s~0.16
  - Asymmetry: hardware track shows a unilateral ~0.7° reel-in lag (PD bias keeps
    measured τ preload-signed even while paying out). Twin uses higher Coulomb when
    moving in the reel/preload sense than when paying out, plus a small constant
    unreeling hold load (``tau_hold_nm``) so that lag does not reverse on payout.

Kinematics / control match transparent follow (02)::

    q_exo* = q_exo,c - s*b + k*(q_el - q_el,c)
    stretch = s*(q_exo - q_exo,c) - k*(q_el - q_el,c)   [rad]
    dT = ks * max(stretch, 0)     # unilateral: slack below contact → T=0
    tau_el,i = -g_i * dT_i
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal


def _sign_preload(motor_id: int) -> float:
    return 1.0 if int(motor_id) == 0x03 else -1.0


def _geometry_g(motor_id: int) -> float:
    # SimArm / effort plot: g03=+1, g04=−1 → τ_el = −g·ΔT
    return 1.0 if int(motor_id) == 0x03 else -1.0


FricFfMode = Literal["signed", "preload"]
DmFollowMode = Literal["transparent", "cocontract"]


@dataclass(frozen=True)
class DmMotorPlant:
    motor_id: int
    gear_ratio: float = 10.0
    J_rotor: float = 3.0e-5
    J_spool: float = 5.0e-5
    # Coulomb while moving in reel/preload sense (sign(dq)==s)
    tau_c: float = 0.35
    tau_s: float = 0.40
    # Coulomb while paying out (sign(dq)==−s). Lower → PD reel-in bias survives payout.
    # Breakaway must stay above DmExoTwin.tau_hold_nm or the spool creeps at rest.
    tau_c_pay: float = 0.02
    tau_s_pay: float = 0.10
    b_visc: float = 0.0
    dq_stick: float = 0.03
    ks: float = 0.448
    bs_cable: float = 0.0  # series cable/dashpot damping [N*m*s/rad]; acts ONLY when taut (T >= 0)
    k_follow: float = -1.0
    source: str = "datasheet+cad+inrig"

    @property
    def J(self) -> float:
        n = float(self.gear_ratio)
        return n * n * float(self.J_rotor) + float(self.J_spool)

    @property
    def s(self) -> float:
        return _sign_preload(self.motor_id)

    @property
    def g(self) -> float:
        return _geometry_g(self.motor_id)

    def banner(self) -> str:
        return (
            f"DM{self.motor_id:02d}  J={self.J:.5f}  "
            f"τ_c,reel={self.tau_c:.3f}/{self.tau_s:.3f}  "
            f"τ_c,pay={self.tau_c_pay:.3f}/{self.tau_s_pay:.3f}  "
            f"ks={self.ks:.3f}  s={self.s:+.0f}  g={self.g:+.0f}  "
            f"k_follow={self.k_follow:g}  [{self.source}]"
        )


# In-rig defaults. ks from 04 stiff-spring mid fits (best_for_pydrake/); friction from 02.
DEFAULT_DM_PLANTS: dict[int, DmMotorPlant] = {
    0x03: DmMotorPlant(
        0x03, tau_c=0.30, tau_s=0.40, tau_c_pay=0.02, tau_s_pay=0.10,
        ks=0.448, k_follow=-1.0,
        source="04 best_for_pydrake dm03_2026-11-04_16-08-22 (linear k1) + 02 in-rig friction",
    ),
    0x04: DmMotorPlant(
        0x04, tau_c=0.20, tau_s=0.22, tau_c_pay=0.02, tau_s_pay=0.10,
        ks=0.418, k_follow=-1.0,
        source="04 best_for_pydrake dm04_2026-11-04_16-54-37 (linear k1) + 02 in-rig friction",
    ),
}


def dm_friction_nm(
    tau_applied: float,
    dq: float,
    *,
    tau_c: float,
    tau_s: float,
    b_visc: float = 0.0,
    dq_stick: float = 0.03,
    s_preload: float = 1.0,
    tau_c_pay: float | None = None,
    tau_s_pay: float | None = None,
) -> float:
    """Karnopp friction at the Damiao spool (optional reel/payout asymmetry).

    When ``tau_c_pay`` is set, Coulomb uses ``tau_c`` while moving in the preload
    reel sense (``sign(dq)==sign(s)``) and ``tau_c_pay`` while paying out.
    """
    tc_reel = float(tau_c)
    ts_reel = float(tau_s)
    tc_pay = tc_reel if tau_c_pay is None else float(tau_c_pay)
    ts_pay = ts_reel if tau_s_pay is None else float(tau_s_pay)
    if tc_reel <= 0.0 and ts_reel <= 0.0 and tc_pay <= 0.0 and ts_pay <= 0.0 and b_visc == 0.0:
        return 0.0
    s = 1.0 if float(s_preload) >= 0.0 else -1.0
    if abs(dq) < dq_stick:
        # Breakaway level follows the direction the applied torque would move the spool.
        if tau_applied * s >= 0.0:
            ts = max(ts_reel, tc_reel)
        else:
            ts = max(ts_pay, tc_pay)
        if abs(tau_applied) <= ts:
            return float(tau_applied)
        return math.copysign(ts, tau_applied)
    # Sliding: pick Coulomb by motion vs preload sense.
    if dq * s >= 0.0:
        tc = tc_reel
    else:
        tc = tc_pay
    return float(tc) * math.tanh(dq / 0.05) + float(b_visc) * dq


@dataclass
class DmSpoolState:
    plant: DmMotorPlant
    q: float = 0.0
    dq: float = 0.0
    q_c: float = 0.0
    q_el_c: float = 0.0
    handoff: float = 0.0
    tau_mit: float = 0.0
    tau_fric: float = 0.0
    tau_ff: float = 0.0
    tension: float = 0.0
    stretch: float = 0.0
    slack: bool = False
    q_des: float = 0.0
    dq_des: float = 0.0
    tau_el: float = 0.0


@dataclass
class DmExoTwin:
    """Two antagonistic Damiao spools + transparent elbow follow."""

    plants: dict[int, DmMotorPlant] = field(
        default_factory=lambda: dict(DEFAULT_DM_PLANTS))
    dm_kp: float = 15.0
    dm_kd: float = 1.0
    fric_nm: float = 0.15
    # Extra constant preload FF (on top of 02 signed tanh). 0 = match 02 command.
    fric_bias_nm: float = 0.0
    # signed: 02 law  fric_nm·tanh(dq*)
    # preload: s·|fric_nm·tanh(dq*)|  (always reel sense when moving)
    fric_ff_mode: FricFfMode = "signed"
    # Constant spool load in the unreeling sense (plant). Forces a unilateral
    # reel-in lag / PD bias like HW (~0.7° → ~0.2 N·m). 0 disables.
    # 0.08 matched PASS run co-contraction means (06_013); 0.12 slightly high.
    tau_hold_nm: float = 0.08
    backoff_deg: float = 0.5
    backoff_ramp_s: float = 0.5
    handoff_ramp_nm_s: float = 0.3
    fric_smooth_deg_s: float = 0.5
    use_friction: bool = True
    use_asymmetric_friction: bool = True
    # Tension-only cable spring (matches dry_plant SoftCablePlant): T=0 when slack.
    unilateral: bool = True
    # Co-contraction wrap [rad]: spool commanded / initialized to ``q = s·θ``
    # so each cable starts (and stays) stretched by ~θ before the elbow moves.
    # 0 = no extra wrap. Per-motor overrides (cc03/cc04) fall back to ``cc_rad``.
    cc_rad: float = 0.0
    cc03_rad: float | None = None
    cc04_rad: float | None = None
    # transparent: spool setpoint tracks measured elbow (encoder q2).
    # cocontract: spool setpoint tracks desired elbow q2* (plus s·θ).
    # Cable stretch is always vs the measured elbow.
    follow_mode: DmFollowMode = "transparent"
    substeps: int = 4
    states: dict[int, DmSpoolState] = field(default_factory=dict)
    t0: float = 0.0

    def cc_for(self, motor_id: int) -> float:
        mid = int(motor_id)
        if mid == 0x03 and self.cc03_rad is not None:
            return float(self.cc03_rad)
        if mid == 0x04 and self.cc04_rad is not None:
            return float(self.cc04_rad)
        return float(self.cc_rad)

    def reset(
        self,
        q_el_rad: float,
        *,
        handoff03: float = 0.0,
        handoff04: float = 0.0,
        t0: float = 0.0,
    ) -> None:
        """Assume cables just at contact at current elbow; relative spool zeros."""
        self.t0 = float(t0)
        self.states = {}
        handoffs = {0x03: float(handoff03), 0x04: float(handoff04)}
        for mid, plant in self.plants.items():
            # Pre-wrap in the reel sense so stretch = s·(q − q_c) = θ at contact.
            theta = self.cc_for(mid)
            q0 = float(plant.s) * theta
            st = DmSpoolState(plant=plant, q=q0, dq=0.0, q_c=0.0,
                              q_el_c=float(q_el_rad), handoff=abs(handoffs.get(mid, 0.0)))
            self.states[mid] = st

    def _fric_ff(self, st: DmSpoolState) -> float:
        p = st.plant
        mag = self.fric_nm * math.tanh(
            st.dq_des / max(1e-6, math.radians(self.fric_smooth_deg_s)))
        if self.fric_ff_mode == "preload":
            fric_cmd = p.s * abs(mag)
        else:
            fric_cmd = mag
        return p.s * st.handoff + p.s * float(self.fric_bias_nm) + fric_cmd

    def _mit(self, st: DmSpoolState, q_el: float, dq_el: float, t_now: float) -> None:
        p = st.plant
        age = max(0.0, float(t_now) - self.t0)
        backoff = math.radians(self.backoff_deg) * min(
            1.0, age / max(1e-6, self.backoff_ramp_s))
        # q_exo* = q_c − s·b + k·(q_el − q_el,c) + s·θ_cc
        # θ_cc pulls both cables in (SFIL co-contraction offset); 0 = transparent.
        st.q_des = (
            st.q_c
            - p.s * backoff
            + p.k_follow * (q_el - st.q_el_c)
            + p.s * self.cc_for(p.motor_id)
        )
        st.dq_des = p.k_follow * dq_el
        st.tau_ff = self._fric_ff(st)
        st.tau_mit = (
            self.dm_kp * (st.q_des - st.q)
            + self.dm_kd * (st.dq_des - st.dq)
            + st.tau_ff
        )

    def step(
        self,
        q_el: float,
        dq_el: float,
        dt: float,
        t_now: float,
        *,
        q_cmd: float | None = None,
        dq_cmd: float | None = None,
    ) -> float:
        """Advance both spools; return net elbow torque from cables [N·m].

        ``q_el`` is the measured elbow (encoder). Stretch is always against it.
        Setpoint ``q_exo*`` uses ``q_el`` in transparent mode and ``q_cmd``
        (desired elbow) in cocontract mode. ``dq_el`` / ``dq_cmd`` feed
        ``dq_exo* = k·dq``.
        """
        if not self.states:
            self.reset(q_el, t0=t_now)
        if self.follow_mode == "cocontract":
            q_ref = float(q_el if q_cmd is None else q_cmd)
            dq_ref = float(dq_el if dq_cmd is None else dq_cmd)
        else:
            q_ref = float(q_el)
            dq_ref = float(dq_el)
        h = float(dt) / max(1, int(self.substeps))
        tau_el_net = 0.0
        for _ in range(max(1, int(self.substeps))):
            tau_el_net = 0.0
            for mid, st in self.states.items():
                p = st.plant
                # Fade handoff each microstep
                st.handoff = max(
                    0.0, st.handoff - self.handoff_ramp_nm_s * h)
                self._mit(st, q_ref, dq_ref, t_now)
                # Stretch vs contact (02 observe): s·(Δq_exo − k·Δq_el); >0 = tighter
                stretch = p.s * (
                    (st.q - st.q_c) - p.k_follow * (q_el - st.q_el_c)
                )
                stretch_dot = p.s * (st.dq - p.k_follow * dq_el)
                st.stretch = float(stretch)
                raw_tension = float(p.ks) * float(stretch) + float(p.bs_cable) * float(stretch_dot)
                if self.unilateral:
                    # Unilateral cable cannot push: slack whenever extension <= 0 or net pull <= 0.
                    st.slack = (stretch <= 0.0) or (raw_tension <= 0.0)
                    st.tension = 0.0 if st.slack else raw_tension
                else:
                    st.slack = False
                    st.tension = raw_tension
                # Cable load on spool (02 SimArm: drive -= s·tension)
                # + s·tau_hold: constant unreeling load → PD stays preload-signed
                tau_cable = p.s * st.tension
                tau_hold = p.s * float(self.tau_hold_nm)
                drive = st.tau_mit - tau_cable - tau_hold
                if self.use_friction:
                    if self.use_asymmetric_friction:
                        st.tau_fric = dm_friction_nm(
                            drive, st.dq,
                            tau_c=p.tau_c, tau_s=p.tau_s,
                            b_visc=p.b_visc, dq_stick=p.dq_stick,
                            s_preload=p.s,
                            tau_c_pay=p.tau_c_pay, tau_s_pay=p.tau_s_pay,
                        )
                    else:
                        st.tau_fric = dm_friction_nm(
                            drive, st.dq,
                            tau_c=p.tau_c, tau_s=p.tau_s,
                            b_visc=p.b_visc, dq_stick=p.dq_stick,
                        )
                else:
                    st.tau_fric = 0.0
                if (self.use_friction and abs(st.dq) < p.dq_stick
                        and st.tau_fric == drive):
                    # Stuck: friction absorbs drive and holds the spool still.
                    st.dq = 0.0
                    ddq = 0.0
                else:
                    ddq = (drive - st.tau_fric) / max(1e-9, p.J)
                    st.dq += h * ddq
                st.q += h * st.dq
                st.tau_el = -p.g * st.tension
                tau_el_net += st.tau_el
        return float(tau_el_net)

    def snapshot(self) -> dict[str, Any]:
        out: dict[str, Any] = {"exo_net_elbow_nm": 0.0}
        net = 0.0
        for mid, st in self.states.items():
            k = f"dm{mid:02d}_"
            out.update({
                k + "q_deg": math.degrees(st.q),
                k + "dq_deg_s": math.degrees(st.dq),
                k + "q_des_deg": math.degrees(st.q_des),
                k + "dq_des_deg_s": math.degrees(st.dq_des),
                k + "tau_mit_nm": st.tau_mit,
                k + "tau_fric_nm": st.tau_fric,
                k + "tau_ff_nm": st.tau_ff,
                k + "tension_nm": st.tension,
                k + "stretch_rad": float(st.stretch),
                k + "slack": float(1.0 if st.slack else 0.0),
                k + "tau_el_nm": st.tau_el,
                k + "handoff_nm": st.handoff,
            })
            net += st.tau_el
        out["exo_net_elbow_nm"] = net
        out["dm_unilateral"] = float(1.0 if self.unilateral else 0.0)
        return out
