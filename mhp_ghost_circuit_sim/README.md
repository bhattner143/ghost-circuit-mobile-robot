# MHP-Exo + Cup-Ball-Rail Brake — Fokker–Planck Ghost Circuit Simulator

Standalone PyDrake simulation package combining:
1. **Latest SolidCraft v3 MHP 2-DOF Manipulator** (copied from `sfil_arm_mhp`):
   - **Shoulder (`jt_upper_base`):** directly driven revolute joint.
   - **Elbow (`jt_lower_upper`):** rigid AK60 single-cable drive loop (**no spring in the AK60 elbow**; reflected AK60 rotor inertia welded to `lower_arm`).
   - **Antagonistic Exoskeleton (`actuators/dm_exo_twin.py`):** two Damiao motors (`DM03`, `DM04`) pulling unilateral cables in series with coil springs (`T = max(0, k_s * stretch + b_s * stretch_dot)` when taut, `T = 0` when slack).
2. **World-Y Cup-Cart-Pendulum + Solenoid Rubber Brake** (adapted from `tuning-sim`):
   - 3D golden cup (`cup.obj`) coupled to the MHP end-effector via `MultibodyPlant.AddBallConstraint`, carrying an underdamped hanging ball pendulum (`2.56 Hz`) across a mid-rail solenoid rubber brake zone.
   - **Learnable World:** fixed brake location (`y = 0.27 m`) & resistive amplitude (`13.5 N`).
   - **Unlearnable World (Section-10 Control Test):** brake location, amplitude, and sign randomly redrawn on every pass.
3. **Particle-FPK Ghost Circuit Learner (`fpk_learner/ghost_circuit_mhp.py`):**
   - Implements **Formulation 2 (Algorithm 2: Particle-FPK with Common Random Numbers)** minimizing Prof. Thrish's objective:
     `J(theta) = [Stability + Cup-Spill Barrier] + [FEL Speed of Learning + Arm-Alone Retention Probe] + [Cable Tension Effort]`.

## Quick Start

```bash
# 1. Run full Particle-FPK synthesis, 24-seed control audit, figures & 3D Meshcat HTML build
/opt/anaconda3/envs/pydrake_sfil/bin/python scripts/run_fpk_mhp_experiment.py

# 2. Launch Web HTTP Dashboard (interactive 2D replay + embedded 3D Meshcat + all plots)
/opt/anaconda3/envs/pydrake_sfil/bin/python scripts/serve_web_dashboard.py --port 8080

# 3. Stream live 3D PyDrake Meshcat CAD simulation over HTTP
/opt/anaconda3/envs/pydrake_sfil/bin/python scripts/viz_meshcat_3d.py --preset learned --hold-server
/opt/anaconda3/envs/pydrake_sfil/bin/python scripts/viz_meshcat_3d.py --preset untuned --hold-server
```
