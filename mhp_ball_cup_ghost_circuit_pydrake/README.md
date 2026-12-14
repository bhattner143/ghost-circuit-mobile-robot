# MHP Ball-Cup-Rail Ghost Circuit PyDrake Simulation

Standalone PyDrake closed-loop simulation built directly from the SolidCraft CAD assembly with the **MHP Passive Wrist**, aligned **exosleeve_elbow_spool_v2**, and **+Y 2020 V-Slot cup-rail**.

## Architecture (`CAD/` -> `plant/` -> PyDrake Closed Loop)
1. **Open-Tree URDF Export (`CAD/arm_rail_cup_open_tree.solidcraft` -> `plant/mhp_ball_cup_rail_obj.urdf`):**
   - `jt_passive_wrist` is suppressed in the URDF export so SolidCraft exports a clean 4-link spanning tree:
     - `base_link_aka_shoulder_transmission`
     - `upper_arm` (`jt_upper_base`, revolute `+Z`)
     - `lower_arm` (`jt_lower_upper`, revolute `+Z`, including `wrist_stator_housing` + aligned white `exosleeve_elbow_spool_v2`)
     - `cup_gantry` (`slider_jt`, prismatic `+Y`, including 2020 carriage, black post, white cup, shield & `wrist_post_rotor`)
2. **Closed-Loop Constraint & Ball Pendulum (`ball_cup_plant/composite_plant.py`):**
   - Closes the loop in PyDrake at the passive wrist center `[0.507390, -0.037126, 0.164900] m` using `MultibodyPlant.AddBallConstraint`.
   - Mounts a 1-DOF hanging pendulum ball (`cup_ball_pendulum`) inside the real white CAD cup centered at `[0.661420, -0.037126, 0.142180] m`.
3. **Actuators, Springs & Cable Routing (`actuators/`, `cable/`, `mhp_cable/`):**
   - Rigid AK60 elbow drive (`apply_ak60_elbow_rotor`, NO AK60 spring) + orange/purple 10-piece cable routing.
   - Antagonistic Damiao DM03/DM04 motors (`DmExoTwin`) with pure unilateral coil springs (`T = ks * max(stretch, 0)`) and animated 12-coil springs on yellow/blue spool cables (`mhp_cable/cad_kinematics.py`).

## Running the Demo & Web Visualizer
```bash
/opt/anaconda3/envs/pydrake_sfil/bin/python scripts/run_demo_sim.py
/opt/anaconda3/envs/pydrake_sfil/bin/python scripts/serve_demo_viz.py --port 8091
```
Then open `http://127.0.0.1:8091/index.html`.
