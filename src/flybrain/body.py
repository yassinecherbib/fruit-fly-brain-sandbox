from __future__ import annotations

from math import atan2

import numpy as np

from .contracts import BodyTelemetry, MotorCommand


class FlyGymVNCProxy:
    """FlyGym MuJoCo body driven only by forward/turn/stand-walk commands."""

    label = "FlyGym hybrid VNC/leg-pattern proxy"

    def __init__(self, *, seed: int = 0, physics_timestep_s: float = 0.0005) -> None:
        try:
            import mujoco as mj
            from flygym import Simulation
            from flygym.anatomy import BodySegment, ContactBodiesPreset
            from flygym.compose import FlatGroundWorld
            from flygym.utils.math import Rotation3D
            from flygym_demo.complex_terrain import (
                HybridTurningController,
                LocomotionAction,
                PreprogrammedSteps,
                apply_locomotion_action,
                make_locomotion_fly,
            )
        except ImportError as exc:
            raise RuntimeError("FlyGym 2.1 and its demo controllers are required") from exc

        fly = make_locomotion_fly(
            name="brain_controlled_fly", add_adhesion=True, colorize=True
        )
        fly.add_vision()
        world = FlatGroundWorld()
        threat_body = world.mjcf_root.worldbody.add_body(
            name="visual_threat_body", pos=[12.0, -20.0, 2.0]
        )
        threat_body.mocap = True
        threat_body.add_geom(
            name="visual_threat_geom",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[0.8, 0.0, 0.0],
            rgba=[0.04, 0.04, 0.04, 1.0],
            mass=0.0,
            contype=0,
            conaffinity=0,
        )
        world.add_fly(
            fly,
            [0, 0, 0.8],
            Rotation3D("quat", [1, 0, 0, 0]),
            bodysegs_with_ground_contact=ContactBodiesPreset.TIBIA_TARSUS_ONLY,
            add_ground_contact_sensors=False,
        )
        if not 0.0001 <= float(physics_timestep_s) <= 0.001:
            raise ValueError("physics timestep must be between 0.1 and 1.0 ms")
        simulation = Simulation(world, timestep=float(physics_timestep_s))
        steps = PreprogrammedSteps()
        dof_order = fly.get_actuated_jointdofs_order("position")
        controller = HybridTurningController(
            timestep=simulation.timestep,
            preprogrammed_steps=steps,
            output_dof_order=dof_order,
        )
        simulation.reset()
        controller.reset(seed=int(seed))
        initial = LocomotionAction(
            joint_angles=steps.default_pose_by_dof_order(dof_order),
            adhesion_onoff=np.ones(6, dtype=bool),
        )
        apply_locomotion_action(simulation, fly.name, initial)
        simulation.warmup()
        self._sim = simulation
        self._mj = mj
        self._fly = fly
        self._controller = controller
        self._apply = apply_locomotion_action
        self._observation_cls = __import__(
            "flygym_demo.complex_terrain", fromlist=["HybridControllerObservation"]
        ).HybridControllerObservation
        self._thorax_idx = fly.get_bodysegs_order().index(BodySegment("c_thorax"))
        threat_body_id = mj.mj_name2id(
            simulation.mj_model, mj.mjtObj.mjOBJ_BODY, "visual_threat_body"
        )
        self._threat_mocap_id = int(simulation.mj_model.body_mocapid[threat_body_id])
        self._threat_geom_id = int(
            mj.mj_name2id(
                simulation.mj_model, mj.mjtObj.mjOBJ_GEOM, "visual_threat_geom"
            )
        )
        position = self._position()
        self._last_position = position
        self._heading = 0.0

    @property
    def physics_timestep_s(self) -> float:
        return float(self._sim.timestep)

    def _position(self) -> np.ndarray:
        return np.asarray(
            self._sim.get_body_positions(self._fly.name)[self._thorax_idx], dtype=float
        )

    def telemetry(self, elapsed_s: float = 0.0) -> BodyTelemetry:
        position = self._position()
        delta = position[:2] - self._last_position[:2]
        speed = float(np.linalg.norm(delta) / elapsed_s) if elapsed_s > 0 else 0.0
        if np.linalg.norm(delta) > 1e-6:
            self._heading = atan2(float(delta[1]), float(delta[0]))
        self._last_position = position.copy()
        return BodyTelemetry(
            x_mm=float(position[0]),
            y_mm=float(position[1]),
            z_mm=float(position[2]),
            heading_rad=self._heading,
            speed_mm_s=speed,
            controller=self.label,
        )

    def step(self, command: MotorCommand, window_s: float) -> BodyTelemetry:
        if not command.brain_connected:
            left = right = 0.0
        elif command.gait == "stand":
            left = right = 0.0
        else:
            left = float(np.clip(command.forward - command.turn, 0.0, 1.2))
            right = float(np.clip(command.forward + command.turn, 0.0, 1.2))
        signal = np.array([left, right], dtype=float)
        steps = max(1, round(float(window_s) / self.physics_timestep_s))
        for _ in range(steps):
            observation = self._observation_cls.from_sim(self._sim, self._fly.name)
            action = self._controller.step(signal, observation)
            self._apply(self._sim, self._fly.name, action)
            self._sim.step()
        return self.telemetry(float(window_s))

    def capture_compound_eye(
        self, threat_x_mm: float, threat_y_mm: float, threat_size_deg: float
    ) -> np.ndarray:
        """Render the moving threat through FlyGym's two eye cameras."""

        self._sim.mj_data.mocap_pos[self._threat_mocap_id] = np.array(
            [float(threat_x_mm), float(threat_y_mm), 2.0]
        )
        radius_mm = float(np.clip(0.25 + threat_size_deg / 30.0, 0.25, 3.0))
        self._sim.mj_model.geom_size[self._threat_geom_id, 0] = radius_mm
        self._mj.mj_forward(self._sim.mj_model, self._sim.mj_data)
        return np.asarray(self._sim.get_raw_vision(self._fly.name), dtype=np.uint8)

    def close(self) -> None:
        self._sim.close()


class KinematicTestBody:
    """Explicit test-only body used by fast invariant tests, never live mode."""

    label = "test-only kinematic body"

    def __init__(self) -> None:
        self.x = self.y = self.heading = self.speed = 0.0

    def telemetry(self, elapsed_s: float = 0.0) -> BodyTelemetry:
        return BodyTelemetry(self.x, self.y, 0.8, self.heading, self.speed, self.label)

    def step(self, command: MotorCommand, window_s: float) -> BodyTelemetry:
        self.speed = command.forward * 10.0 if command.gait == "walk" else 0.0
        self.heading += command.turn * float(window_s)
        self.x += self.speed * np.cos(self.heading) * float(window_s)
        self.y += self.speed * np.sin(self.heading) * float(window_s)
        return self.telemetry(float(window_s))
