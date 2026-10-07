from __future__ import annotations

from math import atan2

import numpy as np

from .contracts import BodyTelemetry, MotorCommand


class FlyGymVNCProxy:
    """FlyGym MuJoCo body driven only by forward/turn/stand-walk commands."""

    label = "FlyGym hybrid VNC/leg-pattern proxy"

    def __init__(
        self,
        *,
        seed: int = 0,
        physics_timestep_s: float = 0.0001,
        allow_experimental_physics_timestep: bool = False,
        vision_render_height_px: int | None = None,
        vision_render_width_px: int | None = None,
        allow_experimental_vision_resolution: bool = False,
    ) -> None:
        try:
            import mujoco as mj
            from flygym import Simulation
            from flygym.anatomy import BodySegment, ContactBodiesPreset
            from flygym.compose import FlatGroundWorld
            from flygym.utils.math import Rotation3D
            from flygym.vision.retina import Retina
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
        if not 0.0001 <= float(physics_timestep_s) <= 0.002:
            raise ValueError("physics timestep must be between 0.1 and 2.0 ms")
        if (
            float(physics_timestep_s) > 0.0001
            and not allow_experimental_physics_timestep
        ):
            raise ValueError(
                "physics timesteps above FlyGym's official 0.1 ms reference are "
                "experimental and failed this project's gait/contact validation"
            )
        simulation = Simulation(world, timestep=float(physics_timestep_s))
        if (vision_render_height_px is None) != (vision_render_width_px is None):
            raise ValueError("vision render height and width must be supplied together")
        if vision_render_height_px is not None and vision_render_width_px is not None:
            if not allow_experimental_vision_resolution:
                raise ValueError(
                    "reduced vision resolutions are experimental and failed this "
                    "project's native sensory-trace fidelity gate"
                )
            height = int(vision_render_height_px)
            width = int(vision_render_width_px)
            if height < 24 or width < 32:
                raise ValueError("vision render resolution must be at least 24x32 pixels")
            # FlyGym constructs its eye renderer lazily from Retina.nrows/ncols.
            # Supplying smaller dimensions retains FlyGym's camera placement,
            # scene masks, and fisheye transform while avoiding a 512x450 render
            # that this application immediately reduces to 24x32 features.
            simulation.retina = Retina(nrows=height, ncols=width)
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
        self._contact_segments = tuple(
            BodySegment(f"{leg}_tarsus5")
            for leg in ("lf", "lm", "lh", "rf", "rm", "rh")
        )
        self._contact_body_indices = np.asarray(
            [fly.get_bodysegs_order().index(segment) for segment in self._contact_segments],
            dtype=np.intp,
        )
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
        self._vision_feature_maps: dict[
            tuple[int, int, int, int],
            tuple[np.ndarray, np.ndarray, np.ndarray],
        ] = {}
        self._view_geom_ids = tuple(
            index for index in range(simulation.mj_model.ngeom)
            if (mj.mj_id2name(simulation.mj_model, mj.mjtObj.mjOBJ_GEOM, index) or "").startswith(fly.name + "/")
            and int(simulation.mj_model.geom_type[index]) == int(mj.mjtGeom.mjGEOM_MESH)
        )

    @property
    def vision_render_shape(self) -> tuple[int, int]:
        retina = self._sim.retina
        if retina is None:
            return (512, 450)
        return int(retina.nrows), int(retina.ncols)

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
        # Antennae and cameras follow thorax yaw, including while standing.
        w, x, y, z = self._sim.get_body_rotations(self._fly.name)[self._thorax_idx]
        self._heading = atan2(float(2*(w*z+x*y)), float(1-2*(y*y+z*z)))
        self._last_position = position.copy()
        return BodyTelemetry(
            x_mm=float(position[0]),
            y_mm=float(position[1]),
            z_mm=float(position[2]),
            heading_rad=self._heading,
            speed_mm_s=speed,
            controller=self.label,
            geometry_poses=tuple(
                tuple(float(value) for value in (*self._sim.mj_data.geom_xpos[index], *self._sim.mj_data.geom_xmat[index]))
                for index in self._view_geom_ids
            ),
        )

    def view_model(self) -> dict:
        """Pinned visual meshes; no dynamics or motor policy is exported."""
        model = self._sim.mj_model
        meshes = {}
        geoms = []
        for index in self._view_geom_ids:
            mesh_id = int(model.geom_dataid[index])
            key = str(mesh_id)
            if key not in meshes:
                va, vn = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
                fa, fn = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
                meshes[key] = {"vertices": np.round(model.mesh_vert[va:va+vn], 6).tolist(), "faces": model.mesh_face[fa:fa+fn].tolist()}
            geoms.append({"mesh": key, "name": self._mj.mj_id2name(model, self._mj.mjtObj.mjOBJ_GEOM, index), "color": model.geom_rgba[index].tolist()})
        return {"version": "flygym-2.1-mujoco-geometry-v1", "units": "mm", "meshes": meshes, "geoms": geoms, "initial_body": self.telemetry().__dict__}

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

    def physics_diagnostics(self) -> dict[str, np.ndarray | float | int | bool]:
        """Return validation-only kinematics and ground-contact diagnostics."""

        positions = np.asarray(
            self._sim.get_body_positions(self._fly.name), dtype=float
        )
        rotations = np.asarray(
            self._sim.get_body_rotations(self._fly.name), dtype=float
        )
        joint_angles = np.asarray(
            self._sim.get_joint_angles(self._fly.name), dtype=float
        )
        joint_velocities = np.asarray(
            self._sim.get_joint_velocities(self._fly.name), dtype=float
        )
        contact_forces = np.asarray(
            self._sim.get_bodysegment_contact_forces(
                self._fly.name, list(self._contact_segments), ground_only=True
            ),
            dtype=float,
        )
        ncon = int(self._sim.mj_data.ncon)
        minimum_contact_distance = (
            float(np.min(self._sim.mj_data.contact.dist[:ncon])) if ncon else 0.0
        )
        finite = bool(
            np.isfinite(self._sim.mj_data.qpos).all()
            and np.isfinite(self._sim.mj_data.qvel).all()
            and np.isfinite(self._sim.mj_data.qacc).all()
        )
        return {
            "finite": finite,
            "thorax_position_mm": positions[self._thorax_idx].copy(),
            "thorax_quaternion": rotations[self._thorax_idx].copy(),
            "tarsus_positions_mm": positions[self._contact_body_indices].copy(),
            "joint_angles_rad": joint_angles.copy(),
            "joint_velocities_rad_s": joint_velocities.copy(),
            "ground_contact_forces": contact_forces,
            "contact_count": ncon,
            "minimum_contact_distance": minimum_contact_distance,
        }

    def _place_visual_threat(
        self, threat_x_mm: float, threat_y_mm: float, threat_size_deg: float
    ) -> None:
        self._sim.mj_data.mocap_pos[self._threat_mocap_id] = np.array(
            [float(threat_x_mm), float(threat_y_mm), 2.0]
        )
        radius_mm = float(np.clip(0.25 + threat_size_deg / 30.0, 0.25, 3.0))
        self._sim.mj_model.geom_size[self._threat_geom_id, 0] = radius_mm
        self._mj.mj_forward(self._sim.mj_model, self._sim.mj_data)

    def capture_compound_eye(
        self, threat_x_mm: float, threat_y_mm: float, threat_size_deg: float
    ) -> np.ndarray:
        """Render full FlyGym fisheye-corrected frames for validation/export."""

        self._place_visual_threat(threat_x_mm, threat_y_mm, threat_size_deg)
        return np.asarray(self._sim.get_raw_vision(self._fly.name), dtype=np.uint8)

    def capture_compound_eye_grid(
        self,
        threat_x_mm: float,
        threat_y_mm: float,
        threat_size_deg: float,
        *,
        rows: int = 24,
        columns: int = 32,
    ) -> np.ndarray:
        """Render native eye cameras and correct only encoder-sampled pixels.

        The mapping is the same nearest-neighbor fisheye transform used by
        FlyGym's ``Retina.correct_fisheye``. Only the 24x32 destination pixels
        consumed by ``CompoundEyeSensor`` are calculated, avoiding construction
        of two full corrected 512x450 RGB images.
        """

        self._place_visual_threat(threat_x_mm, threat_y_mm, threat_size_deg)
        if self._sim.eye_renderer is None or self._sim.retina is None:
            # The official method lazily creates the pinned FlyGym renderer,
            # retina, camera IDs, and scene mask. Reuse its first valid frame.
            full = np.asarray(self._sim.get_raw_vision(self._fly.name), dtype=np.uint8)
            y_index = np.linspace(0, full.shape[1] - 1, rows).astype(np.intp)
            x_index = np.linspace(0, full.shape[2] - 1, columns).astype(np.intp)
            return full[:, y_index[:, None], x_index[None, :], :]

        retina = self._sim.retina
        nrows, ncols = int(retina.nrows), int(retina.ncols)
        key = (nrows, ncols, int(rows), int(columns))
        mapping = self._vision_feature_maps.get(key)
        if mapping is None:
            dst_rows = np.linspace(0, nrows - 1, rows).astype(np.intp)
            dst_cols = np.linspace(0, ncols - 1, columns).astype(np.intp)
            dst_row, dst_col = np.meshgrid(dst_rows, dst_cols, indexing="ij")
            row_norm = ((2.0 * dst_row - nrows) / nrows) / float(retina.zoom)
            col_norm = ((2.0 * dst_col - ncols) / ncols) / float(retina.zoom)
            radius_sq = col_norm**2 + row_norm**2
            denominator = 1.0 - float(retina.distortion_coefficient) * radius_sq + 1e-6
            source_rows = (((row_norm / denominator + 1.0) * nrows) / 2.0).astype(
                np.intp
            )
            source_cols = (((col_norm / denominator + 1.0) * ncols) / 2.0).astype(
                np.intp
            )
            valid = (
                (source_rows >= 0)
                & (source_rows < nrows)
                & (source_cols >= 0)
                & (source_cols < ncols)
            )
            mapping = source_rows, source_cols, valid
            self._vision_feature_maps[key] = mapping

        source_rows, source_cols, valid = mapping
        frames = np.zeros((2, rows, columns, 3), dtype=np.uint8)
        camera_ids = self._sim._intern_eye_camera_ids_by_fly[self._fly.name]
        for eye_index, camera_id in enumerate(camera_ids):
            self._sim.eye_renderer.update_scene(
                self._sim.mj_data,
                camera_id,
                scene_option=self._sim.eye_renderer_scene_option,
            )
            raw_frame = self._sim.eye_renderer.render()
            frames[eye_index][valid] = raw_frame[
                source_rows[valid], source_cols[valid]
            ]
        return frames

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
