"""Neural flight decoding and physical wings; no prescribed body trajectory."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from math import atan2, exp
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .contracts import BodyTelemetry, BrainStep, MotorCommand, NeuralOutput
from .adapters import SensoryEncoder

ROOT = Path(__file__).resolve().parents[2]
MODEL_ID = "flybody-d015e9b-flight-geometry-v1"


class FlightSensoryEncoder(SensoryEncoder):
    """Measured bilateral image motion; no coordinates or output stimulation."""
    version = "spatial-bilateral-flight-motion-v1"

    def encode(self, frame):
        drives = super().encode(frame)
        for n in self.populations.get("visual_flight_motion", ()):
            fields = [f for f in frame.visual_fields if f.side == self.sides.get(n)]
            motion = max((min(1., 10*(abs(f.motion_x)+abs(f.motion_y))) for f in fields), default=0.)
            drives[n] = 0. if frame.visual_blank else motion*self.max_rate_hz
        return drives


class FlightDecoder:
    """DNp01 initiates a short motor-proxy bout; DNg02 modulates stroke size.

    The 0.5 s bout and gains are assay parameters, not fitted VNC physiology.
    DNg02 alone cannot open the initiation gate.
    """
    version = "dnp01-dng02-flight-proxy-v1"

    def __init__(self, populations, sides, *, timescale_s=.15):
        if not np.isfinite(timescale_s) or timescale_s <= 0:
            raise ValueError("timescale must be positive and finite")
        self.timescale_s = float(timescale_s)
        self.initiation_ids = tuple(map(int, populations.get("descending_flight_initiation", ())))
        self.power_ids = tuple(map(int, populations.get("descending_flight_power", ())))
        if not self.initiation_ids or not self.power_ids:
            raise ValueError("flight requires identified DNp01 and DNg02 populations")
        self.sides = sides
        self.reset()

    def reset(self):
        self._rates = {}
        self._last = None
        self._active_until = -1.

    def decode(self, output: BrainStep | NeuralOutput, *, connected=True, silenced_ids=()):
        step = output.brain_step if isinstance(output, NeuralOutput) else output
        if step.simulated_window_s <= 0:
            raise ValueError("flight decoding requires a positive simulated window")
        if self._last is not None and step.time_s < self._last.time_s:
            raise ValueError("decoder time moved backwards")
        if self._last is not None and step.time_s == self._last.time_s and step != self._last:
            raise ValueError("conflicting neural output at same time")
        silenced = set(map(int, silenced_ids))
        ids = (*self.initiation_ids, *self.power_ids)
        if self._last is None or step.time_s != self._last.time_s:
            dt = step.simulated_window_s
            elapsed = dt if self._last is None else max(dt, step.time_s-self._last.time_s)
            self._rates = {n: exp(-elapsed/self.timescale_s)*self._rates.get(n, 0) +
                           (1-exp(-dt/self.timescale_s))*step.rates_hz.get(n, 0)
                           if connected and n not in silenced else 0. for n in ids}
            self._last = step
        for n in silenced:
            self._rates[n] = 0.
        if not connected or set(self.initiation_ids).issubset(silenced) or set(ids).issubset(silenced):
            self._active_until = -1.
            self._rates = {}
            return MotorCommand(brain_connected=connected, decoder_version=self.version)
        initiation = max((self._rates.get(n, 0) for n in self.initiation_ids), default=0)
        # Only current neural activity can start/renew a bout; a decaying filter
        # must not repeatedly renew the gate after the stimulus disappears.
        current = max((step.rates_hz.get(n, 0) for n in self.initiation_ids if n not in silenced), default=0)
        if initiation > 5. and current > 5.:
            self._active_until = step.time_s + .5
        active = step.time_s < self._active_until
        bilateral = [np.mean([self._rates.get(n, 0.) for n in self.power_ids
                              if self.sides.get(n) == side]) for side in ("left", "right")]
        power = float(np.clip(np.mean(bilateral)/60., 0, 1))
        asymmetry = float(np.clip((bilateral[1]-bilateral[0])/60., -1, 1))
        return MotorCommand(gait="fly" if active else "stand", flight_power=power if active else 0.,
                            flight_asymmetry=asymmetry if active else 0., decoder_version=self.version,
                            contributing_neuron_ids=tuple(n for n in ids if n not in silenced))


def verify_flight_assets(root=ROOT):
    manifest_path = root / "config/flight_body.json"
    manifest = json.loads(manifest_path.read_text())
    directory = root / manifest["directory"]
    for relative, expected in manifest["files"].items():
        path = directory / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Missing or changed flight assets; run scripts/bootstrap_flight.py")
    return directory, manifest


def _rotation(quaternion):
    w, x, y, z = np.fromstring(quaternion or "1 0 0 0", sep=" ")
    return Rotation.from_quat([x, y, z, w])


def _quat(rotation):
    x, y, z, w = rotation.as_quat()
    return " ".join(map(str, (w, x, y, z)))


def _flight_xml(directory):
    """Apply the official flight joint/fluid settings to the pinned XML.

    Fixed appendages sit at default spring references. Wing frame changes use
    the same child-preserving transform as upstream FruitFly.change_body_frame.
    """
    root = ET.parse(directory / "fruitfly.xml").getroot()
    root.find("compiler").set("meshdir", str(directory))
    defaults = {}
    def read_defaults(element, inherited):
        values = dict(inherited)
        joint = element.find("joint")
        if joint is not None:
            values.update(joint.attrib)
        if "class" in element.attrib:
            defaults[element.get("class")] = values
        for child in element.findall("default"):
            read_defaults(child, values)
    read_defaults(root.find("default"), {})
    world = root.find("worldbody")
    for body in world.iter("body"):
        rotation = _rotation(body.get("quat"))
        for joint in list(body.findall("joint")):
            if joint.get("name", "").startswith("wing_"):
                continue
            settings = defaults.get(joint.get("class"), {}) | joint.attrib
            axis = np.fromstring(settings.get("axis", "0 0 1"), sep=" ")
            angle = float(settings.get("springref", "0"))
            rotation = rotation * Rotation.from_rotvec(axis * angle)
            body.remove(joint)
        body.set("quat", _quat(rotation))
    up = Rotation.from_rotvec([0, np.deg2rad(47.5), 0])
    for side, basis in (("left", "0 0 0 1"), ("right", "0 -1 0 0")):
        wing = next(b for b in world.iter("body") if b.get("name") == f"wing_{side}")
        old = _rotation(wing.get("quat"))
        new = _rotation(basis) * up.inv()
        delta = new.inv() * old
        wing.set("quat", _quat(new))
        for child in wing:
            if child.tag == "joint":
                # Joint axes are expressed in the new frame, as upstream.
                child.set("stiffness", ".01")
                child.set("damping", ".007769230")
                continue
            if "pos" in child.attrib:
                child.set("pos", " ".join(map(str, delta.apply(np.fromstring(child.get("pos"), sep=" ")))))
            if "quat" in child.attrib:
                child.set("quat", _quat(delta * _rotation(child.get("quat"))))
    for element in list(root):
        if element.tag in {"sensor", "tendon", "keyframe"}:
            root.remove(element)
    actuators = root.find("actuator")
    for actuator in list(actuators):
        if not actuator.get("name", "").startswith("wing_"):
            actuators.remove(actuator)
        else:
            # Position servos apply joint torque, never a body force.
            actuator.attrib.update(gainprm="18", biastype="affine", biasprm="0 -18 0",
                                  ctrlrange="-3 3", forcerange="-18 18", forcelimited="true")
    for geom in world.iter("geom"):
        if "fluid" in geom.get("name", ""):
            geom.attrib.update(fluidshape="ellipsoid", fluidcoef="1 .5 1.5 1.7 1")
    option = root.find("option")
    option.set("timestep", "0.0001")
    ET.SubElement(world, "geom", name="flight_floor", type="plane", size="100 100 .1",
                  pos="0 0 0", rgba=".4 .5 .4 1", solref=".0002 1")
    threat = ET.SubElement(world, "body", name="flight_visual_threat", mocap="true", pos="1.2 -2 .2")
    ET.SubElement(threat, "geom", name="flight_visual_threat_geom", type="sphere", size=".08",
                  rgba=".04 .04 .04 1", contype="0", conaffinity="0", mass="0")
    return ET.tostring(root, encoding="unicode")


class FlyBodyFlightProxy:
    label = "flybody MuJoCo fluid wings / analytic flight motor proxy"
    physics_timestep_s = .0001

    def __init__(self, *, seed=0, root=ROOT):
        import mujoco as mj
        directory, self.asset_manifest = verify_flight_assets(root)
        self._mj = mj
        self.model = mj.MjModel.from_xml_string(_flight_xml(directory))
        self.data = mj.MjData(self.model)
        self.data.qpos[:3] = [0, 0, .3]  # cm -> declared 3 mm airborne release.
        self.data.qpos[3:7] = np.roll(Rotation.from_rotvec([0, -np.deg2rad(47.5), 0]).as_quat(), 1)
        self._joint_ids = [mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, f"wing_{axis}_{side}")
                           for side in ("left", "right") for axis in ("yaw", "roll", "pitch")]
        self._qpos_ids = self.model.jnt_qposadr[self._joint_ids]
        self._dof_ids = self.model.jnt_dofadr[self._joint_ids]
        self._actuator_ids = [mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_ACTUATOR, f"wing_{axis}_{side}")
                             for side in ("left", "right") for axis in ("yaw", "roll", "pitch")]
        self._rest = self.model.qpos_spring[self._qpos_ids].copy()
        self.data.qpos[self._qpos_ids] = self._rest
        self.data.ctrl[self._actuator_ids] = self._rest
        self._geoms = tuple(i for i in range(self.model.ngeom) if self.model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH)
        self._renderer = None
        self._phase = 0.
        self._last_position = self.data.qpos[:3].copy() * 10
        self.powered_steps = 0
        self._peak_wing_velocity = 0.
        self._max_height = 3.
        mj.mj_forward(self.model, self.data)

    def telemetry(self, elapsed_s=0.):
        position = self.data.qpos[:3] * 10
        w, x, y, z = self.data.qpos[3:7]
        speed = float(np.linalg.norm(position-self._last_position)/elapsed_s) if elapsed_s else 0.
        self._last_position = position.copy()
        return BodyTelemetry(*map(float, position), atan2(2*(w*z+x*y), 1-2*(y*y+z*z)), speed,
            controller=self.label, geometry_model=MODEL_ID,
            geometry_poses=tuple(tuple(map(float, (*self.data.geom_xpos[i]*10, *self.data.geom_xmat[i]))) for i in self._geoms))

    def step(self, command, window_s):
        count = round(window_s/self.physics_timestep_s)
        if count < 1 or not np.isclose(count*self.physics_timestep_s, window_s, atol=1e-12, rtol=0):
            raise ValueError("flight physics window must contain whole 0.1 ms steps")
        powered = command.brain_connected and command.gait == "fly"
        for _ in range(count):
            if powered:
                self._phase = (self._phase + 2*np.pi*218*self.physics_timestep_s) % (2*np.pi)
                # Analytic wing motor pattern, adapted from the official WBPG
                # prototype. A periodic roll uses 2*phase to avoid a seam.
                # Positive right-minus-left DNg02 activity strengthens the
                # contralateral left wing (paper Figure 4E/F).
                amplitudes = np.clip([.7+.3*command.flight_power+.15*command.flight_asymmetry,
                                     .7+.3*command.flight_power-.15*command.flight_asymmetry], .4, 1.15)
                target = np.array([[.3 + amp*1.1*np.sin(self._phase-np.pi/2),
                                    -.1 + .25*np.sin(2*self._phase), .8+1.35*np.sin(self._phase)] for amp in amplitudes]).ravel()
                self.powered_steps += 1
            else:
                target = self._rest
            self.data.ctrl[self._actuator_ids] = target
            time_before = float(self.data.time)
            self._mj.mj_step(self.model, self.data)
            if (any(int(w.number) for w in self.data.warning) or
                abs(float(self.data.time)-time_before-self.physics_timestep_s) > 1e-10):
                raise RuntimeError("flight physics warning or simulation-time reset; run stopped")
            self._max_height = max(self._max_height, float(self.data.qpos[2]*10))
            self._peak_wing_velocity = max(self._peak_wing_velocity, float(np.max(np.abs(self.data.qvel[self._dof_ids]))))
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise RuntimeError("non-finite flight physics")
        self._mj.mj_forward(self.model, self.data)
        return self.telemetry(window_s)

    def physics_diagnostics(self):
        return dict(finite_state=bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()),
                    wing_angles=self.data.qpos[self._qpos_ids].copy(),
                    wing_velocities=self.data.qvel[self._dof_ids].copy(),
                    peak_wing_velocity_rad_s=self._peak_wing_velocity, powered_steps=self.powered_steps,
                    contacts=int(self.data.ncon), height_mm=float(self.data.qpos[2]*10),
                    maximum_height_mm=self._max_height,
                    physics_warnings=sum(int(w.number) for w in self.data.warning),
                    passive_generalized_forces=self.data.qfrc_passive.copy())

    def capture_compound_eye(self, threat_x_mm, threat_y_mm, threat_size_deg):
        mj = self._mj
        body_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "flight_visual_threat")
        geom_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "flight_visual_threat_geom")
        self.data.mocap_pos[self.model.body_mocapid[body_id]] = [threat_x_mm/10, threat_y_mm/10, .2]
        self.model.geom_size[geom_id, 0] = np.clip(.025+threat_size_deg/300, .025, .3)
        mj.mj_forward(self.model, self.data)
        if self._renderer is None:
            self._renderer = mj.Renderer(self.model, height=240, width=320)
        options = mj.MjvOption()
        options.geomgroup[:] = [1, 1, 0, 0, 0, 0]
        frames = []
        for side in ("left", "right"):
            self._renderer.update_scene(self.data, camera=f"eye_{side}", scene_option=options)
            frames.append(self._renderer.render().copy())
        return np.stack(frames)

    def view_model(self):
        meshes, geoms = {}, []
        for i in self._geoms:
            mesh_id = int(self.model.geom_dataid[i])
            key = str(mesh_id)
            if key not in meshes:
                va, vn = self.model.mesh_vertadr[mesh_id], self.model.mesh_vertnum[mesh_id]
                fa, fn = self.model.mesh_faceadr[mesh_id], self.model.mesh_facenum[mesh_id]
                meshes[key] = dict(vertices=(self.model.mesh_vert[va:va+vn]*10).round(6).tolist(), faces=self.model.mesh_face[fa:fa+fn].tolist())
            geoms.append(dict(mesh=key, name=self._mj.mj_id2name(self.model, self._mj.mjtObj.mjOBJ_GEOM, i), color=self.model.geom_rgba[i].tolist()))
        return dict(version=MODEL_ID, units="mm", meshes=meshes, geoms=geoms, initial_body=self.telemetry().__dict__)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
