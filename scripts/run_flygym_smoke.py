from __future__ import annotations

from flygym.compose import FlatGroundWorld, NeuroMechFly
from flygym.simulation import Simulation
from flygym.utils.math import Rotation3D


def main() -> None:
    fly = NeuroMechFly()
    world = FlatGroundWorld()
    # The v2 default contact sensor preset references optional contact bodies;
    # disable it for the minimal physics/runtime check.
    world.add_fly(
        fly,
        [0, 0, 0.7],
        Rotation3D(format="quat", values=[1, 0, 0, 0]),
        add_ground_contact_sensors=False,
    )
    simulation = Simulation(world)
    simulation.reset()
    simulation.step()
    print(f"PASS: FlyGym/MuJoCo one-step scene at t={simulation.time:g}s")


if __name__ == "__main__":
    main()
