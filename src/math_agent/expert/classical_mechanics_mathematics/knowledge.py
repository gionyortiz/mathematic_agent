"""Knowledge base for the Classical Mechanics Mathematics Expert."""

from __future__ import annotations

KNOWLEDGE: dict[str, str] = {
    "classical_mechanics_mathematics": (
        "Classical mechanics mathematics studies motion, force, energy, momentum, rotation, "
        "oscillation, and gravity using Newtonian and Lagrangian models."
    ),
    "newtons_laws": ("Newton's laws connect motion and force: inertia, F=ma, and action-reaction."),
    "force": ("Force is mass times acceleration: F=ma."),
    "kinematics": ("Kinematics describes motion using position, velocity, acceleration, and time."),
    "projectile_motion": ("Projectile motion models 2D motion under constant gravity, neglecting air resistance."),
    "work": ("Work is W=Fd cos(theta), the energy transferred by a force over displacement."),
    "power": ("Power is work or energy per unit time: P=W/t."),
    "kinetic_energy": ("Translational kinetic energy is KE=1/2 mv^2."),
    "potential_energy": ("Near Earth's surface, gravitational potential energy is U=mgh."),
    "momentum": ("Linear momentum is p=mv."),
    "impulse": ("Impulse is J=F*delta_t and equals change in momentum."),
    "collision": ("Elastic collisions conserve both momentum and kinetic energy."),
    "torque": ("Torque is rotational force effect: tau=rFsin(theta)."),
    "rotational_dynamics": (
        "Rotational dynamics uses angular position, angular velocity, angular acceleration, torque, and moment of inertia."
    ),
    "moment_of_inertia": ("Moment of inertia measures resistance to angular acceleration."),
    "centripetal_motion": ("Circular motion requires centripetal acceleration a=v^2/r directed toward the center."),
    "hookes_law": ("Hooke's law for a spring is F=-kx."),
    "simple_harmonic_motion": (
        "Simple harmonic motion is periodic motion governed by a restoring force proportional to displacement."
    ),
    "pendulum": ("For small angles, pendulum period is T=2*pi*sqrt(L/g)."),
    "universal_gravitation": ("Newtonian gravity is F=Gm1m2/r^2."),
    "lagrangian_mechanics": (
        "Lagrangian mechanics uses L=T-V and variational principles to derive equations of motion."
    ),
}

RELATED: dict[str, list[str]] = {
    "definition": ["classical_mechanics_mathematics", "newtons_laws"],
    "force": ["force", "newtons_laws"],
    "acceleration_from_force": ["force", "newtons_laws"],
    "kinematic_position": ["kinematics"],
    "kinematic_velocity": ["kinematics"],
    "projectile_range": ["projectile_motion", "kinematics"],
    "projectile_max_height": ["projectile_motion", "kinematics"],
    "work": ["work"],
    "power": ["power", "work"],
    "kinetic_energy": ["kinetic_energy"],
    "potential_energy": ["potential_energy"],
    "momentum": ["momentum"],
    "impulse": ["impulse", "momentum"],
    "elastic_collision_1d": ["collision", "momentum", "kinetic_energy"],
    "torque": ["torque", "rotational_dynamics"],
    "angular_velocity": ["rotational_dynamics"],
    "rotational_kinetic_energy": ["rotational_dynamics", "kinetic_energy"],
    "moment_inertia_solid_disk": ["moment_of_inertia", "rotational_dynamics"],
    "centripetal_acceleration": ["centripetal_motion"],
    "centripetal_force": ["centripetal_motion", "force"],
    "hooke_force": ["hookes_law"],
    "spring_energy": ["hookes_law", "potential_energy"],
    "sho_period": ["simple_harmonic_motion", "hookes_law"],
    "pendulum_period": ["pendulum", "simple_harmonic_motion"],
    "gravity_force": ["universal_gravitation"],
    "lagrangian": ["lagrangian_mechanics"],
}


def notes_for(kind: str) -> list[str]:
    keys = RELATED.get(kind, [kind, "classical_mechanics_mathematics"])
    return [KNOWLEDGE[key] for key in keys if key in KNOWLEDGE]
