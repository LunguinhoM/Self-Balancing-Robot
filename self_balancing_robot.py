from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
import simulation
from paths import output_path
from robot_animation import animate_robot

# =====================
# INITIAL CONDITIONS
# =====================

@dataclass
class RobotParameters:
    m: float = 0.5        # Robot mass (kg)
    l: float = 0.15       # Distance from wheel axle to center of mass (m)
    I: float = 0.003      # Body moment of inertia (kg.m²)
    b: float = 0.02       # Angular damping coefficient
    g: float = 9.81       # Gravitational acceleration (m/s²)
    u_max: float = 6.0    # Maximum horizontal acceleration

@dataclass
class PIDParameters:
    Kp: float = 15.0      # Proportional gain
    Ki: float = 0.01      # Integral gain
    Kd: float = 3.0       # Derivative gain

@dataclass
class SimulationParameters:
    dt: float = 0.04      # Time step (s)
    T: float = 4.0        # Total duration (s)

    @property
    def N(self):          # Number of time instants
        return int(self.T / self.dt) + 1

    @property
    def t(self):          # Time array
        return np.arange(self.N) * self.dt

robot = RobotParameters()
pid = PIDParameters()
sim = SimulationParameters()

# State: [theta, omega, integral, x, velocity]
# theta: current tilt (rad)
# omega: current angular velocity (rad/s)
# integral: accumulated integral of the tilt
# x: horizontal position (m)
# velocity: horizontal velocity (m/s)
state = np.zeros((sim.N, 5))

# Initial condition
state[0] = [
    np.deg2rad(30),
    0,
    0,
    0,
    0
]


# Window size
fig = plt.figure(figsize=(9, 5), facecolor="#FFFFFF")
manager = plt.get_current_fig_manager()
manager.window.state("zoomed")


# Run simulation
state = simulation.calculate_states(state, robot, pid, sim)


## Save the data for least squares fitting
theta = np.rad2deg(state[:, 0])
omega = np.rad2deg(state[:, 1])
integral = state[:, 2]
position = state[:, 3]
velocity = state[:, 4]

np.savetxt(
    output_path("angle_data.csv"),
    np.column_stack((sim.t, theta)),
    delimiter = ", ",
    header = "Time (s), Tilt angle (degrees)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    output_path("angular_velocity_data.csv"),
    np.column_stack((sim.t, omega)),
    delimiter = ", ",
    header = "Time (s), Angular velocity (m/s)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    output_path("integral_data.csv"),
    np.column_stack((sim.t, integral)),
    delimiter = ", ",
    header = "Time (s), Accumulated integral (m/s)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    output_path("position_data.csv"),
    np.column_stack((sim.t, position)),
    delimiter = ", ",
    header = "Time (s), Position (m)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    output_path("horizontal_velocity_data.csv"),
    np.column_stack((sim.t, velocity)),
    delimiter = ", ",
    header = "Time (s), Horizontal velocity (m/s)",
    comments = "",
    #fmt = "%.3f"
)


# Robot animation
original_animation = animate_robot(
    fig,
    sim.t,
    state[:, 0],
    state[:, 3],
    position=(1.9, 0.55),
    size=(5, 3.5),
    title="Self-Balancing Robot",
    interval=20
)

plt.show()