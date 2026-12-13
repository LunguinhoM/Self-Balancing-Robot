from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox, Button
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
    tilt: float = 30.0    # Initial tilt (deg)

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
'''state = np.zeros((sim.N, 5))'''


# Window size
ww = 9
wh = 5
fig = plt.figure(figsize=(ww, wh), facecolor="#F8F8F8")
manager = plt.get_current_fig_manager()
manager.window.state("zoomed")


# ======================
# UI ELEMENTS
# ======================

def add_axes_inches(left, bottom, width, height):
    fig_width, fig_height = fig.get_size_inches()
    return fig.add_axes([left / fig_width, bottom / fig_height, width / fig_width, height / fig_height])


# Labels
fig.text(1.2 / ww, (wh - 0.4) / wh, "Robot parameters", fontsize=12, weight="bold")
status = fig.text(3.5 / ww, (wh - 0.4) / wh, "Teste", color="red")     # Status message

# Text boxes
box_tilt = TextBox(add_axes_inches(1.2, wh - 0.8, 1.0, 0.2), "Initial tilt (deg)  ", initial=str(robot.tilt))
box_mass = TextBox(add_axes_inches(1.2, wh - 1.1, 1.0, 0.2), "Robot mass (kg)  ", initial=str(robot.m))
box_height = TextBox(add_axes_inches(1.2, wh - 1.4, 1.0, 0.2), "Robot height (m)  ", initial=str(robot.l))
box_maxAcc = TextBox(add_axes_inches(1.2, wh - 1.7, 1.0, 0.2), "Max acceleration (m/s²)  ", initial=str(robot.u_max))

# Buttons
btn_run = Button(add_axes_inches(4.0, wh - 1.0, 2.0, 0.4), "Run simulation")

# ==============================
# RUN SIMULATION
# ==============================

animations = []

def run_simulation(event):
    # Set robot and PID parameters
    try:
        robot.tilt = float(box_tilt.text)
        robot.m = float(box_mass.text)
        robot.l = float(box_height.text)
        robot.u_max = float(box_maxAcc.text)
    except ValueError:
        status.set_text("Invalid value")
        fig.canvas.draw_idle()
        return

    status.set_text("")

    # Set initial state
    state = np.zeros((sim.N, 5))
    state[0] = [
        np.deg2rad(robot.tilt),
        0,
        0,
        0,
        0
    ]

    # Calculate statesx'
    state = simulation.calculate_states(state, robot, pid, sim)

    # Save variables
    simulation.save_variables(state, sim.t)

    # Configure animation
    animations.clear()
    animations.append(animate_robot(
        fig,
        sim.t,
        state[:, 0],
        state[:, 3],
        position=(1.9, 0.55),
        size=(5, 3.5),
        title="Self-Balancing Robot",
        interval=20
    ))

    fig.canvas.draw_idle()


btn_run.on_clicked(run_simulation)
plt.show()