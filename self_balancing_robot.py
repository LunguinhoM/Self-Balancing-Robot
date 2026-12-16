from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox, Button, CheckButtons, RadioButtons
import simulation
from paths import output_path
import robot_animation as anim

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


def radio_place_horizontally(radio, spacing, left=0.2, text_gap=0.1):
    ax = radio.ax
    fig = ax.get_figure()
    ax_width = ax.bbox.transformed(fig.dpi_scale_trans.inverted()).width

    # Position of each option
    xs = [(left + i * spacing) / ax_width for i in range(len(radio.labels))]

    # Circle positions
    radio._buttons.set_offsets([(x, 0.5) for x in xs])

    # Text positions
    for x, label in zip(xs, radio.labels):
        label.set_position((x + text_gap / ax_width, 0.5))


# Labels
fig.text(0.4 / ww, (wh - 0.4) / wh, "Simulation parameters", fontsize=12, weight="bold")
fig.text(6.8 / ww, (wh - 0.4) / wh, "Graphic settings", fontsize=12, weight="bold")
status = fig.text(0.7 / ww, (wh - 4.4) / wh, "Teste", color="red")     # Status/error message

# Text boxes
tb_width = 0.5
tb_height = 0.2
tb_x = 1.1
box_tilt = TextBox(add_axes_inches(tb_x, wh - 0.8, tb_width, tb_height), "Initial tilt (deg)  ", initial=str(robot.tilt))
box_mass = TextBox(add_axes_inches(tb_x, wh - 1.1, tb_width, tb_height), "Robot mass (kg)  ", initial=str(robot.m))
box_height = TextBox(add_axes_inches(tb_x, wh - 1.4, tb_width, tb_height), "Robot height (m)  ", initial=str(robot.l))
box_maxAcc = TextBox(add_axes_inches(tb_x, wh - 1.7, tb_width, tb_height), "Max acceleration (m/s²)  ", initial=str(robot.u_max))
box_kp = TextBox(add_axes_inches(tb_x, wh - 2.1, tb_width, tb_height), "Proportional gain - PID  ", initial=str(pid.Kp))
box_ki = TextBox(add_axes_inches(tb_x, wh - 2.4, tb_width, tb_height), "Integral gain - PID  ", initial=str(pid.Ki))
box_kd = TextBox(add_axes_inches(tb_x, wh - 2.7, tb_width, tb_height), "Derivative gain - PID  ", initial=str(pid.Kd))
box_duration = TextBox(add_axes_inches(tb_x, wh - 3.1, tb_width, tb_height), "Duration (s)  ", initial=str(sim.T))
box_timeStep = TextBox(add_axes_inches(tb_x, wh - 3.4, tb_width, tb_height), "Time step (s)  ", initial=str(sim.dt))

tb_width = 0.3
box_deg1 = TextBox(add_axes_inches(6.5, wh - 0.8, tb_width, tb_height), "Shown polynomials   ", initial="2")
box_deg2 = TextBox(add_axes_inches(6.9, wh - 0.8, tb_width, tb_height), "", initial="3")
box_deg3 = TextBox(add_axes_inches(7.3, wh - 0.8, tb_width, tb_height), "", initial="4")
box_deg4 = TextBox(add_axes_inches(7.7, wh - 0.8, tb_width, tb_height), "", initial="5")

# Buttons
btn_run = Button(add_axes_inches(0.6, wh - 4.2, 1.0, 0.25), "Run simulation")
btn_showGraphics = Button(add_axes_inches(6.5, wh - 2.0, 1.0, 0.25), "Show graphic")


# Check boxes
ax_check_saveAnim = add_axes_inches(0.6, wh - 3.9, tb_width, tb_height)
ax_check_saveAnim.set_frame_on(False)
ax_check_saveAnim.set_facecolor("none")
check_saveAnim = CheckButtons(ax_check_saveAnim, ["  Save animation"], [False], frame_props={"s":100}, check_props={"s":30})

ax_check_saveGraphic = add_axes_inches(6.5, wh - 1.7, tb_width, tb_height)
ax_check_saveGraphic.set_frame_on(False)
ax_check_saveGraphic.set_facecolor("none")
check_saveGraphic = CheckButtons(ax_check_saveGraphic, ["  Save graphic"], [False], frame_props={"s":100}, check_props={"s":30})


# Radio buttons
ax_radio_legendPos = add_axes_inches(6.35, wh - 1.4, 3.0, 0.8)
ax_radio_legendPos.set_frame_on(False)
ax_radio_legendPos.set_facecolor("none")
labels = ["Upper right", "Lower right"]
radio_legendPos = RadioButtons(ax_radio_legendPos, labels, active=0, layout="horizontal", radio_props={"s": [100] * len(labels)})
radio_place_horizontally(radio_legendPos, 0.8)
fig.text(5.78 / ww, (wh - 1.03) / wh, "Legend position", fontsize=10)

ax_radio_graphicType = add_axes_inches(6.35, wh - 1.7, 3.0, 0.8)
ax_radio_graphicType.set_frame_on(False)
ax_radio_graphicType.set_facecolor("none")
labels = ["Polynomials", "Approximation error"]
radio_graphicType = RadioButtons(ax_radio_graphicType, labels, active=0, layout="horizontal", radio_props={"s": [100] * len(labels)})
radio_place_horizontally(radio_graphicType, 0.8)
fig.text(5.9 / ww, (wh - 1.33) / wh, "Graphic type", fontsize=10)


# ==============================
# RUN SIMULATION
# ==============================

animations = []
save_anim = False

def run_simulation(event):
    # Set robot and PID parameters
    try:
        robot.tilt = float(box_tilt.text)
        robot.m = float(box_mass.text)
        robot.l = float(box_height.text)
        robot.u_max = float(box_maxAcc.text)
        pid.Kp = float(box_kp.text)
        pid.Ki = float(box_ki.text)
        pid.Kd = float(box_kd.text)
        sim.T = float(box_duration.text)
        sim.dt = float(box_timeStep.text)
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

    # Calculate states
    state = simulation.calculate_states(state, robot, pid, sim)

    # Save variables
    simulation.save_variables(state, sim.t)
    
    for old_anim, old_ax in animations:
        if old_anim.event_source is not None:
            old_anim.event_source.stop()
        old_ax.remove()
    
    # Configure animation
    original_animation = anim.animate_robot(
        fig,
        sim.t,
        state[:, 0],
        state[:, 3],
        position=(3.5, 1.6),
        size=(4.0, 2.8),
        title="Self-Balancing Robot",
        interval=5
    )

    animations.append(original_animation)

    # Save animation
    if (save_anim):
        anim.save_animation(original_animation[0], output_path("original_animation.mp4"), 1/sim.dt)

    fig.canvas.draw_idle()


def check_saveAnim_onCheck():
    global save_anim
    save_anim = check_save.get_status()

# Button functions
btn_run.on_clicked(run_simulation)
check_saveAnim.on_clicked(check_saveAnim_onCheck)


# ==============================
# SHOW GRAPHICS
# ==============================

graphic_options = ["polynomial", "error"]
shown_graphic = graphic_options[0]
legend_options = ["upper_right", "bottom_right"]
legend_pos = legend_options[0]
save_graphic = False

def radio_legendPos_onSelect():
    global legend_pos, legend_options
    legend_pos = legend_options[radio_legendPos.index_selected]

def radio_graphicType_onSelect():
    global shown_graphic, graphic_options
    shown_graphic = graphic_options[radio_graphicType.index_selected]

def check_saveGraphic_onCheck():
    global save_graphic
    save_graphic = check_saveGraphic.get_status()

# Button functions
radio_legendPos.on_clicked(radio_legendPos_onSelect)
radio_graphicType.on_clicked(radio_graphicType_onSelect)
check_saveGraphic.on_clicked(check_saveGraphic_onCheck)

plt.show()