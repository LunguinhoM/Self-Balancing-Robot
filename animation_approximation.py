import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon

## Simulation settings
dt = 0.04           # Time step between each calculation (s)
T = 4.0             # Total simulation duration (s)
N = int(T / dt) + 1     # Number of time instants to record

t = np.arange(N) * dt   # Time array


# Load the coefficients
degree = "degree_5"
angle_coef_data = np.load("coef_angle.npz")
position_coef_data = np.load("coef_position.npz")
angle_coef = angle_coef_data[degree]
position_coef = position_coef_data[degree]

theta_anim = np.polynomial.polynomial.polyval(
    t,
    angle_coef
)

x_anim = np.polynomial.polynomial.polyval(
    t,
    position_coef
)

# Approximate robot animation
fig, ax = plt.subplots(figsize=(9, 5))
fig = plt.gcf()
fig.patch.set_facecolor("#F8F8F5")

ax.set_ylim(-0.15, 1.4)
ax.set_xlim(-1.1, 1.1)
ax.set_aspect("equal")
#ax.set_title("Self-balancing robot")
ax.set_xlabel("Horizontal position (m)")
ax.yaxis.set_visible(False)

# Ground
ground = ax.axhline(
    y=0,
    color="red"
)


# Wheel
radius = 0.09

wheel = Circle(
    (0, radius),
    radius,
    facecolor = "#757575",
    edgecolor = "black",
    fill=True,
    linewidth=3
)

axle = Circle(
    (0, radius),
    0.02,
    color = "black"
)

# Rectangular body
body = Polygon(
    np.zeros((4, 2)),
    facecolor = "#bc8fdd",
    edgecolor = "black",
    closed=True,
    fill=True,
    linewidth=3
)


ax.add_patch(body)
ax.add_patch(wheel)
ax.add_patch(axle)

# Wheel spoke (rotation indicator)
spoke_line, = ax.plot(
    [],
    [],
    color = "#00e5ff",
    linewidth=3
)

text = ax.text(
    0.02, 0.95, "",
    transform=ax.transAxes
)

body_length = 0.85
body_width = 0.21


def update(i):

    theta = np.deg2rad(theta_anim[i])
    x = x_anim[i]

    # Center of the wheel axle
    p = np.array([x, radius])

    # Body direction
    direction = np.array([
        np.sin(theta),
        np.cos(theta)
    ])

    perpendicular = np.array([
        np.cos(theta),
        -np.sin(theta)
    ])

    # Corners of the rectangle (robot body)
    p1 = p - body_width/2 * perpendicular
    p2 = p + body_width/2 * perpendicular

    p3 = p2 + body_length * direction
    p4 = p1 + body_length * direction

    body.set_xy([p1, p2, p3, p4])

    # Update wheel
    wheel.center = (x, radius)
    axle.center = (x, radius)

    wheel_angle = -x / radius

    spoke_line.set_data(
        [x, x + radius*0.85*np.cos(wheel_angle)],
        [radius, radius + radius*0.85*np.sin(wheel_angle)]
    )

    # Camera following the robot
    ax.set_xlim(x - 1.1, x + 1.1)

    text.set_text(
        f"Time: {t[i]:.2f}s | "
        f"Tilt: {np.rad2deg(theta):.2f}°"
    )

    return body, wheel, axle, spoke_line, text


animation = FuncAnimation(
    fig,
    update,
    frames=range(0, N, 1),
    interval=40,
    repeat=False
)

animation.save(
    "approximated_animation.mp4",
    writer="ffmpeg",
    fps=1/dt,
    dpi=150
)

plt.show()