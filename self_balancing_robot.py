import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon

## Robot parameters
m = 0.5     # Robot mass (kg)
l = 0.15    # Distance from wheel axle to center of mass (m)
I = 0.003   # Body moment of inertia (kg.m²)
b = 0.02    # Angular damping coefficient
g = 9.81    # Gravitational acceleration (m/s²)

## Fixed PID parameters (Proportional, Integral and Derivative)
# PID is an algorithm that keeps a variable as close as possible to the desired value, in this case, the robot's tilt close to 0°
Kp = 15.0   # Proportional gain (reacts to the current tilt)
Ki = 0.01   # Integral gain (accounts for the accumulated tilt over time)
Kd = 3.0    # Derivative gain (accounts for how fast the robot is tilting)

u_max = 6.0     # Maximum horizontal acceleration

## Simulation settings
dt = 0.04           # Time step between each calculation (s)
T = 4.0             # Total simulation duration (s)
N = int(T / dt) + 1     # Number of time instants to record

t = np.arange(N) * dt   # Time array

# State: [theta, omega, integral, x, velocity]
# theta: current tilt (rad)
# omega: current angular velocity (rad/s)
# integral: accumulated integral of the tilt
# x: horizontal position (m)
# velocity: horizontal velocity (m/s)
state = np.zeros((N, 5))

# Initial condition
state[0] = [
    np.deg2rad(30),
    0,
    0,
    0,
    0
]


## PID control function
def control(theta, omega, integral):
    error = theta

    # Horizontal acceleration
    u = (Kp * error) + (Ki * integral) + (Kd * omega)

    # Limit the acceleration
    return np.clip(u, -u_max, u_max)


## Differential equations
# s: robot state
def derivatives(s):
    theta, omega, integral, x, v = s

    # Current acceleration
    u = control(theta, omega, integral)

    # Inverted pendulum equation (to stabilize the robot)
    alpha = ((m * g * l * np.sin(theta)) - (m * l * u * np.cos(theta)) - (b * omega)) / (I + m*l**2)

    # Returns the derivative of each state variable (this function already computes the derivatives)
    return np.array([
        omega,
        alpha,
        theta,
        v,
        u
    ])


## Numerical integration: Runge-Kutta 4 (motion calculation)
# Runge-Kutta approximates the solution of differential equations
for k in range(N - 1):

    s = state[k]

    # Function arguments
    k1 = derivatives(s)               # Estimate based on the current state
    k2 = derivatives(s + dt*k1/2)     # Estimate at the midpoint of the interval
    k3 = derivatives(s + dt*k2/2)     # New midpoint estimate, using k2
    k4 = derivatives(s + dt*k3)       # Estimate at the end of the interval


    # Numerical integration equation
    state[k + 1] = s + dt/6 * (k1 + (2 * k2) + (2 * k3) + k4)


## Save the data for least squares fitting
theta = np.rad2deg(state[:, 0])
omega = np.rad2deg(state[:, 1])
integral = state[:, 2]
position = state[:, 3]
velocity = state[:, 4]

np.savetxt(
    "angle_data.csv",
    np.column_stack((t, theta)),
    delimiter = ", ",
    header = "Time (s), Tilt angle (degrees)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    "angular_velocity_data.csv",
    np.column_stack((t, omega)),
    delimiter = ", ",
    header = "Time (s), Angular velocity (m/s)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    "integral_data.csv",
    np.column_stack((t, integral)),
    delimiter = ", ",
    header = "Time (s), Accumulated integral (m/s)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    "position_data.csv",
    np.column_stack((t, position)),
    delimiter = ", ",
    header = "Time (s), Position (m)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    "horizontal_velocity_data.csv",
    np.column_stack((t, velocity)),
    delimiter = ", ",
    header = "Time (s), Horizontal velocity (m/s)",
    comments = "",
    #fmt = "%.3f"
)


# ==================================
# ROBOT ANIMATION
# ==================================

fig, ax = plt.subplots(figsize=(9, 5))

fig = plt.gcf()
fig.patch.set_facecolor("#F8F8F5")

ax.set_ylim(-0.15, 1.4)
ax.set_xlim(-1.1, 1.1)
ax.set_aspect("equal")
#ax.set_title("Self-Balancing Robot")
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

    theta = state[i, 0]
    x = state[i, 3]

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
        f"Tilt angle: {np.rad2deg(theta):.2f}°"
    )

    return body, wheel, axle, spoke_line, text


animation = FuncAnimation(
    fig,
    update,
    frames=range(0, N, 1),
    interval=20,
    repeat=False
)

animation.save(
    "animation_original.mp4",
    writer="ffmpeg",
    fps=1/dt,
    dpi=150
)

plt.show()