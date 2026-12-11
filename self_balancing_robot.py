import numpy as np
from paths import output_path
from robot_animation import animate_robot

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
    output_path("angle_data.csv"),
    np.column_stack((t, theta)),
    delimiter = ", ",
    header = "Time (s), Tilt angle (degrees)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    output_path("angular_velocity_data.csv"),
    np.column_stack((t, omega)),
    delimiter = ", ",
    header = "Time (s), Angular velocity (m/s)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    output_path("integral_data.csv"),
    np.column_stack((t, integral)),
    delimiter = ", ",
    header = "Time (s), Accumulated integral (m/s)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    output_path("position_data.csv"),
    np.column_stack((t, position)),
    delimiter = ", ",
    header = "Time (s), Position (m)",
    comments = "",
    #fmt = "%.3f"
)

np.savetxt(
    output_path("horizontal_velocity_data.csv"),
    np.column_stack((t, velocity)),
    delimiter = ", ",
    header = "Time (s), Horizontal velocity (m/s)",
    comments = "",
    #fmt = "%.3f"
)


# Robot animation
animate_robot(t, state[:, 0], state[:, 3], "Self-Balancing Robot", "animation_original.mp4", 20)