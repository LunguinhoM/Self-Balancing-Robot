
import numpy as np
from paths import output_path

## PID control function
def pid_control(theta, omega, integral, rp, pp):
    error = theta

    # Horizontal acceleration
    u = (pp.Kp * error) + (pp.Ki * integral) + (pp.Kd * omega)

    # Limit the acceleration
    return np.clip(u, -rp.u_max, rp.u_max)


## Differential equations
# s: robot state
def state_derivatives(state, rp, pp):
    theta, omega, integral, x, v = state

    # Current acceleration
    u = pid_control(theta, omega, integral, rp, pp)

    # Inverted pendulum equation (to stabilize the robot)
    alpha = ((rp.m * rp.g * rp.l * np.sin(theta)) - (rp.m * rp.l * u * np.cos(theta)) - (rp.b * omega)) / (rp.I + rp.m*rp.l**2)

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
def calculate_states(state, rp, pp, sp):
    # rp: robot parameters
    # pp: PID parameters
    # sp: simulation parameters
    for k in range(sp.N - 1):

        s = state[k]

        # Function arguments
        k1 = state_derivatives(s, rp, pp)                  # Estimate based on the current state
        k2 = state_derivatives(s + sp.dt*k1/2, rp, pp)     # Estimate at the midpoint of the interval
        k3 = state_derivatives(s + sp.dt*k2/2, rp, pp)     # New midpoint estimate, using k2
        k4 = state_derivatives(s + sp.dt*k3, rp, pp)       # Estimate at the end of the interval


        # Numerical integration equation
        state[k + 1] = s + sp.dt/6 * (k1 + (2 * k2) + (2 * k3) + k4)

    return state


## Save the data for least squares fitting
def save_variables(state, time):
    theta = np.rad2deg(state[:, 0])
    omega = np.rad2deg(state[:, 1])
    integral = state[:, 2]
    position = state[:, 3]
    velocity = state[:, 4]

    np.savetxt(
        output_path("angle_data.csv"),
        np.column_stack((time, theta)),
        delimiter = ", ",
        header = "Time (s), Tilt angle (deg)",
        comments = "",
        #fmt = "%.3f"
    )

    np.savetxt(
        output_path("angular_velocity_data.csv"),
        np.column_stack((time, omega)),
        delimiter = ", ",
        header = "Time (s), Angular velocity (m/s)",
        comments = "",
        #fmt = "%.3f"
    )

    np.savetxt(
        output_path("integral_data.csv"),
        np.column_stack((time, integral)),
        delimiter = ", ",
        header = "Time (s), Accumulated integral (m/s)",
        comments = "",
        #fmt = "%.3f"
    )

    np.savetxt(
        output_path("position_data.csv"),
        np.column_stack((time, position)),
        delimiter = ", ",
        header = "Time (s), Position (m)",
        comments = "",
        #fmt = "%.3f"
    )

    np.savetxt(
        output_path("horizontal_velocity_data.csv"),
        np.column_stack((time, velocity)),
        delimiter = ", ",
        header = "Time (s), Horizontal velocity (m/s)",
        comments = "",
        #fmt = "%.3f"
    )