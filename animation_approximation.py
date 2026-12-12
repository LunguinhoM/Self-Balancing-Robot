import numpy as np
from robot_animation import animate_robot
from paths import output_path

## Simulation settings
dt = 0.04
T = 4.0
N = int(T / dt) + 1
t = np.arange(N) * dt


# Load the coefficients
degree = 2
degree_str = "degree_" + str(degree)
angle_coef_data = np.load(output_path("coef_angle.npz"))
position_coef_data = np.load(output_path("coef_position.npz"))
angle_coef = angle_coef_data[degree_str]
position_coef = position_coef_data[degree_str]

theta_anim = np.polynomial.polynomial.polyval(
    t,
    angle_coef
)

x_anim = np.polynomial.polynomial.polyval(
    t,
    position_coef
)

animate_robot(t, np.deg2rad(theta_anim), x_anim, "Degree " + str(degree) + " approximation", "approximated_animation.mp4", 20)