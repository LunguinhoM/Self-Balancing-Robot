import numpy as np
import matplotlib.pyplot as plt
from paths import output_path

# Robot variables
robot_var = 4
files = ["angle_data.csv", "angular_velocity_data.csv", "integral_data.csv", "horizontal_velocity_data.csv", "position_data.csv"]
y_labels = ["Tilt angle (degrees)", "Angular velocity (°/s)", "Accumulated integral", "Horizontal velocity (m/s)", "Position (m)"]
coefficient_files = ["coef_angle.npz", "coef_angular_velocity.npz", "coef_integral.npz", "coef_horizontal_velocity.npz", "coef_position.npz"]

# Read the simulation data
data = np.loadtxt(output_path(files[robot_var]), delimiter=",", skiprows=1)

t, theta = data[:, 0], data[:, 1]

# Create points to draw smooth curves
t_plot = np.linspace(t.min(), t.max(), 1000)

# Set up the main plot
plt.figure(figsize=(10, 5))
fig = plt.gcf()
#fig.patch.set_facecolor("#F8F8F5")
#plt.gca().set_facecolor("#F8F8F5")

# Define the polynomial colors
colors = ["#e2ad00", "#2a8a00", "#dd1600", "#0067dd"]
line_widths = [2.5, 2.5, 2.5, 2.5]

# Store the errors of each degree
errors_by_degree = {}

# Compute and plot the polynomials of degrees 2, 5, 7 and 16
coefficients_by_degree = {}

# Plot the original data
plt.plot(
    t, theta,
    label="Original data",
    color="#303943",
    linewidth=3.5
)

for i, degree in enumerate([2, 3, 4, 5]):

    # Vandermonde matrix
    A = np.vander(t, degree + 1, increasing=True)

    # Compute the coefficients by least squares
    coefficients, residuals, rank, singular_values = np.linalg.lstsq(
        A, theta, rcond=None
    )

    # Compute the polynomial values
    A_plot = np.vander(t_plot, degree + 1, increasing=True)
    coefficients_by_degree[degree] = coefficients.copy()
    theta_plot = A_plot @ coefficients

    # Compute the estimated values at the original points
    theta_estimated = A @ coefficients

    # Compute the error at each point
    errors = theta - theta_estimated
    errors_by_degree[degree] = errors.copy()

    # Compute the error at a specific instant
    instant = 0.0

    actual_value = np.interp(instant, t, theta)

    estimated_value = np.polynomial.polynomial.polyval(
        instant, coefficients
    )

    instant_error = actual_value - estimated_value

    print(f"Error at {instant}s: {instant_error:.6f}")

    # Compute the RMSE using all points
    rmse = np.sqrt(np.mean(errors**2))

    print(f"RMSE for degree {degree}: {rmse:.6f}")

    # Plot the fitted curve
    plt.plot(
        t_plot,
        theta_plot,
        label=f"Fitted curve (degree {degree})",
        color=colors[i],
        linestyle="--",
        linewidth=line_widths[i]
    )

    plt.fill_between(
        t_plot,
        np.interp(t_plot, t, theta),
        theta_plot,
        color=colors[i],
        alpha=0.15
    )

    # Print the coefficients
    print(f"\nCoefficients of the degree {degree} polynomial:")

    for j, coef in enumerate(coefficients):
        print(f"a{j} = {coef:.10f}")

    # Save the coefficients
    np.savez(output_path(coefficient_files[robot_var]), **{
        f"degree_{d}": coef
        for d, coef in coefficients_by_degree.items()
    })

# Configure the main plot
plt.xlabel("Time (s)", fontsize=12, color="#303943")
plt.ylabel(y_labels[robot_var], fontsize=12, color="#303943")

plt.legend(loc="lower right", fontsize=12)
plt.grid(True, color="#BDBDBD", alpha=0.7)
plt.gca().set_axisbelow(True)

plt.show()


# ==================================
# ERROR PLOT
# ==================================

fig, ax = plt.subplots(figsize=(10, 5))

fig.patch.set_facecolor("#F8F8F5")
ax.set_facecolor("#F8F8F5")

# Zero-error line
ax.axhline(
    y=0,
    color="#303943",
    linewidth=1.2
)

for i, degree in enumerate([5]):

    # Interpolate the errors to create smooth curves
    error_plot = np.interp(t_plot, t, errors_by_degree[degree])

    # Plot the error curve
    ax.plot(
        t_plot,
        error_plot,
        color=colors[i],
        linewidth=line_widths[i],
        label=f"Error (degree {degree})"
    )

    # Fill the area between the error and zero
    ax.fill_between(
        t_plot,
        error_plot,
        0,
        color=colors[i],
        alpha=0.15
    )

# Configure the error plot
ax.set_xlabel("Time (s)", fontsize=12, color="#303943")
ax.set_ylabel("Residual error (degrees)", fontsize=12, color="#303943")
ax.set_title("Residual error of the polynomials")

ax.legend(loc="upper right", fontsize=12)
ax.grid(True, color="#BDBDBD", alpha=0.7)
ax.set_axisbelow(True)

plt.show()