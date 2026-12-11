
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation      # Animations
from matplotlib.patches import Circle, Polygon      # Circles and polygons

# Robot dimensions (m)
WHEEL_RADIUS = 0.09
AXLE_RADIUS = 0.02
BODY_LENGTH = 0.85
BODY_WIDTH = 0.21


def animate_robot(t, theta, x, title, output_file, interval=20):
    """
    Draws, saves and shows the self-balancing robot animation.

    t:           time array (s), evenly spaced
    theta:       tilt of the body at each instant (rad)
    x:           horizontal position at each instant (m)
    output_file: name of the .mp4 file to save
    interval:    delay between frames when displaying (ms)
    """

    dt = t[1] - t[0]
    n_frames = len(t)

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#F8F8F5")

    ax.set_ylim(-0.15, 1.4)
    ax.set_xlim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("Horizontal position (m)")
    ax.yaxis.set_visible(False)

    # Ground
    ax.axhline(
        y=0,
        color="red"
    )

    # Wheel
    wheel = Circle(
        (0, WHEEL_RADIUS),
        WHEEL_RADIUS,
        facecolor = "#757575",
        edgecolor = "black",
        fill=True,
        linewidth=3
    )

    axle = Circle(
        (0, WHEEL_RADIUS),
        AXLE_RADIUS,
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

    def update(i):

        angle = theta[i]
        pos = x[i]

        # Center of the wheel axle
        p = np.array([pos, WHEEL_RADIUS])

        # Body direction
        direction = np.array([
            np.sin(angle),
            np.cos(angle)
        ])

        perpendicular = np.array([
            np.cos(angle),
            -np.sin(angle)
        ])

        # Corners of the rectangle (robot body)
        p1 = p - BODY_WIDTH/2 * perpendicular
        p2 = p + BODY_WIDTH/2 * perpendicular

        p3 = p2 + BODY_LENGTH * direction
        p4 = p1 + BODY_LENGTH * direction

        body.set_xy([p1, p2, p3, p4])

        # Update wheel
        wheel.center = (pos, WHEEL_RADIUS)
        axle.center = (pos, WHEEL_RADIUS)

        wheel_angle = -pos / WHEEL_RADIUS

        spoke_line.set_data(
            [pos, pos + WHEEL_RADIUS*0.85*np.cos(wheel_angle)],
            [WHEEL_RADIUS, WHEEL_RADIUS + WHEEL_RADIUS*0.85*np.sin(wheel_angle)]
        )

        # Camera following the robot
        ax.set_xlim(pos - 1.1, pos + 1.1)

        text.set_text(
            f"Time: {t[i]:.2f}s | "
            f"Tilt: {np.rad2deg(angle):.2f}°"
        )

        return body, wheel, axle, spoke_line, text

    animation = FuncAnimation(
        fig,
        update,
        frames=range(0, n_frames, 1),
        interval=interval,
        repeat=False
    )

    animation.save(
        output_file,
        writer="ffmpeg",
        fps=1/dt,
        dpi=150
    )

    plt.show()

    return animation