
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon
from paths import output_path

# Robot dimensions (m)
WHEEL_RADIUS = 0.05
AXLE_RADIUS = 0.01
BODY_LENGTH = 0.5
BODY_WIDTH = 0.13
OUTLINE_TICKNESS = 2.5

VIEW_WIDTH = 2.2
GROUND_MARGIN = 0.15


def animate_robot(fig, t, theta, x, position, size, title, interval=20):
    dt = t[1] - t[0]
    n_frames = len(t)

    fig_width, fig_height = fig.get_size_inches()
    ax = fig.add_axes([
        position[0] / fig_width,
        position[1] / fig_height,
        size[0] / fig_width,
        size[1] / fig_height
    ])

    view_height = VIEW_WIDTH * size[1] / size[0]

    ax.set_ylim(-GROUND_MARGIN, -GROUND_MARGIN + view_height)
    ax.set_xlim(-VIEW_WIDTH / 2, VIEW_WIDTH / 2)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("Horizontal position (m)")
    ax.yaxis.set_visible(False)
    ax.set_facecolor("#F0F0F0")

    # Ratio for robot dimensions
    ratio = min(VIEW_WIDTH, view_height)

    wheel_radius = WHEEL_RADIUS * ratio
    axle_radius = AXLE_RADIUS * ratio
    body_length = BODY_LENGTH * ratio
    body_width = BODY_WIDTH * ratio
    outline_tickness = OUTLINE_TICKNESS * ratio / 1.5

    # Ground
    ax.axhline(
        y=0,
        color="red",
        linewidth=outline_tickness,
        zorder=-1
    )

    # Wheel
    wheel = Circle(
        (0, wheel_radius),
        wheel_radius,
        facecolor = "#757575",
        edgecolor = "black",
        fill=True,
        linewidth=outline_tickness
    )

    axle = Circle(
        (0, wheel_radius),
        axle_radius,
        color = "black"
    )

    # Rectangular body
    body = Polygon(
        np.zeros((4, 2)),
        facecolor = "#bc8fdd",
        edgecolor = "black",
        closed=True,
        fill=True,
        linewidth=outline_tickness
    )

    ax.add_patch(body)
    ax.add_patch(wheel)
    ax.add_patch(axle)

    # Wheel spoke (rotation indicator)
    spoke_line, = ax.plot(
        [],
        [],
        color = "#00e5ff",
        linewidth=outline_tickness
    )

    text = ax.text(
        0.02, 0.95, "",
        transform=ax.transAxes
    )

    def update(i):
        angle = theta[i]
        pos = x[i]

        # Center of the wheel axle
        axleY = wheel_radius #+ outline_tickness/72  # (translating outline tickness (in points) to inches)
        p = np.array([pos, axleY])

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
        p1 = p - body_width/2 * perpendicular
        p2 = p + body_width/2 * perpendicular

        p3 = p2 + body_length * direction
        p4 = p1 + body_length * direction

        body.set_xy([p1, p2, p3, p4])

        # Update wheel
        wheel.center = (pos, axleY)
        axle.center = (pos, axleY)

        wheel_angle = -pos / wheel_radius

        spoke_line.set_data(
            [pos, pos + wheel_radius*0.85*np.cos(wheel_angle)],
            [axleY, axleY + wheel_radius*0.85*np.sin(wheel_angle)]
        )

        # Camera following the robot
        ax.set_xlim(pos - VIEW_WIDTH / 2, pos + VIEW_WIDTH / 2)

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
    return animation, ax


def save_animation(animation, output_file, fps):

    animation.save(
        output_path(output_file),
        writer="ffmpeg",
        fps=fps,
        dpi=150
    )