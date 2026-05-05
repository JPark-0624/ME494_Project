import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from environment import Environment
from ga import GeneticAlgorithm


def make_animation(
    env: Environment,
    ga: GeneticAlgorithm,
    interval: int = 200,       # ms per frame
    save_path: str = None,
    fps: int = 10,
):
    """
    Animate the best path evolution across GA snapshots.

    Left  — Workspace with path
    Right — Fitness vs Generation (live updating line)
    """
    s = env.size
    snapshots = ga.snapshots  # list of (gen, chrom, fitness)
    n_frames  = len(snapshots)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor('white')

    ax_path = axes[0]
    ax_fit  = axes[1]

    # ── Static elements: path axes ─────────────────────

    def _setup_path_ax(ax):
        ax.set_xlim(-12, s + 12)
        ax.set_ylim(0, s)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        # Start / Goal regions
        ax.add_patch(patches.Rectangle(
            (-10, 0), 10, s,
            fc='#2ecc71', ec='#27ae60', alpha=0.18, lw=1.2, zorder=1
        ))
        ax.text(-5, s * 0.97, 'Start\nregion',
                ha='center', va='top', fontsize=8,
                color='#1a7a43', fontweight='bold')
        ax.add_patch(patches.Rectangle(
            (s, 0), 10, s,
            fc='#e74c3c', ec='#c0392b', alpha=0.18, lw=1.2, zorder=1
        ))
        ax.text(s + 5, s * 0.97, 'Goal\nregion',
                ha='center', va='top', fontsize=8,
                color='#8b1a1a', fontweight='bold')

        # Obstacles
        for obs in env.obstacles:
            from environment import CircleObstacle, RectObstacle, TriangleObstacle
            if isinstance(obs, CircleObstacle):
                ax.add_patch(patches.Circle(
                    (obs.cx, obs.cy), obs.r,
                    fc='steelblue', ec='navy', alpha=0.7, lw=1.2
                ))
            elif isinstance(obs, RectObstacle):
                ax.add_patch(patches.Rectangle(
                    (obs.cx - obs.w/2, obs.cy - obs.h/2), obs.w, obs.h,
                    fc='steelblue', ec='navy', alpha=0.7, lw=1.2
                ))
            elif isinstance(obs, TriangleObstacle):
                ax.add_patch(plt.Polygon(
                    [obs.p1, obs.p2, obs.p3],
                    fc='steelblue', ec='navy', alpha=0.7, lw=1.2
                ))

        # Start / Goal markers
        if env.start is not None:
            ax.plot(*env.start, 'go', ms=10, zorder=6)
            ax.annotate('Start', env.start, textcoords='offset points',
                        xytext=(6, 4), fontsize=9, color='green')
        if env.goal is not None:
            ax.plot(*env.goal, 'r*', ms=14, zorder=6)
            ax.annotate('Goal', env.goal, textcoords='offset points',
                        xytext=(6, 4), fontsize=9, color='red')

    _setup_path_ax(ax_path)

    # Dynamic path line + waypoint dots
    path_line, = ax_path.plot([], [], 'o--',
                              color='orange', ms=5, lw=2.0,
                              zorder=5, label='Best path')
    gen_text = ax_path.text(
        0.02, 0.98, '', transform=ax_path.transAxes,
        va='top', ha='left', fontsize=10, fontweight='bold',
        bbox=dict(fc='white', alpha=0.8, ec='gray', lw=0.8)
    )
    ax_path.legend(loc='lower right', fontsize=8)

    # ── Static elements: fitness axes ─────────────────
    all_gens = [s[0] for s in snapshots]
    max_gen  = all_gens[-1]

    ax_fit.set_xlim(0, max_gen + 10)
    ax_fit.set_ylim(
        max(0, min(ga.history_best) * 0.9),
        max(ga.history_worst) * 1.05
    )
    ax_fit.set_xlabel("Generation")
    ax_fit.set_ylabel("Fitness")
    ax_fit.set_title("Fitness vs Generation")
    ax_fit.grid(True, alpha=0.3)

    # Full curves (faded background)
    ax_fit.plot(ga.history_worst, color='lightcoral', lw=1.0, alpha=0.4, label='Worst')
    ax_fit.plot(ga.history_avg,   color='steelblue',  lw=1.0, alpha=0.4, label='Average')
    ax_fit.plot(ga.history_best,  color='darkgreen',  lw=1.2, alpha=0.4, label='Best')
    ax_fit.legend(loc='upper right', fontsize=8)

    # Live marker (vertical line showing current generation)
    vline = ax_fit.axvline(x=0, color='black', lw=1.5, linestyle='--', alpha=0.7)
    fit_dot, = ax_fit.plot([], [], 'o', color='darkgreen', ms=7, zorder=5)

    fig.suptitle("GA Path Planning — Evolution", fontsize=13, fontweight='bold')
    plt.tight_layout()

    # ── Animation update ───────────────────────────────

    def update(frame_idx):
        gen, chrom, fit = snapshots[frame_idx]

        # Update path
        wps = np.array(ga._decode(chrom))
        path_line.set_data(wps[:, 0], wps[:, 1])

        # Update generation text
        pl, nc = env.evaluate_path(ga._decode(chrom))
        gen_text.set_text(
            f"Gen : {gen}\n"
            f"Fitness : {fit:.1f}\n"
            f"Length  : {pl:.1f}\n"
            f"Collisions : {nc}"
        )

        # Update fitness marker
        vline.set_xdata([gen, gen])
        fit_dot.set_data([gen], [fit])

        return path_line, gen_text, vline, fit_dot

    # Per-frame durations: early gens (< 50) get 2× slower interval
    early_interval = interval * 2   # ms for gen < 50
    late_interval  = interval * 2   # ms for gen >= 50 (also 2x of original)

    def frame_interval(frame_idx):
        gen, _, _ = snapshots[frame_idx]
        return early_interval if gen < 50 else late_interval

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=n_frames,
        interval=interval * 2,
        blit=True,
        repeat=True,
    )

    if save_path:
        # Build durations list for PillowWriter
        durations = [
            early_interval if snapshots[i][0] < 50 else late_interval
            for i in range(n_frames)
        ]
        writer = animation.PillowWriter(fps=1000 // int(late_interval))
        ani.save(save_path, writer=writer)

        # Re-open GIF and patch per-frame durations using Pillow
        try:
            from PIL import Image
            frames_imgs = []
            img = Image.open(save_path)
            for i in range(img.n_frames):
                img.seek(i)
                frames_imgs.append(img.copy())

            frames_imgs[0].save(
                save_path,
                save_all=True,
                append_images=frames_imgs[1:],
                loop=0,
                duration=durations,
            )
            print(f"Saved (per-frame duration) → {save_path}")
        except Exception as e:
            print(f"Saved → {save_path} (uniform duration, Pillow patch failed: {e})")

    return ani


# ── Main ──────────────────────────────────────────────

if __name__ == "__main__":
    env = Environment(size=100, resolution=0.5, robot_radius=2.0, seed=42)
    env.random_obstacles(n_circles=3, n_rects=3, n_triangles=2)
    env.set_start_goal()
    env.build_maps()

    ga = GeneticAlgorithm(
        env=env,
        n_waypoints=10,
        population_size=100,
        crossover_rate=0.8,
        mutation_rate=0.05,
        mutation_sigma=5.0,
        tournament_size=5,
        elitism_ratio=0.05,
        max_generations=500,
        lambda_collision=50.0,
        seed=42,
    )

    print("Running GA...")
    ga.run(verbose=True)

    print("\nGenerating animation...")
    make_animation(
        env, ga,
        interval=150,
        save_path='./result/ga_evolution.gif',
        fps=8,
    )
