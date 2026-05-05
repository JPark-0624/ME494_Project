"""
experiment.py
=============
Experiment 1 — Obstacle Density   : sparse(10) / medium(20) / dense(30)
Experiment 2 — n_waypoints        : 10 / 20 / 40
Experiment 3 — population_size    : 50 / 100 / 200

Usage:  python experiment.py
Output: exp1_*.png + gif, exp2_*.png + gif, exp3_*.png + gif
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from PIL import Image
from environment import Environment
from ga import GeneticAlgorithm
from dataclasses import dataclass, field
from typing import List


# ──────────────────────────────────────────
# Shared defaults
# ──────────────────────────────────────────

GA_DEFAULTS = dict(
    use_restart        = True,
    crossover_rate     = 0.8,
    mutation_rate      = 0.2,
    mutation_sigma     = 20.0,
    tournament_size    = 5,
    elitism_ratio      = 0.05,
    max_generations    = 10000,
    convergence_window = 100,
    lambda_collision   = 1e6,
    max_segment_dist   = None,   # auto-calculated per run
    lambda_segment     = 10.0,   # penalty per unit over max_segment_dist
    restart_window     = 100,
    restart_threshold  = 1e5,
    restart_ratio      = 0.7,
    init_sigma         = 20.0,
)

ENV_DEFAULTS = dict(
    size         = 100,
    resolution   = 0.5,
    robot_radius = 2.0,
    seed         = 42,
)

COLORS = ['#2ecc71', '#e67e22', '#e74c3c', '#3498db', '#9b59b6']


# ──────────────────────────────────────────
# Result container
# ──────────────────────────────────────────

@dataclass
class Result:
    label: str
    best_fitness: float
    path_length: float
    n_collisions: int
    converged_gen: int
    history_best: List[float]
    history_avg: List[float]
    history_worst: List[float]
    restart_gens: List[int]
    env: object = field(repr=False, default=None)
    ga: object  = field(repr=False, default=None)


# ──────────────────────────────────────────
# Single run
# ──────────────────────────────────────────

def run_single(
    label: str,
    n_circles: int,
    n_rects: int,
    n_triangles: int,
    n_waypoints: int,
    population_size: int = 100,
    fixed_start: np.ndarray = None,   # fixed start position (for exp1)
    fixed_goal: np.ndarray = None,    # fixed goal position (for exp1)
) -> Result:

    env = Environment(**ENV_DEFAULTS)
    env.random_obstacles(
        n_circles=n_circles,
        n_rects=n_rects,
        n_triangles=n_triangles,
    )
    env.set_start_goal()
    # Override with fixed start/goal if provided
    if fixed_start is not None:
        env.start = np.array(fixed_start)
    if fixed_goal is not None:
        env.goal = np.array(fixed_goal)
    env.build_maps()

    ga = GeneticAlgorithm(
        env=env,
        n_waypoints=n_waypoints,
        population_size=population_size,
        seed=ENV_DEFAULTS['seed'],
        **GA_DEFAULTS,
    )

    best_chrom = ga.run(verbose=False)
    wps = ga._decode(best_chrom)
    path_length, n_collisions = env.evaluate_path(wps)

    print(f"  {label:25s} | fitness={ga.best_fitness:12.2f} "
          f"| length={path_length:7.2f} | col={n_collisions} "
          f"| gen={len(ga.history_best)} | restarts={len(ga.restart_gens)}")

    return Result(
        label=label,
        best_fitness=ga.best_fitness,
        path_length=path_length,
        n_collisions=n_collisions,
        converged_gen=len(ga.history_best),
        history_best=ga.history_best,
        history_avg=ga.history_avg,
        history_worst=ga.history_worst,
        restart_gens=ga.restart_gens,
        env=env,
        ga=ga,
    )


# ──────────────────────────────────────────
# Comparison plot
# ──────────────────────────────────────────

def plot_results(results: List[Result], title: str, save_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(title, fontsize=13, fontweight='bold')
    labels = [r.label for r in results]
    colors = COLORS[:len(results)]

    # Panel 1: Fitness curves (y-axis capped at 500)
    FITNESS_Y_CAP = 500
    ax = axes[0]
    for r, c in zip(results, colors):
        best_capped  = [min(v, FITNESS_Y_CAP) for v in r.history_best]
        avg_capped   = [min(v, FITNESS_Y_CAP) for v in r.history_avg]
        worst_capped = [min(v, FITNESS_Y_CAP) for v in r.history_worst]
        ax.plot(best_capped,  color=c, lw=2.0, label=r.label)
        ax.plot(avg_capped,   color=c, lw=1.0, alpha=0.35, linestyle='--')
        ax.plot(worst_capped, color=c, lw=0.8, alpha=0.20, linestyle=':')
        for rg in r.restart_gens:
            ax.axvline(x=rg, color=c, lw=0.8, linestyle=':', alpha=0.6)
    ax.set_xlabel("Generation"); ax.set_ylabel("Fitness")
    ax.set_xlim(left=0)
    ax.set_ylim(0, FITNESS_Y_CAP)
    ax.set_title("Fitness vs Generation\n(solid=best, dashed=avg, cap=500)")
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    ax.axhline(y=FITNESS_Y_CAP, color='red', lw=0.8, linestyle='--', alpha=0.5)
    ax.text(0.98, 0.98, "↑ collision region (>500)",
            transform=ax.transAxes, ha='right', va='top',
            fontsize=7, color='red', style='italic')

    # Panel 2: Path length
    ax2 = axes[1]
    lengths = [r.path_length for r in results]
    bars = ax2.bar(labels, lengths, color=colors, edgecolor='gray', lw=0.8)
    for bar, val, r in zip(bars, lengths, results):
        suffix = f"\n({r.n_collisions} col)" if r.n_collisions > 0 else ""
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 1,
                 f"{val:.1f}{suffix}", ha='center', va='bottom', fontsize=9)
    ax2.set_ylabel("Path Length"); ax2.set_title("Final Path Length")
    ax2.set_ylim(0, max(lengths) * 1.25); ax2.grid(True, alpha=0.3, axis='y')

    # Panel 3: Convergence speed
    ax3 = axes[2]
    gens = [r.converged_gen for r in results]
    bars3 = ax3.bar(labels, gens, color=colors, edgecolor='gray', lw=0.8)
    for bar, val in zip(bars3, gens):
        ax3.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 2,
                 f"{val}", ha='center', va='bottom', fontsize=9)
    ax3.set_ylabel("Generations"); ax3.set_title("Convergence Speed")
    ax3.set_ylim(0, max(gens) * 1.25); ax3.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved → {save_path}")


# ──────────────────────────────────────────
# Animation
# ──────────────────────────────────────────

def _draw_env_static(ax, env):
    from environment import CircleObstacle, RectObstacle, TriangleObstacle
    s = env.size
    ax.set_xlim(-12, s + 12); ax.set_ylim(0, s)
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
    ax.set_xlabel("x"); ax.set_ylabel("y")

    ax.add_patch(patches.Rectangle((-10, 0), 10, s,
                 fc='#2ecc71', ec='#27ae60', alpha=0.18, lw=1.2, zorder=1))
    ax.text(-5, s*0.97, 'Start\nregion', ha='center', va='top',
            fontsize=7, color='#1a7a43', fontweight='bold')
    ax.add_patch(patches.Rectangle((s, 0), 10, s,
                 fc='#e74c3c', ec='#c0392b', alpha=0.18, lw=1.2, zorder=1))
    ax.text(s+5, s*0.97, 'Goal\nregion', ha='center', va='top',
            fontsize=7, color='#8b1a1a', fontweight='bold')

    for obs in env.obstacles:
        if isinstance(obs, CircleObstacle):
            ax.add_patch(patches.Circle((obs.cx, obs.cy), obs.r,
                         fc='steelblue', ec='navy', alpha=0.7, lw=1.2))
        elif isinstance(obs, RectObstacle):
            ax.add_patch(patches.Rectangle(
                (obs.cx - obs.w/2, obs.cy - obs.h/2), obs.w, obs.h,
                fc='steelblue', ec='navy', alpha=0.7, lw=1.2))
        elif isinstance(obs, TriangleObstacle):
            ax.add_patch(plt.Polygon([obs.p1, obs.p2, obs.p3],
                         fc='steelblue', ec='navy', alpha=0.7, lw=1.2))

    if env.start is not None:
        ax.plot(*env.start, 'go', ms=10, zorder=6)
        ax.annotate('Start', env.start, xytext=(6, 4),
                    textcoords='offset points', fontsize=8, color='green')
    if env.goal is not None:
        ax.plot(*env.goal, 'r*', ms=14, zorder=6)
        ax.annotate('Goal', env.goal, xytext=(6, 4),
                    textcoords='offset points', fontsize=8, color='red')


def make_animation(result: Result, save_path: str, interval: int = 150):
    env = result.env
    ga  = result.ga
    snapshots = ga.snapshots
    s = env.size

    # 3-panel: Workspace | C-space | Fitness
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(f"GA Evolution — {result.label}", fontsize=12, fontweight='bold')

    # ── Panel 1: Workspace ───────────────
    _draw_env_static(axes[0], env)
    axes[0].set_title("Workspace")
    path_line, = axes[0].plot([], [], 'o--', color='orange',
                               ms=5, lw=2.0, zorder=5, label='Best path')
    info_text = axes[0].text(
        0.02, 0.98, '', transform=axes[0].transAxes,
        va='top', ha='left', fontsize=9,
        bbox=dict(fc='white', alpha=0.8, ec='gray', lw=0.8)
    )
    axes[0].legend(loc='lower right', fontsize=8)

    # ── Panel 2: C-space ─────────────────
    ax_cs = axes[1]
    ax_cs.set_title("C-space (inflated map)")
    ax_cs.imshow(env.cspace_map, origin='lower',
                 extent=[0, s, 0, s], cmap='Blues', alpha=0.6, vmin=0, vmax=1)
    ax_cs.imshow(env.obstacle_map, origin='lower',
                 extent=[0, s, 0, s], cmap='binary', alpha=0.5, vmin=0, vmax=1)
    ax_cs.set_xlim(-12, s + 12); ax_cs.set_ylim(0, s)
    ax_cs.set_aspect('equal'); ax_cs.grid(True, alpha=0.2)
    ax_cs.set_xlabel("x"); ax_cs.set_ylabel("y")
    # Start/Goal regions on C-space
    ax_cs.add_patch(patches.Rectangle((-10, 0), 10, s,
                    fc='#2ecc71', ec='#27ae60', alpha=0.18, lw=1.2, zorder=1))
    ax_cs.add_patch(patches.Rectangle((s, 0), 10, s,
                    fc='#e74c3c', ec='#c0392b', alpha=0.18, lw=1.2, zorder=1))
    if env.start is not None:
        ax_cs.plot(*env.start, 'go', ms=10, zorder=6)
    if env.goal is not None:
        ax_cs.plot(*env.goal, 'r*', ms=14, zorder=6)
    cspace_path, = ax_cs.plot([], [], 'o--', color='orange',
                               ms=5, lw=2.0, zorder=5)

    # ── Panel 3: Fitness curve ────────────
    max_gen = snapshots[-1][0]
    ax_fit = axes[2]
    FITNESS_Y_CAP = 500
    ax_fit.set_xlim(0, max_gen + 10)
    ax_fit.set_ylim(0, FITNESS_Y_CAP)
    ax_fit.set_xlabel("Generation"); ax_fit.set_ylabel("Fitness")
    ax_fit.set_title("Fitness vs Generation")
    ax_fit.grid(True, alpha=0.3)
    ax_fit.plot([min(v, FITNESS_Y_CAP) for v in ga.history_worst],
                color='lightcoral', lw=0.8, alpha=0.3, label='Worst')
    ax_fit.plot([min(v, FITNESS_Y_CAP) for v in ga.history_avg],
                color='steelblue',  lw=1.0, alpha=0.4, label='Avg')
    ax_fit.plot([min(v, FITNESS_Y_CAP) for v in ga.history_best],
                color='darkgreen',  lw=1.5, alpha=0.6, label='Best')
    ax_fit.axhline(y=FITNESS_Y_CAP, color='red', lw=0.8,
                   linestyle='--', alpha=0.5)
    ax_fit.text(0.98, 0.98, "↑ collision region (>500)",
                transform=ax_fit.transAxes, ha='right', va='top',
                fontsize=7, color='red', style='italic')
    for rg in ga.restart_gens:
        ax_fit.axvline(x=rg, color='red', lw=1.0, linestyle='--', alpha=0.6)
    ax_fit.legend(fontsize=8)
    vline    = ax_fit.axvline(x=0, color='black', lw=1.5, linestyle='--', alpha=0.7)
    fit_dot, = ax_fit.plot([], [], 'o', color='darkgreen', ms=7, zorder=5)

    plt.tight_layout()

    def update(i):
        gen, chrom, fit = snapshots[i]
        wps = np.array(ga._decode(chrom))
        # Update both workspace and C-space paths
        path_line.set_data(wps[:, 0], wps[:, 1])
        cspace_path.set_data(wps[:, 0], wps[:, 1])
        pl, nc = env.evaluate_path(ga._decode(chrom))
        info_text.set_text(
            f"Gen        : {gen}\n"
            f"Fitness    : {fit:.1f}\n"
            f"Length     : {pl:.1f}\n"
            f"Collisions : {nc}"
        )
        vline.set_xdata([gen, gen])
        fit_dot.set_data([gen], [fit])
        return path_line, cspace_path, info_text, vline, fit_dot

    ani = animation.FuncAnimation(
        fig, update, frames=len(snapshots),
        interval=interval * 2, blit=True, repeat=True,
    )

    writer = animation.PillowWriter(fps=max(1, 1000 // (interval * 2)))
    ani.save(save_path, writer=writer)

    try:
        durations = [
            interval * 2 if snapshots[i][0] < 50 else interval * 2
            for i in range(len(snapshots))
        ]
        frames_imgs = []
        img = Image.open(save_path)
        for i in range(img.n_frames):
            img.seek(i); frames_imgs.append(img.copy())
        frames_imgs[0].save(save_path, save_all=True,
                            append_images=frames_imgs[1:],
                            loop=0, duration=durations)
        print(f"  Saved (per-frame) → {save_path}")
    except Exception as e:
        print(f"  Saved → {save_path}  ({e})")

    plt.close()


# ──────────────────────────────────────────
# Experiment 1 — Obstacle Density
# ──────────────────────────────────────────

def exp1_obstacle_density():
    print("\n" + "="*55)
    print("Experiment 1 — Obstacle Density  (n_wp=10, pop=100)")
    print("="*55)

    # Generate a shared start/goal so all density configs use the same endpoints
    _ref_env = Environment(**ENV_DEFAULTS)
    _ref_env.set_start_goal()
    shared_start = _ref_env.start.copy()
    shared_goal  = _ref_env.goal.copy()
    print(f"  Shared start : {shared_start}")
    print(f"  Shared goal  : {shared_goal}")

    configs = [
        ("Sparse  (10 obs)",  3,  4,  3),
        ("Medium  (20 obs)",  6,  8,  6),
        ("Dense   (30 obs)", 10, 12,  8),
    ]
    results = []
    for label, nc, nr, nt in configs:
        r = run_single(label, nc, nr, nt, n_waypoints=10, population_size=100,
                       fixed_start=shared_start, fixed_goal=shared_goal)
        results.append(r)

    plot_results(
        results,
        title="Experiment 1 — Obstacle Density (n_waypoints=10, pop=100)",
        save_path="exp1_obstacle_density.png",
    )
    for r in results:
        slug = r.label.split()[0].lower()
        make_animation(r, save_path=f"exp1_{slug}_anim.gif")

    return results


# ──────────────────────────────────────────
# Experiment 2 — n_waypoints
# ──────────────────────────────────────────

def exp2_waypoints():
    print("\n" + "="*55)
    print("Experiment 2 — n_waypoints  (medium density, pop=100)")
    print("="*55)

    results = []
    for nw in [10, 20, 40]:
        r = run_single(f"n_wp = {nw}", 6, 8, 6,
                       n_waypoints=nw, population_size=100)
        results.append(r)

    plot_results(
        results,
        title="Experiment 2 — n_waypoints (medium density, pop=100)",
        save_path="exp2_waypoints.png",
    )
    for r in results:
        slug = r.label.replace(" ", "").replace("=", "")
        make_animation(r, save_path=f"exp2_{slug}_anim.gif")

    return results


# ──────────────────────────────────────────
# Experiment 3 — Population Size
# ──────────────────────────────────────────

def exp3_population():
    print("\n" + "="*55)
    print("Experiment 3 — Population Size  (medium density, n_wp=10)")
    print("="*55)

    results = []
    for pop in [50, 100, 200]:
        r = run_single(f"pop = {pop}", 6, 8, 6,
                       n_waypoints=10, population_size=pop)
        results.append(r)

    plot_results(
        results,
        title="Experiment 3 — Population Size (medium density, n_waypoints=10)",
        save_path="exp3_population.png",
    )
    for r in results:
        slug = r.label.replace(" ", "").replace("=", "")
        make_animation(r, save_path=f"exp3_{slug}_anim.gif")

    return results


# ──────────────────────────────────────────
# Main
# ──────────────────────────────────────────

if __name__ == "__main__":
    print("Starting experiments...")
    print(f"lambda_collision  = {GA_DEFAULTS['lambda_collision']:.0e}")
    print(f"max_generations   = {GA_DEFAULTS['max_generations']}")
    print(f"convergence_window= {GA_DEFAULTS['convergence_window']}")
    print(f"use_restart       = {GA_DEFAULTS['use_restart']}")

    r1 = exp1_obstacle_density()
    r2 = exp2_waypoints()
    r3 = exp3_population()

    print("\n" + "="*55)
    print("Summary")
    print("="*55)
    for r in r1 + r2 + r3:
        print(f"  {r.label:25s} | length={r.path_length:7.2f} "
              f"| col={r.n_collisions} | gen={r.converged_gen} "
              f"| restarts={len(r.restart_gens)}")