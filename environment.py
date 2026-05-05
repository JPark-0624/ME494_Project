import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.ndimage import binary_dilation
from dataclasses import dataclass
from typing import List, Tuple


# ──────────────────────────────────────────
# Obstacle definitions
# ──────────────────────────────────────────

@dataclass
class CircleObstacle:
    cx: float
    cy: float
    r: float

@dataclass
class RectObstacle:
    cx: float
    cy: float
    w: float
    h: float

@dataclass
class TriangleObstacle:
    p1: Tuple[float, float]
    p2: Tuple[float, float]
    p3: Tuple[float, float]


# ──────────────────────────────────────────
# Environment
# ──────────────────────────────────────────

class Environment:
    # Region widths (world units)
    START_REGION_X = (-10.0,  0.0)
    GOAL_REGION_X  = (100.0, 110.0)

    def __init__(
        self,
        size: float = 100.0,
        resolution: float = 1.0,      # 1 pixel = 0.5 units  ← higher accuracy
        robot_radius: float = 2.0,
        seed: int = None,
    ):
        self.size = size
        self.resolution = resolution
        self.robot_radius = robot_radius
        self.grid_size = int(size / resolution)

        self.rng = np.random.default_rng(seed)

        self.obstacles: list = []
        self.start: np.ndarray = None
        self.goal: np.ndarray = None

        # Maps (built after obstacles are added)
        self.obstacle_map: np.ndarray = None      # raw obstacle map
        self.cspace_map: np.ndarray = None        # inflated (C-space) map

    # ── coordinate helpers ────────────────

    def _to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """World coordinates → grid indices (col, row)."""
        col = int(np.clip(x / self.resolution, 0, self.grid_size - 1))
        row = int(np.clip(y / self.resolution, 0, self.grid_size - 1))
        return col, row

    # ── obstacle placement ────────────────

    def add_circle(self, cx, cy, r):
        self.obstacles.append(CircleObstacle(cx, cy, r))

    def add_rect(self, cx, cy, w, h):
        self.obstacles.append(RectObstacle(cx, cy, w, h))

    def add_triangle(self, p1, p2, p3):
        self.obstacles.append(TriangleObstacle(p1, p2, p3))

    def _obstacle_radius(self, obs) -> float:
        """Approximate bounding radius for overlap check."""
        if isinstance(obs, CircleObstacle):
            return obs.r
        elif isinstance(obs, RectObstacle):
            return max(obs.w, obs.h) / 2
        elif isinstance(obs, TriangleObstacle):
            cx = (obs.p1[0]+obs.p2[0]+obs.p3[0]) / 3
            cy = (obs.p1[1]+obs.p2[1]+obs.p3[1]) / 3
            return max(np.hypot(p[0]-cx, p[1]-cy)
                       for p in [obs.p1, obs.p2, obs.p3])
        return 0.0

    def _obstacle_center(self, obs) -> Tuple[float, float]:
        """Approximate center for overlap check."""
        if isinstance(obs, CircleObstacle):
            return obs.cx, obs.cy
        elif isinstance(obs, RectObstacle):
            return obs.cx, obs.cy
        elif isinstance(obs, TriangleObstacle):
            return ((obs.p1[0]+obs.p2[0]+obs.p3[0])/3,
                    (obs.p1[1]+obs.p2[1]+obs.p3[1])/3)
        return 0.0, 0.0

    def _is_overlapping(self, cx: float, cy: float, r: float,
                        min_gap: float = 3.0) -> bool:
        """Check if new obstacle (cx, cy, radius r) overlaps any existing one."""
        for obs in self.obstacles:
            ox, oy = self._obstacle_center(obs)
            or_ = self._obstacle_radius(obs)
            dist = np.hypot(cx - ox, cy - oy)
            if dist < r + or_ + min_gap:
                return True
        return False

    def random_obstacles(self, n_circles=3, n_rects=3, n_triangles=2,
                         min_gap=3.0, max_attempts=200):
        """
        Place obstacles with Poisson-disk style rejection sampling.
        Each new obstacle must be at least min_gap away from all existing ones.
        Obstacles are placed only in x: [10, 90] to avoid start/goal regions.
        """
        s = self.size
        x_lo, x_hi = 10.0, 90.0   # avoid start(-10~0) and goal(100~110) regions
        y_lo, y_hi = 5.0, s - 5.0

        # ── Circles ───────────────────────
        for _ in range(n_circles):
            for _ in range(max_attempts):
                r  = self.rng.uniform(3, 8)
                cx = self.rng.uniform(x_lo + r, x_hi - r)
                cy = self.rng.uniform(y_lo + r, y_hi - r)
                if not self._is_overlapping(cx, cy, r, min_gap):
                    self.add_circle(cx, cy, r)
                    break

        # ── Rectangles ────────────────────
        for _ in range(n_rects):
            for _ in range(max_attempts):
                w  = self.rng.uniform(5, 12)
                h  = self.rng.uniform(5, 12)
                r  = max(w, h) / 2
                cx = self.rng.uniform(x_lo + r, x_hi - r)
                cy = self.rng.uniform(y_lo + r, y_hi - r)
                if not self._is_overlapping(cx, cy, r, min_gap):
                    self.add_rect(cx, cy, w, h)
                    break

        # ── Triangles ─────────────────────
        for _ in range(n_triangles):
            for _ in range(max_attempts):
                size = self.rng.uniform(8, 14)
                cx   = self.rng.uniform(x_lo + size, x_hi - size)
                cy   = self.rng.uniform(y_lo + size, y_hi - size)
                angles = self.rng.uniform(0, 2 * np.pi, 3)
                pts  = [(cx + size*np.cos(a), cy + size*np.sin(a))
                        for a in angles]
                if not self._is_overlapping(cx, cy, size, min_gap):
                    self.add_triangle(*pts)
                    break

    # Region widths (world units)
    START_REGION_X = (-10.0,  0.0)   # x: 0 ~ 10
    GOAL_REGION_X  = (100.0, 110.0)  # x: 90 ~ 100

    def set_start_goal(self):
        s = self.size
        # Start: random point inside starting region
        self.start = np.array([
            self.rng.uniform(*self.START_REGION_X),
            self.rng.uniform(0, s),
        ])
        # Goal: random point inside goal region
        self.goal = np.array([
            self.rng.uniform(*self.GOAL_REGION_X),
            self.rng.uniform(0, s),
        ])

    # ── map building ─────────────────────

    def _rasterize_circle(self, obs: CircleObstacle):
        gs = self.grid_size
        yy, xx = np.ogrid[:gs, :gs]
        cx_g = obs.cx / self.resolution
        cy_g = obs.cy / self.resolution
        r_g  = obs.r  / self.resolution
        mask = (xx - cx_g) ** 2 + (yy - cy_g) ** 2 <= r_g ** 2
        self.obstacle_map |= mask

    def _rasterize_rect(self, obs: RectObstacle):
        gs = self.grid_size
        x0 = int((obs.cx - obs.w / 2) / self.resolution)
        x1 = int((obs.cx + obs.w / 2) / self.resolution)
        y0 = int((obs.cy - obs.h / 2) / self.resolution)
        y1 = int((obs.cy + obs.h / 2) / self.resolution)
        x0, x1 = np.clip([x0, x1], 0, gs - 1)
        y0, y1 = np.clip([y0, y1], 0, gs - 1)
        self.obstacle_map[y0:y1+1, x0:x1+1] = True

    def _rasterize_triangle(self, obs: TriangleObstacle):
        """Fill triangle using barycentric coordinates."""
        gs = self.grid_size
        pts = np.array([obs.p1, obs.p2, obs.p3]) / self.resolution  # grid coords
        yy, xx = np.mgrid[:gs, :gs]
        # Barycentric check
        def sign(p1, p2, p3):
            return (p1[0]-p3[0])*(p2[1]-p3[1]) - (p2[0]-p3[0])*(p1[1]-p3[1])
        d1 = (xx - pts[1,0])*(pts[0,1]-pts[1,1]) - (pts[0,0]-pts[1,0])*(yy - pts[1,1])
        d2 = (xx - pts[2,0])*(pts[1,1]-pts[2,1]) - (pts[1,0]-pts[2,0])*(yy - pts[2,1])
        d3 = (xx - pts[0,0])*(pts[2,1]-pts[0,1]) - (pts[2,0]-pts[0,0])*(yy - pts[0,1])
        has_neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
        has_pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
        self.obstacle_map |= ~(has_neg & has_pos)

    def build_maps(self):
        """Rasterize all obstacles and build C-space map.
        
        Wall boundary is treated as obstacle so the robot (radius r)
        cannot hug the map edge — C-space margin = robot_radius.
        """
        self.obstacle_map = np.zeros((self.grid_size, self.grid_size), dtype=bool)

        for obs in self.obstacles:
            if isinstance(obs, CircleObstacle):
                self._rasterize_circle(obs)
            elif isinstance(obs, RectObstacle):
                self._rasterize_rect(obs)
            elif isinstance(obs, TriangleObstacle):
                self._rasterize_triangle(obs)

        # Add wall boundary as obstacle
        # Left/Right walls are excluded because Start/Goal regions are outside map
        # → only top and bottom walls are added
        self.obstacle_map[0, :]  = True   # bottom wall
        self.obstacle_map[-1, :] = True   # top wall
        # Note: left (x=0) and right (x=100) walls intentionally omitted
        # because start region (x:-10~0) and goal region (x:100~110) are outside

        # Inflate by robot radius → C-space
        # This also inflates the wall boundary inward by robot_radius
        inflate_px = int(np.ceil(self.robot_radius / self.resolution))
        self.cspace_map = binary_dilation(
            self.obstacle_map,
            iterations=inflate_px
        )

    # ── Forward Model ─────────────────────

    def _sample_segment(
        self,
        p1: np.ndarray,
        p2: np.ndarray,
        n_samples: int = None,
    ) -> np.ndarray:
        """Sample points along a segment at resolution density."""
        dist = np.linalg.norm(p2 - p1)
        if n_samples is None:
            n_samples = max(2, int(dist / self.resolution) + 1)
        t = np.linspace(0, 1, n_samples)
        return p1[None, :] + t[:, None] * (p2 - p1)[None, :]

    def _segment_in_collision(self, p1: np.ndarray, p2: np.ndarray) -> bool:
        """Check if segment p1→p2 collides with inflated C-space map."""
        pts = self._sample_segment(p1, p2)
        for pt in pts:
            col, row = self._to_grid(pt[0], pt[1])
            if self.cspace_map[row, col]:
                return True
        return False

    def evaluate_path(self, waypoints: List[Tuple[float, float]]):
        """
        Forward Model: evaluate a path defined by waypoints.

        Parameters
        ----------
        waypoints : list of (x, y) tuples
            Includes start and goal.

        Returns
        -------
        path_length  : float  — total Euclidean length
        n_collisions : int    — number of segments in collision
        """
        if self.cspace_map is None:
            raise RuntimeError("Call build_maps() before evaluate_path().")

        wps = [np.array(w, dtype=float) for w in waypoints]
        path_length  = 0.0
        n_collisions = 0

        for i in range(len(wps) - 1):
            seg_len = float(np.linalg.norm(wps[i+1] - wps[i]))
            path_length += seg_len
            if self._segment_in_collision(wps[i], wps[i+1]):
                n_collisions += 1

        return path_length, n_collisions

    # ── Visualisation ─────────────────────

    def _draw_obstacles_workspace(self, ax):
        """Draw real obstacles on workspace axes."""
        for obs in self.obstacles:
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
                tri = plt.Polygon(
                    [obs.p1, obs.p2, obs.p3],
                    fc='steelblue', ec='navy', alpha=0.7, lw=1.2
                )
                ax.add_patch(tri)

    def _draw_regions(self, ax):
        """Draw semi-transparent start / goal regions."""
        s = self.size
        ax.add_patch(__import__('matplotlib').patches.Rectangle(
            (self.START_REGION_X[0], 0),
            self.START_REGION_X[1] - self.START_REGION_X[0], s,
            fc='#2ecc71', ec='#27ae60', alpha=0.18, lw=1.2, zorder=1
        ))
        ax.text(
            (self.START_REGION_X[0] + self.START_REGION_X[1]) / 2, s * 0.97,
            'Start\nregion', ha='center', va='top', fontsize=8,
            color='#1a7a43', fontweight='bold'
        )
        ax.add_patch(__import__('matplotlib').patches.Rectangle(
            (self.GOAL_REGION_X[0], 0),
            self.GOAL_REGION_X[1] - self.GOAL_REGION_X[0], s,
            fc='#e74c3c', ec='#c0392b', alpha=0.18, lw=1.2, zorder=1
        ))
        ax.text(
            (self.GOAL_REGION_X[0] + self.GOAL_REGION_X[1]) / 2, s * 0.97,
            'Goal\nregion', ha='center', va='top', fontsize=8,
            color='#8b1a1a', fontweight='bold'
        )

    def visualize(
        self,
        waypoints: List[Tuple[float, float]] = None,
        path_length: float = None,
        n_collisions: int = None,
        title: str = "GA Path Planning",
    ):
        """
        Side-by-side visualisation:
        Left  — Workspace (real obstacles + robot radius ring)
        Right — C-space map (inflated obstacles)
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(title, fontsize=14, fontweight='bold')

        s = self.size

        # ── Left: Workspace ──────────────────
        ax = axes[0]
        ax.set_title("Workspace (real simulation)", fontsize=11)
        ax.set_xlim(-12, s + 12); ax.set_ylim(0, s)
        ax.set_aspect('equal'); ax.grid(True, alpha=0.3)
        ax.set_xlabel("x"); ax.set_ylabel("y")

        self._draw_regions(ax)
        self._draw_obstacles_workspace(ax)

        # Start / Goal
        if self.start is not None:
            ax.plot(*self.start, 'go', ms=10, zorder=5, label='Start')
            ax.annotate('Start', self.start, textcoords='offset points',
                        xytext=(6, 4), fontsize=9, color='green')
        if self.goal is not None:
            ax.plot(*self.goal, 'r*', ms=14, zorder=5, label='Goal')
            ax.annotate('Goal', self.goal, textcoords='offset points',
                        xytext=(6, 4), fontsize=9, color='red')

        # Path
        if waypoints is not None:
            wps = np.array(waypoints)
            ax.plot(wps[:, 0], wps[:, 1], 'o--',
                    color='orange', ms=5, lw=1.5, label='Path', zorder=4)
            # Draw robot circle along path
            for pt in wps[1:-1]:
                ax.add_patch(patches.Circle(
                    pt, self.robot_radius,
                    fc='orange', ec='darkorange', alpha=0.15, lw=0.8
                ))
        ax.legend(loc='upper left', fontsize=8)

        # ── Right: C-space ───────────────────
        ax2 = axes[1]
        ax2.set_title("C-space (inflated obstacle map)", fontsize=11)
        self._draw_regions(ax2)
        ax2.imshow(
            self.cspace_map,
            origin='lower',
            extent=[0, s, 0, s],
            cmap='Blues',
            alpha=0.6,
            vmin=0, vmax=1,
        )
        ax2.imshow(
            self.obstacle_map,
            origin='lower',
            extent=[0, s, 0, s],
            cmap='binary',
            alpha=0.5,
            vmin=0, vmax=1,
        )
        ax2.set_xlim(-12, s + 12); ax2.set_ylim(0, s)
        ax2.set_aspect('equal'); ax2.grid(True, alpha=0.2)
        ax2.set_xlabel("x"); ax2.set_ylabel("y")

        if self.start is not None:
            ax2.plot(*self.start, 'go', ms=10, zorder=5)
        if self.goal is not None:
            ax2.plot(*self.goal, 'r*', ms=14, zorder=5)

        if waypoints is not None:
            wps = np.array(waypoints)
            ax2.plot(wps[:, 0], wps[:, 1], 'o--',
                     color='orange', ms=5, lw=1.5, zorder=4)

        # Stats annotation
        if path_length is not None and n_collisions is not None:
            fitness_text = (
                f"Path length : {path_length:.2f}\n"
                f"Collisions  : {n_collisions}\n"
            )
            ax2.text(
                0.02, 0.98, fitness_text,
                transform=ax2.transAxes,
                va='top', ha='left', fontsize=9,
                bbox=dict(fc='white', alpha=0.8, ec='gray', lw=0.8)
            )

        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/environment_test.png', dpi=150, bbox_inches='tight')
        plt.show()
        print("Saved → environment_test.png")