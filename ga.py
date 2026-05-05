import numpy as np
from environment import Environment
from typing import List, Tuple


class GeneticAlgorithm:
    def __init__(
        self,
        env: Environment,
        n_waypoints: int = 10,
        population_size: int = 100,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.15,       # ↑ 0.05 → 0.15
        mutation_sigma: float = 15.0,      # ↑ 5.0 → 15.0
        tournament_size: int = 5,
        elitism_ratio: float = 0.05,
        max_generations: int = 1000,
        convergence_window: int = 100,
        lambda_collision: float = 1e6,
        max_segment_dist: float = None,    # max dist between adjacent waypoints (None=auto)
        lambda_segment: float = 10.0,     # penalty per unit over max_segment_dist
        # ── Restart strategy ──────────────
        use_restart: bool = True,          # restart 전략 on/off
        restart_window: int = 200,         # stagnation 판단 window
        restart_threshold: float = 1e5,    # best fitness 이 값 이상이면 collision 있는 상태
        restart_ratio: float = 0.5,        # 하위 N% population 재초기화
        init_sigma: float = 15.0,          # 직선 초기화 노이즈 크기
        seed: int = None,
    ):
        self.env = env
        self.n_waypoints = n_waypoints
        self.pop_size = population_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.tournament_size = tournament_size
        self.n_elite = max(1, int(population_size * elitism_ratio))
        self.max_generations = max_generations
        self.convergence_window = convergence_window
        self.lambda_collision = lambda_collision
        # auto-set max_segment_dist if not provided:
        # straight-line dist / (n_waypoints+1) * 3 → 3배 여유
        if max_segment_dist is None:
            straight = float(np.linalg.norm(
                np.array(env.goal) - np.array(env.start)))
            max_segment_dist = straight / (n_waypoints + 1) * 3.0
        self.max_segment_dist = max_segment_dist
        self.lambda_segment = lambda_segment
        self.use_restart = use_restart
        self.restart_window = restart_window
        self.restart_threshold = restart_threshold
        self.restart_ratio = restart_ratio
        self.init_sigma = init_sigma

        self.rng = np.random.default_rng(seed)
        self.chrom_len = n_waypoints * 2

        self.history_best: List[float] = []
        self.history_avg: List[float]  = []
        self.history_worst: List[float] = []
        self.restart_gens: List[int] = []   # restart 발생한 세대 기록

        self.best_chromosome: np.ndarray = None
        self.best_fitness: float = np.inf

    # ── Chromosome helpers ────────────────

    def _decode(self, chrom: np.ndarray) -> List[Tuple[float, float]]:
        pts = chrom.reshape(-1, 2).tolist()
        return [tuple(self.env.start)] + pts + [tuple(self.env.goal)]

    def _straight_line_chromosome(self) -> np.ndarray:
        """
        Start → Goal 직선을 균등 분할한 점 + Gaussian 노이즈.
        완전 랜덤보다 훨씬 합리적인 시작점.
        """
        s = self.env.size
        t = np.linspace(0, 1, self.n_waypoints + 2)[1:-1]  # start/goal 제외
        base = (self.env.start[None, :]
                + t[:, None] * (self.env.goal - self.env.start)[None, :])
        noise = self.rng.normal(0, self.init_sigma, size=(self.n_waypoints, 2))
        return np.clip((base + noise).flatten(), 0, s)

    def _random_chromosome(self) -> np.ndarray:
        """완전 랜덤 — restart 시 다양성 보충용."""
        s = self.env.size
        return self.rng.uniform(0, s, size=self.chrom_len)

    # ── Fitness ───────────────────────────

    def _fitness(self, chrom: np.ndarray) -> float:
        waypoints = self._decode(chrom)
        path_length, n_collisions = self.env.evaluate_path(waypoints)

        # Segment distance penalty: discourage overly long jumps between waypoints
        wps = np.array(waypoints)
        seg_penalty = 0.0
        for i in range(len(wps) - 1):
            dist = float(np.linalg.norm(wps[i+1] - wps[i]))
            if dist > self.max_segment_dist:
                seg_penalty += (dist - self.max_segment_dist)

        return (path_length
                + self.lambda_collision * n_collisions
                + self.lambda_segment  * seg_penalty)

    def _evaluate_population(self, pop: np.ndarray) -> np.ndarray:
        return np.array([self._fitness(c) for c in pop])

    # ── Selection ─────────────────────────

    def _tournament_select(self, pop: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        idx = self.rng.choice(len(pop), size=self.tournament_size, replace=False)
        winner = idx[np.argmin(fitness[idx])]
        return pop[winner].copy()

    # ── Crossover ─────────────────────────

    def _single_point_crossover(
        self, p1: np.ndarray, p2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.rng.random() > self.crossover_rate:
            return p1.copy(), p2.copy()
        point = self.rng.integers(1, self.n_waypoints) * 2
        c1 = np.concatenate([p1[:point], p2[point:]])
        c2 = np.concatenate([p2[:point], p1[point:]])
        return c1, c2

    # ── Mutation ──────────────────────────

    def _mutate(self, chrom: np.ndarray) -> np.ndarray:
        chrom = chrom.copy()
        s = self.env.size
        for i in range(self.chrom_len):
            if self.rng.random() < self.mutation_rate:
                chrom[i] += self.rng.normal(0, self.mutation_sigma)
                chrom[i] = np.clip(chrom[i], 0, s)
        return chrom

    # ── Restart ───────────────────────────

    def _restart(
        self,
        pop: np.ndarray,
        fitness: np.ndarray,
        gen: int,
        verbose: bool,
    ):
        """
        하위 restart_ratio % population을 재초기화.
        상위 elite는 유지 → 지금까지 찾은 최선은 보존.
        새 염색체는 직선 기반 + 완전 랜덤 절반씩 섞어서 다양성 확보.
        """
        n_restart = int(self.pop_size * self.restart_ratio)
        sorted_idx = np.argsort(fitness)

        # 하위 n_restart개 교체
        restart_idx = sorted_idx[-n_restart:]
        half = n_restart // 2
        for i, idx in enumerate(restart_idx):
            if i < half:
                pop[idx] = self._straight_line_chromosome()
            else:
                pop[idx] = self._random_chromosome()

        self.restart_gens.append(gen)
        if verbose:
            print(f"  *** Restart at gen {gen} "
                  f"(best_fitness={self.best_fitness:.2f}, "
                  f"restarted {n_restart} chromosomes) ***")

        return pop

    # ── Main GA loop ──────────────────────

    def run(self, verbose: bool = True) -> np.ndarray:
        # 직선 기반으로 초기 population 생성
        pop = np.array([
            self._straight_line_chromosome() for _ in range(self.pop_size)
        ])
        fitness = self._evaluate_population(pop)

        self.history_best  = []
        self.history_avg   = []
        self.history_worst = []
        self.best_fitness  = np.inf
        self.best_chromosome = None
        self.restart_gens  = []
        self.snapshots: List[Tuple[int, np.ndarray, float]] = []

        last_restart_gen = -self.restart_window
        max_restarts     = 20   # 최대 restart 횟수 제한
        n_restarts       = 0

        for gen in range(self.max_generations):

            # ── Record history ──────────────
            best_idx  = np.argmin(fitness)
            gen_best  = float(fitness[best_idx])
            gen_avg   = float(np.mean(fitness))
            gen_worst = float(np.max(fitness))

            self.history_best.append(gen_best)
            self.history_avg.append(gen_avg)
            self.history_worst.append(gen_worst)

            if gen_best < self.best_fitness:
                self.best_fitness = gen_best
                self.best_chromosome = pop[best_idx].copy()

            # ── Snapshot ────────────────────
            if (gen < 50 and gen % 2 == 0) or (gen >= 50 and gen % 10 == 0):
                self.snapshots.append((gen, pop[best_idx].copy(), gen_best))

            if verbose and gen % 100 == 0:
                restart_flag = " [R]" if gen in self.restart_gens else ""
                print(f"Gen {gen:5d} | best: {gen_best:12.2f} | "
                      f"avg: {gen_avg:12.2f} | worst: {gen_worst:12.2f}{restart_flag}")

            # ── Convergence check ───────────
            if len(self.history_best) >= self.convergence_window:
                window = self.history_best[-self.convergence_window:]
                w_max = max(window)
                w_min = min(window)
                relative_change = (w_max - w_min) / (w_max + 1e-9)
                if relative_change < 0.001 and w_min < 1e5:
                    if verbose:
                        print(f"Converged at generation {gen} "
                              f"(rel_change={relative_change:.6f})")
                    break

            # ── Max generation reached → force stop ──
            if gen == self.max_generations - 1:
                if verbose:
                    print(f"Max generations ({self.max_generations}) reached. "
                          f"Best fitness: {self.best_fitness:.2f}")
                break

            # ── Restart check ───────────────
            # collision 있는 상태로 restart_window 동안 stagnant하면 restart
            if (self.use_restart
                    and len(self.history_best) >= self.restart_window
                    and self.best_fitness >= self.restart_threshold
                    and gen - last_restart_gen >= self.restart_window):

                window = self.history_best[-self.restart_window:]
                stagnant = (max(window) - min(window)) / (max(window) + 1e-9) < 0.01

                if stagnant and n_restarts < max_restarts:
                    pop = self._restart(pop, fitness, gen, verbose)
                    fitness = self._evaluate_population(pop)
                    last_restart_gen = gen
                    n_restarts += 1
                    # ── Restart 후 이번 세대는 history만 업데이트하고 종료
                    # → 다음 세대부터 새 population으로 정상 진화 시작
                    best_idx  = np.argmin(fitness)
                    gen_best  = float(fitness[best_idx])
                    self.history_best[-1]  = gen_best          # 현 세대 기록 덮어쓰기
                    self.history_avg[-1]   = float(np.mean(fitness))
                    self.history_worst[-1] = float(np.max(fitness))
                    if gen_best < self.best_fitness:
                        self.best_fitness = gen_best
                        self.best_chromosome = pop[best_idx].copy()
                    continue  # 이번 세대 elitism/crossover/mutation 건너뜀

            # ── Elitism ─────────────────────
            sorted_idx = np.argsort(fitness)
            elites = pop[sorted_idx[:self.n_elite]].copy()

            # ── Build next generation ────────
            new_pop = [elites[i] for i in range(self.n_elite)]
            while len(new_pop) < self.pop_size:
                p1 = self._tournament_select(pop, fitness)
                p2 = self._tournament_select(pop, fitness)
                c1, c2 = self._single_point_crossover(p1, p2)
                c1 = self._mutate(c1)
                c2 = self._mutate(c2)
                new_pop.append(c1)
                if len(new_pop) < self.pop_size:
                    new_pop.append(c2)

            pop     = np.array(new_pop)
            fitness = self._evaluate_population(pop)

        if verbose:
            print(f"\nBest fitness  : {self.best_fitness:.2f}")
            print(f"Total restarts: {len(self.restart_gens)}"
                  f" at gens {self.restart_gens}")
            wps = self._decode(self.best_chromosome)
            pl, nc = self.env.evaluate_path(wps)
            print(f"Path length   : {pl:.2f}")
            print(f"Collisions    : {nc}")

        return self.best_chromosome