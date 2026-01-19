"""Warehouse-style dynamic ACO replanning with multiple robots.

Run with:
	pip install pygame numpy
	python Project.py

Controls: Esc or window close to exit.
"""

import random
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

try:
	import pygame
except ImportError:  # pragma: no cover - hint for missing dependency
	print("pygame not installed. Install it with: pip install pygame")
	sys.exit(1)

import numpy as np


Vec = Tuple[int, int]


@dataclass
class SimConfig:
	grid_size: Vec = (72, 44)
	shelf_rows: int = 6
	shelf_length: int = 64
	shelf_thickness: int = 2
	aisle_width: int = 3
	vertical_aisle_every: int = 12
	vertical_aisle_width: int = 2
	max_falling_boxes: int = 20
	fall_duration_frames: int = 90
	fall_spawn_chance: float = 0.14
	robot_count: int = 3
	ant_count: int = 200
	ant_max_steps: int = 260
	evaporation: float = 0.33  # fast forgetting
	alpha: float = 1.0  # pheromone weight
	beta: float = 3.2  # heuristic weight
	deposit: float = 6.0  # pheromone reward for reaching goal
	replan_interval_frames: int = 6
	cell_px: int = 16
	fps: int = 60
	planning_budget_ms: float = 6.0  # compute budget per robot per replan
	seed: Optional[int] = 7


def manhattan(a: Vec, b: Vec) -> int:
	return abs(a[0] - b[0]) + abs(a[1] - b[1])


class GridWorld:
	def __init__(self, width: int, height: int, cfg: SimConfig):
		self.w = width
		self.h = height
		self.cfg = cfg
		self.static_blocks: Set[Vec] = set()
		self.falling_boxes: Dict[Vec, int] = {}  # pos -> frames remaining
		self.start: Vec = (1, height // 2)
		self.goal: Vec = (width - 2, height // 2)
		if cfg.seed is not None:
			random.seed(cfg.seed)
			np.random.seed(cfg.seed)
		self._build_warehouse_layout()

	def _build_warehouse_layout(self) -> None:
		"""Create shelf rows with aisles and periodic vertical cross-aisles."""
		row_spacing = self.cfg.shelf_thickness + self.cfg.aisle_width
		top_margin = 2
		usable_rows = self.h - 4
		placed_rows = 0
		y = top_margin
		vertical_aisles = set()
		for x in range(2, self.w - 2):
			if (x - 2) % self.cfg.vertical_aisle_every < self.cfg.vertical_aisle_width:
				vertical_aisles.add(x)
		while placed_rows < self.cfg.shelf_rows and y + self.cfg.shelf_thickness <= top_margin + usable_rows:
			for t in range(self.cfg.shelf_thickness):
				shelf_y = y + t
				for x in range(2, 2 + self.cfg.shelf_length):
					if x in vertical_aisles:
						continue
					self.static_blocks.add((x, shelf_y))
			placed_rows += 1
			y += row_spacing

	def is_blocked(self, pos: Vec) -> bool:
		x, y = pos
		if x < 0 or x >= self.w or y < 0 or y >= self.h:
			return True
		if pos in self.static_blocks:
			return True
		if pos in self.falling_boxes:
			return True
		return False

	def free_neighbors(self, pos: Vec) -> List[Vec]:
		x, y = pos
		candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
		return [c for c in candidates if not self.is_blocked(c)]

	def update_dynamic_obstacles(self) -> None:
		to_delete = []
		for cell in list(self.falling_boxes.keys()):
			self.falling_boxes[cell] -= 1
			if self.falling_boxes[cell] <= 0:
				to_delete.append(cell)
		for cell in to_delete:
			self.falling_boxes.pop(cell, None)
		if len(self.falling_boxes) < self.cfg.max_falling_boxes and random.random() < self.cfg.fall_spawn_chance:
			spawn = self._pick_fall_site()
			if spawn:
				self.falling_boxes[spawn] = self.cfg.fall_duration_frames

	def _pick_fall_site(self) -> Optional[Vec]:
		"""Spawn near shelves to mimic boxes falling into aisles."""
		shelf_neighbors: List[Vec] = []
		for x, y in self.static_blocks:
			for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
				n = (x + dx, y + dy)
				if n in self.static_blocks or n == self.start or n == self.goal:
					continue
				if 0 <= n[0] < self.w and 0 <= n[1] < self.h:
					shelf_neighbors.append(n)
		random.shuffle(shelf_neighbors)
		for candidate in shelf_neighbors:
			if candidate in self.falling_boxes:
				continue
			return candidate
		return None

	def docking_pairs(self, count: int) -> List[Tuple[Vec, Vec]]:
		"""Return start/goal pairs with starts on left edge and goals at shelf bays."""
		starts: List[Vec] = []
		ys = list(range(1, self.h - 1, max(2, self.cfg.aisle_width)))
		random.shuffle(ys)
		for y in ys:
			if len(starts) >= count:
				break
			candidate = (1, y)
			if not self.is_blocked(candidate):
				starts.append(candidate)
		goals: List[Vec] = []
		for slot in self._shelf_slots():
			if len(goals) >= count:
				break
			if not self.is_blocked(slot):
				goals.append(slot)
		pairs: List[Tuple[Vec, Vec]] = []
		for i in range(min(len(starts), len(goals), count)):
			pairs.append((starts[i], goals[i]))
		return pairs

	def sample_goal(self) -> Optional[Vec]:
		"""Pick a free shelf-adjacent bay as a destination."""
		slots = self._shelf_slots()
		random.shuffle(slots)
		for slot in slots:
			if not self.is_blocked(slot):
				return slot
		return None

	def _shelf_slots(self) -> List[Vec]:
		"""Cells adjacent to shelves (bays) that robots can reach."""
		slots: List[Vec] = []
		for x, y in self.static_blocks:
			for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
				cell = (x + dx, y + dy)
				if cell in self.static_blocks:
					continue
				if 0 <= cell[0] < self.w and 0 <= cell[1] < self.h:
					slots.append(cell)
		return slots

	def is_path_clear(self, path: Sequence[Vec]) -> bool:
		return all(not self.is_blocked(p) for p in path)


class ACOPlanner:
	def __init__(self, world: GridWorld, cfg: SimConfig, start: Vec, goal: Vec):
		self.world = world
		self.cfg = cfg
		self.start = start
		self.goal = goal
		self.pheromone = np.full((world.w, world.h), 1.0, dtype=np.float32)
		self.best_path: Optional[List[Vec]] = None

	def update_terminals(self, start: Vec, goal: Vec) -> None:
		self.start = start
		self.goal = goal

	def evaporate(self) -> None:
		self.pheromone *= (1.0 - self.cfg.evaporation)
		np.maximum(self.pheromone, 0.05, out=self.pheromone)

	def run_iteration(self) -> Optional[List[Vec]]:
		max_len = max(20, int(manhattan(self.start, self.goal) * 2.2))
		paths: List[List[Vec]] = []
		for _ in range(self.cfg.ant_count):
			path = self._walk_ant(max_len)
			if path and path[-1] == self.goal and len(path) <= max_len:
				paths.append(path)
		self.evaporate()
		self._deposit(paths)
		if not paths:
			# If the current best is far longer than allowed, reset pheromones.
			if self.best_path and len(self.best_path) > max_len * 1.5:
				self.pheromone.fill(1.0)
				self.best_path = None
			return None
		best = min(paths, key=len)
		if self.best_path is None or len(best) < len(self.best_path):
			self.best_path = best
		return best

	def _walk_ant(self, max_len: int) -> Optional[List[Vec]]:
		pos = self.start
		path = [pos]
		visited = {pos}
		last_dir: Optional[Vec] = None
		for _ in range(self.cfg.ant_max_steps):
			if pos == self.goal:
				return path
			if len(path) > max_len:
				return None
			neighbors = self.world.free_neighbors(pos)
			if not neighbors:
				return None
			scores = []
			for nb in neighbors:
				dx = nb[0] - pos[0]
				dy = nb[1] - pos[1]
				dir_vec = (dx, dy)
				tau = self.pheromone[nb[0], nb[1]] ** self.cfg.alpha
				eta = (1.0 / (1 + manhattan(nb, self.goal))) ** self.cfg.beta
				score = tau * eta
				if nb in visited:
					score *= 0.08  # still punish revisits, but allow some exploration
				if last_dir is not None and dir_vec == last_dir:
					score *= 1.2  # modest heading persistence
				if last_dir is not None and dir_vec != last_dir:
					score *= 0.95  # lighter turn penalty
				scores.append(score)
			total = sum(scores)
			if total == 0:
				return None
			# epsilon-greedy: allow more exploration to find shorter detours
			if random.random() > 0.12:
				idx = int(np.argmax(scores))
				chosen = neighbors[idx]
			else:
				r = random.random() * total
				accum = 0.0
				chosen = neighbors[0]
				for nb, sc in zip(neighbors, scores):
					accum += sc
					if accum >= r:
						chosen = nb
						break
			last_dir = (chosen[0] - pos[0], chosen[1] - pos[1])
			pos = chosen
			path.append(pos)
			visited.add(pos)
		return None

	def _deposit(self, paths: List[List[Vec]]) -> None:
		if not paths:
			return
		for path in paths:
			reward = self.cfg.deposit / max(1, len(path))
			for cell in path:
				self.pheromone[cell[0], cell[1]] += reward

	def get_path(self) -> Optional[List[Vec]]:
		return self.best_path


class Robot:
	def __init__(self, world: GridWorld, start: Vec, goal: Vec, color: Tuple[int, int, int]):
		self.world = world
		self.start = start
		self.position = start
		self.goal = goal
		self.path: List[Vec] = []
		self.color = color

	def reached_goal(self) -> bool:
		return self.position == self.goal and not self.path

	def needs_replan(self) -> bool:
		if not self.path:
			return True
		return not self.world.is_path_clear(self.path)

	def set_path(self, path: Optional[List[Vec]]) -> None:
		self.path = [] if path is None else path

	def step(self) -> None:
		if not self.path:
			return
		if self.world.is_blocked(self.path[0]):
			self.path = []
			return
		self.position = self.path.pop(0)


class Visualizer:
	def __init__(self, world: GridWorld, cfg: SimConfig):
		self.world = world
		self.cfg = cfg
		w_px = world.w * cfg.cell_px
		h_px = world.h * cfg.cell_px
		self.screen = pygame.display.set_mode((w_px, h_px), pygame.DOUBLEBUF)
		pygame.display.set_caption("Warehouse ACO Replanning")
		self.font = pygame.font.SysFont("consolas", 18)

	def draw(self, robots: List[Robot], planners: List[ACOPlanner]) -> None:
		c = self.cfg
		self.screen.fill((18, 18, 22))
		# Use the first planner for pheromone heatmap (they share the same world).
		heat_planner = planners[0] if planners else None
		for x in range(self.world.w):
			for y in range(self.world.h):
				rect = pygame.Rect(x * c.cell_px, y * c.cell_px, c.cell_px, c.cell_px)
				if (x, y) in self.world.static_blocks:
					pygame.draw.rect(self.screen, (70, 70, 90), rect)
				elif (x, y) in self.world.falling_boxes:
					pygame.draw.rect(self.screen, (255, 140, 0), rect)
				else:
					shade = 24
					if heat_planner is not None:
						tau = heat_planner.pheromone[x, y]
						shade = max(20, min(200, int(tau * 8)))
					pygame.draw.rect(self.screen, (shade, shade, 255 - shade // 2), rect)

		for r in robots:
			sx, sy = r.start
			gx, gy = r.goal
			start_rect = pygame.Rect(sx * c.cell_px, sy * c.cell_px, c.cell_px, c.cell_px)
			goal_rect = pygame.Rect(gx * c.cell_px, gy * c.cell_px, c.cell_px, c.cell_px)
			pygame.draw.rect(self.screen, (120, 200, 255), start_rect)
			pygame.draw.rect(self.screen, (120, 255, 160), goal_rect)

		for planner, robot in zip(planners, robots):
			if planner.best_path:
				self._draw_path(planner.best_path, robot.color)
			if robot.path:
				self._draw_path([robot.position] + robot.path, robot.color)
			self._draw_robot(robot.position, robot.color)

		text = self.font.render("Esc: quit | Warehouse ACO", True, (220, 220, 220))
		self.screen.blit(text, (10, 8))
		pygame.display.flip()

	def _draw_path(self, path: Sequence[Vec], color: Tuple[int, int, int]) -> None:
		if len(path) < 2:
			return
		pts = [self._center(cell) for cell in path]
		pygame.draw.lines(self.screen, color, False, pts, 3)

	def _draw_robot(self, pos: Vec, color: Tuple[int, int, int]) -> None:
		x, y = self._center(pos)
		pygame.draw.circle(self.screen, color, (int(x), int(y)), self.cfg.cell_px // 2)

	def _center(self, cell: Vec) -> Tuple[float, float]:
		return (
			cell[0] * self.cfg.cell_px + self.cfg.cell_px / 2,
			cell[1] * self.cfg.cell_px + self.cfg.cell_px / 2,
		)


def main() -> None:
	cfg = SimConfig()
	world = GridWorld(cfg.grid_size[0], cfg.grid_size[1], cfg)
	docking = world.docking_pairs(cfg.robot_count)
	if not docking:
		print("No free docking spots; adjust layout size")
		return

	palette = [(0, 255, 255), (255, 255, 0), (255, 100, 200), (0, 255, 120), (255, 170, 0)]
	robots: List[Robot] = []
	planners: List[ACOPlanner] = []
	for i, (start, goal) in enumerate(docking):
		color = palette[i % len(palette)]
		robots.append(Robot(world, start=start, goal=goal, color=color))
		planners.append(ACOPlanner(world, cfg, start=start, goal=goal))

	pygame.init()
	clock = pygame.time.Clock()
	viz = Visualizer(world, cfg)
	frame = 0

	running = True
	while running:
		frame += 1
		for event in pygame.event.get():
			if event.type == pygame.QUIT:
				running = False
			if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
				running = False

		world.update_dynamic_obstacles()

		for robot, planner in zip(robots, planners):
			if robot.reached_goal():
				new_goal = world.sample_goal()
				if new_goal:
					robot.goal = new_goal
					planner.update_terminals(start=robot.position, goal=robot.goal)
					planner.best_path = None
					robot.path = []
			if frame % cfg.replan_interval_frames == 0 or robot.needs_replan():
				planner.update_terminals(start=robot.position, goal=robot.goal)
				best = None
				start_time = time.perf_counter()
				budget = cfg.planning_budget_ms / 1000.0
				while time.perf_counter() - start_time < budget:
					candidate = planner.run_iteration()
					if candidate and (best is None or len(candidate) < len(best)):
						best = candidate
				if best is None:
					best = planner.best_path
				robot.set_path(best)
			robot.step()

		viz.draw(robots, planners)
		clock.tick(cfg.fps)

	pygame.quit()


if __name__ == "__main__":
	main()
