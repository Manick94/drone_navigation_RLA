"""
DroneMazeEnv — Autonomous Drone Navigation in a 3D Maze.

Observation (13-dim):
    [pos(3), euler_angles(3), goal_relative(3), velocity(3), nearest_obstacle_dist(1)]

Action (4-dim, continuous [-1, 1]):
    [throttle, pitch_cmd, roll_cmd, yaw_cmd]
"""

import time
from typing import Optional, List, Tuple, Any, Dict

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data


# ---------------------------------------------------------------------------
# Maze definitions — each entry specifies walls as (cx, cy, cz, hx, hy, hz)
# where c* = center and h* = half-extent.  Start/goal are [x, y, z].
# ---------------------------------------------------------------------------
MAZES: List[Dict[str, Any]] = [
    {   # ── Maze 0: Beginner ──────────────────────────────────────────────
        'walls': [
            # Outer boundary
            ( 0.0,  5.0, 1.0, 5.0, 0.15, 1.0),
            ( 0.0, -5.0, 1.0, 5.0, 0.15, 1.0),
            ( 5.0,  0.0, 1.0, 0.15, 5.0, 1.0),
            (-5.0,  0.0, 1.0, 0.15, 5.0, 1.0),
            # Inner walls
            (-2.0,  1.5, 1.0, 2.0, 0.15, 1.0),
            ( 2.0, -1.5, 1.0, 2.0, 0.15, 1.0),
            ( 0.5,  0.0, 1.5, 0.15, 2.0, 0.5),
        ],
        'start': [-4.0, -4.0, 1.5],
        'goal':  [ 4.0,  4.0, 1.5],
    },
    {   # ── Maze 1: Intermediate ──────────────────────────────────────────
        'walls': [
            ( 0.0,  5.0, 1.0, 5.0, 0.15, 1.0),
            ( 0.0, -5.0, 1.0, 5.0, 0.15, 1.0),
            ( 5.0,  0.0, 1.0, 0.15, 5.0, 1.0),
            (-5.0,  0.0, 1.0, 0.15, 5.0, 1.0),
            (-3.0,  1.0, 1.0, 0.15, 3.5, 1.0),
            ( 3.0, -1.0, 1.0, 0.15, 3.5, 1.0),
            ( 0.0,  2.5, 1.0, 3.5, 0.15, 1.0),
            ( 0.0, -2.5, 1.0, 3.5, 0.15, 1.0),
            (-1.0,  0.0, 2.0, 0.15, 0.15, 2.0),  # tall post
        ],
        'start': [-4.0,  0.0, 1.5],
        'goal':  [ 4.0,  0.0, 1.5],
    },
    {   # ── Maze 2: Advanced (evaluation / unseen) ────────────────────────
        'walls': [
            ( 0.0,  5.0, 1.0, 5.0, 0.15, 1.0),
            ( 0.0, -5.0, 1.0, 5.0, 0.15, 1.0),
            ( 5.0,  0.0, 1.0, 0.15, 5.0, 1.0),
            (-5.0,  0.0, 1.0, 0.15, 5.0, 1.0),
            (-3.0,  2.0, 1.0, 1.5, 0.15, 1.0),
            (-3.0, -2.0, 1.0, 1.5, 0.15, 1.0),
            ( 3.0,  2.0, 1.0, 1.5, 0.15, 1.0),
            ( 3.0, -2.0, 1.0, 1.5, 0.15, 1.0),
            ( 0.0,  0.0, 1.0, 0.15, 2.0, 1.5),
            (-1.5,  1.0, 1.5, 0.15, 0.15, 1.5),
            ( 1.5, -1.0, 1.5, 0.15, 0.15, 1.5),
        ],
        'start': [-4.0, -4.0, 1.5],
        'goal':  [ 4.0,  4.0, 1.5],
    },
]


class DroneMazeEnv(gym.Env):
    """Custom Gymnasium environment: quadrotor drone in a 3-D PyBullet maze."""

    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        maze_id: int = 0,
        max_steps: int = 1000,
        time_step: float = 1.0 / 60.0,
    ):
        super().__init__()

        self.render_mode = render_mode
        self.maze_id = maze_id % len(MAZES)
        self.max_steps = max_steps
        self.time_step = time_step

        self.observation_space = gym.spaces.Box(
            low=np.full(13, -np.inf, dtype=np.float32),
            high=np.full(13,  np.inf, dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

        # Physics parameters
        self.mass        = 0.5   # kg
        self.gravity     = 9.81  # m/s²
        self.max_thrust  = 15.0  # N (additional above hover)

        # State
        self._client: Optional[int]  = None
        self._drone_id: Optional[int] = None
        self._wall_ids: List[int]     = []
        self._step_count: int         = 0
        self._total_energy: float     = 0.0
        self._prev_dist: float        = 0.0

        cfg = MAZES[self.maze_id]
        self.start_pos = np.array(cfg['start'], dtype=np.float32)
        self.goal_pos  = np.array(cfg['goal'],  dtype=np.float32)

    # ------------------------------------------------------------------ #
    #  Gymnasium interface                                                 #
    # ------------------------------------------------------------------ #

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        cfg = MAZES[self.maze_id]
        self.start_pos = np.array(cfg['start'], dtype=np.float32)
        self.goal_pos  = np.array(cfg['goal'],  dtype=np.float32)
        self._step_count   = 0
        self._total_energy = 0.0
        self._prev_dist    = float(np.linalg.norm(self.goal_pos - self.start_pos))

        self._init_physics()
        self._build_world()

        for _ in range(20):
            p.stepSimulation(physicsClientId=self._client)

        return self._get_obs(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        action = np.clip(action, -1.0, 1.0)
        self._apply_action(action)
        p.stepSimulation(physicsClientId=self._client)

        if self.render_mode == 'human':
            time.sleep(self.time_step)

        self._step_count   += 1
        energy              = float(np.sum(np.abs(action)))
        self._total_energy += energy

        obs = self._get_obs()
        pos, _ = p.getBasePositionAndOrientation(self._drone_id, physicsClientId=self._client)
        pos = np.array(pos, dtype=np.float32)

        dist_to_goal = float(np.linalg.norm(pos - self.goal_pos))
        reached_goal = dist_to_goal < 0.5
        collision    = self._check_collision(pos)

        reward          = self._compute_reward(dist_to_goal, reached_goal, collision, energy)
        self._prev_dist = dist_to_goal

        terminated = reached_goal or collision
        truncated  = self._step_count >= self.max_steps

        info = {
            'reached_goal': reached_goal,
            'collision':    collision,
            'dist_to_goal': dist_to_goal,
            'total_energy': self._total_energy,
            'steps':        self._step_count,
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        pass  # PyBullet GUI handles rendering

    def close(self):
        if self._client is not None:
            try:
                p.disconnect(self._client)
            except Exception:
                pass
            self._client = None

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _init_physics(self):
        if self._client is not None:
            p.resetSimulation(physicsClientId=self._client)
        else:
            if self.render_mode == 'human':
                self._client = p.connect(p.GUI)
                p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self._client)
                p.resetDebugVisualizerCamera(
                    cameraDistance=14, cameraPitch=-40, cameraYaw=45,
                    cameraTargetPosition=[0, 0, 1.5],
                    physicsClientId=self._client,
                )
            else:
                self._client = p.connect(p.DIRECT)

        p.setGravity(0, 0, -self.gravity, physicsClientId=self._client)
        p.setTimeStep(self.time_step,      physicsClientId=self._client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.loadURDF('plane.urdf', physicsClientId=self._client)

    def _build_world(self):
        self._wall_ids = []
        cfg = MAZES[self.maze_id]

        for x, y, z, hx, hy, hz in cfg['walls']:
            col = p.createCollisionShape(
                p.GEOM_BOX, halfExtents=[hx, hy, hz],
                physicsClientId=self._client,
            )
            vis = p.createVisualShape(
                p.GEOM_BOX, halfExtents=[hx, hy, hz],
                rgbaColor=[0.55, 0.55, 0.62, 1.0],
                physicsClientId=self._client,
            )
            wid = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=col,
                baseVisualShapeIndex=vis, basePosition=[x, y, z],
                physicsClientId=self._client,
            )
            self._wall_ids.append(wid)

        # Visual goal marker (no collision)
        vis_goal = p.createVisualShape(
            p.GEOM_SPHERE, radius=0.35,
            rgbaColor=[0.1, 0.9, 0.2, 0.85],
            physicsClientId=self._client,
        )
        p.createMultiBody(
            baseMass=0, baseVisualShapeIndex=vis_goal,
            basePosition=self.goal_pos.tolist(),
            physicsClientId=self._client,
        )

        # Drone body
        col_d = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[0.18, 0.18, 0.06],
            physicsClientId=self._client,
        )
        vis_d = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[0.18, 0.18, 0.06],
            rgbaColor=[0.1, 0.42, 0.92, 1.0],
            physicsClientId=self._client,
        )
        self._drone_id = p.createMultiBody(
            baseMass=self.mass,
            baseCollisionShapeIndex=col_d,
            baseVisualShapeIndex=vis_d,
            basePosition=self.start_pos.tolist(),
            physicsClientId=self._client,
        )
        p.changeDynamics(
            self._drone_id, -1,
            linearDamping=0.85, angularDamping=0.9,
            physicsClientId=self._client,
        )

    def _apply_action(self, action: np.ndarray):
        pos, orn = p.getBasePositionAndOrientation(
            self._drone_id, physicsClientId=self._client
        )
        throttle  = (action[0] + 1.0) * 0.5        # [0, 1]
        pitch_cmd = action[1]
        roll_cmd  = action[2]
        yaw_cmd   = action[3]

        # Hover thrust + throttle offset
        hover = self.mass * self.gravity
        thrust_z = hover * 0.5 + throttle * self.max_thrust

        force_body  = np.array([pitch_cmd * 6.0, roll_cmd * 6.0, thrust_z])
        rot         = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        force_world = rot @ force_body

        p.applyExternalForce(
            self._drone_id, -1, force_world.tolist(), pos,
            p.WORLD_FRAME, physicsClientId=self._client,
        )
        p.applyExternalTorque(
            self._drone_id, -1, [0.0, 0.0, yaw_cmd * 2.0],
            p.LINK_FRAME, physicsClientId=self._client,
        )

    def _get_obs(self) -> np.ndarray:
        pos, orn = p.getBasePositionAndOrientation(
            self._drone_id, physicsClientId=self._client
        )
        vel, _ = p.getBaseVelocity(self._drone_id, physicsClientId=self._client)
        euler  = p.getEulerFromQuaternion(orn)

        pos_a   = np.array(pos,   dtype=np.float32)
        euler_a = np.array(euler, dtype=np.float32)
        vel_a   = np.array(vel,   dtype=np.float32)
        goal_r  = (self.goal_pos - pos_a).astype(np.float32)

        min_dist = 15.0
        for wid in self._wall_ids:
            wpos, _ = p.getBasePositionAndOrientation(wid, physicsClientId=self._client)
            d = float(np.linalg.norm(pos_a - np.array(wpos)))
            if d < min_dist:
                min_dist = d

        return np.concatenate([pos_a, euler_a, goal_r, vel_a, [min_dist]], dtype=np.float32)

    def _check_collision(self, pos: np.ndarray) -> bool:
        if pos[2] < 0.05:
            return True
        if np.any(np.abs(pos[:2]) > 6.0) or pos[2] > 8.0:
            return True
        for wid in self._wall_ids:
            if p.getContactPoints(self._drone_id, wid, physicsClientId=self._client):
                return True
        return False

    def _compute_reward(
        self,
        dist_to_goal: float,
        reached_goal: bool,
        collision: bool,
        energy: float,
    ) -> float:
        reward  = -1.0               # per-step time penalty
        reward -= 0.1 * energy       # energy penalty
        reward += 2.0 * (self._prev_dist - dist_to_goal)  # progress shaping
        if reached_goal:
            reward += 100.0
        if collision:
            reward -= 50.0
        return float(reward)
