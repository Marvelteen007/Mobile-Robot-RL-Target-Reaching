# mobile_robot_env.py
# PyBullet differential-drive target reaching environment with random obstacles.
# Observations are in *error space*: target - robot state, expressed in the robot frame.
# Action space: [v, omega] (linear and angular velocity commands).
# Added features:
#   - Curriculum support via set_curriculum()
#   - Domain randomization (mass, friction, action/obs noise, dt jitter, sensor noise)
#   - Configurable lidar: FOV and number of sectors (returns per-sector min ranges)
# Author: ChatGPT

import gym
import numpy as np
import pybullet as p
import pybullet_data
from gym import spaces

def rotz(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]], dtype=np.float32)

class DiffDriveTargetEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self,
                 render=False,
                 world_size=6.0,
                 max_steps=600,
                 obstacle_count=8,
                 robot_radius=0.15,
                 target_radius=0.2,
                 dt=1/60.0,
                 v_limits=(0.0, 1.0),     # m/s
                 w_limits=(-2.0, 2.0),    # rad/s
                 lidar_fov=np.pi,         # radians, centered at robot forward (±FOV/2 around front)
                 lidar_sectors=16,        # number of sectors reported in observation
                 lidar_max_range=6.0,
                 obs_noise_std=0.01,      # Gaussian noise std on obs terms
                 sensor_dropout_prob=0.0, # prob a lidar sector returns max range
                 action_noise_std=0.0,    # Gaussian noise on actions at env side (domain rand)
                 seed=None):
        super().__init__()
        self.render_gui = render
        self.base_world_size = world_size
        self.world_size = world_size
        self.max_steps = max_steps
        self.base_obstacle_count = obstacle_count
        self.obstacle_count = obstacle_count
        self.robot_radius = robot_radius
        self.target_radius = target_radius
        self.base_dt = dt
        self.dt = dt
        self.v_min, self.v_max = v_limits
        self.w_min, self.w_max = w_limits
        self.lidar_fov = float(lidar_fov)
        self.lidar_sectors = int(lidar_sectors)
        self.lidar_max_range = float(lidar_max_range)
        self.obs_noise_std = float(obs_noise_std)
        self.sensor_dropout_prob = float(sensor_dropout_prob)
        self.action_noise_std = float(action_noise_std)

        self.np_random, _ = gym.utils.seeding.np_random(seed)
        self.client = None
        self.plane_id = None
        self.robot_id = None
        self.target_pos = None
        self.step_count = 0
        self.curriculum = None  # dict with possible keys to override params per reset

        # Observation includes:
        # [ex, ey, e_heading, distance, v, w] + lidar_sectors distances normalized [0,1]
        obs_dim = 6 + self.lidar_sectors
        high = np.array([np.inf]*obs_dim, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        # Actions: [v, w]
        self.action_space = spaces.Box(low=np.array([self.v_min, self.w_min], dtype=np.float32),
                                       high=np.array([self.v_max, self.w_max], dtype=np.float32),
                                       dtype=np.float32)

    # --------------------- public controls ---------------------
    def set_curriculum(self, **kwargs):
        """Set curriculum parameters that will be applied on next reset().
        Supported keys:
          - world_size, obstacle_count, target_min_dist, target_radius, v_limits, w_limits,
            lidar_fov, lidar_sectors, obs_noise_std, sensor_dropout_prob, action_noise_std, dt
        """
        self.curriculum = dict(kwargs)

    def set_params(self, **kwargs):
        """Immediately update parameters (use with care during an episode)."""
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)

    # --------------------- sim setup ---------------------
    def connect(self):
        if self.client is not None:
            return
        if self.render_gui:
            self.client = p.connect(p.GUI)
        else:
            self.client = p.connect(p.DIRECT)
        p.setTimeStep(self.dt, physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        self.plane_id = p.loadURDF("plane.urdf")
        p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        p.configureDebugVisualizer(p.COV_ENABLE_TINY_RENDERER, 0)

    def _spawn_robot(self, start_xy=(0.0, 0.0), theta=0.0):
        # Simple cylinder robot
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=self.robot_radius, height=0.2)
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=self.robot_radius, length=0.2,
                                  rgbaColor=[0.1, 0.4, 0.9, 1.0])
        mass = float(self.np_random.uniform(1.5, 3.0))  # domain randomization
        z = 0.1
        self.robot_id = p.createMultiBody(baseMass=mass,
                                          baseCollisionShapeIndex=col,
                                          baseVisualShapeIndex=vis,
                                          basePosition=[start_xy[0], start_xy[1], z],
                                          baseOrientation=p.getQuaternionFromEuler([0, 0, theta]))
        # Randomized friction
        p.changeDynamics(self.robot_id, -1,
                         lateralFriction=float(self.np_random.uniform(0.6, 1.2)),
                         rollingFriction=0.0, spinningFriction=0.0)

    def _spawn_target(self):
        col = p.createCollisionShape(p.GEOM_SPHERE, radius=0.05)
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.05, rgbaColor=[0.9, 0.2, 0.2, 1.0])
        z = 0.05
        self.target_id = p.createMultiBody(baseMass=0,
                                           baseCollisionShapeIndex=col,
                                           baseVisualShapeIndex=vis,
                                           basePosition=[self.target_pos[0], self.target_pos[1], z])

    def _random_nonoverlap_xy(self, margin=0.5):
        L = self.world_size * 0.5
        return self.np_random.uniform(low=-L+margin, high=L-margin, size=(2,))

    def _spawn_obstacles(self):
        self.obstacle_ids = []
        max_tries = 200
        L = self.world_size * 0.5
        robot_xy, _ = self._get_robot_xytheta()
        for _ in range(self.obstacle_count):
            for _try in range(max_tries):
                x = self.np_random.uniform(-L+0.3, L-0.3)
                y = self.np_random.uniform(-L+0.3, L-0.3)
                if np.linalg.norm([x - robot_xy[0], y - robot_xy[1]]) < 0.8:
                    continue
                if np.linalg.norm([x - self.target_pos[0], y - self.target_pos[1]]) < 0.8:
                    continue
                half_extents = self.np_random.uniform(0.1, 0.35, size=2)
                col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half_extents[0], half_extents[1], 0.25])
                vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half_extents[0], half_extents[1], 0.25],
                                          rgbaColor=[0.3, 0.3, 0.3, 1.0])
                bid = p.createMultiBody(baseMass=0.0,
                                        baseCollisionShapeIndex=col,
                                        baseVisualShapeIndex=vis,
                                        basePosition=[x, y, 0.25])
                self.obstacle_ids.append(bid)
                break

    def _get_robot_xytheta(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        eul = p.getEulerFromQuaternion(orn)
        return np.array(pos[:2], dtype=np.float32), np.array([eul[2]], dtype=np.float32)

    # --------------------- sensing ---------------------
    def _lidar_sector_ranges(self, x, y, theta):
        # sectors evenly spaced in [-fov/2, +fov/2] around the forward direction
        if self.lidar_sectors <= 0:
            return np.zeros(0, dtype=np.float32)

        sector_angles = np.linspace(-self.lidar_fov/2.0, self.lidar_fov/2.0, self.lidar_sectors)
        base_pos = np.array([x, y, 0.1])
        ranges = np.full(self.lidar_sectors, self.lidar_max_range, dtype=np.float32)

        for i, ang in enumerate(sector_angles):
            ray_dir_world = rotz(theta) @ np.array([np.cos(ang), np.sin(ang), 0.0])
            to_pos = base_pos + self.lidar_max_range * ray_dir_world
            res = p.rayTest(base_pos, to_pos)
            hit_frac = res[0][2]  # [0-1], -1 if no hit
            if hit_frac >= 0.0:
                ranges[i] = float(hit_frac * self.lidar_max_range)

        # Sensor dropout
        if self.sensor_dropout_prob > 0.0:
            mask = self.np_random.random(self.lidar_sectors) < self.sensor_dropout_prob
            ranges[mask] = self.lidar_max_range

        # Normalize to [0,1]
        ranges = np.clip(ranges / self.lidar_max_range, 0.0, 1.0)
        return ranges

    def _compute_error_obs(self):
        (x, y), theta = self._get_robot_xytheta()
        dx = self.target_pos[0] - x
        dy = self.target_pos[1] - y
        R = rotz(-theta[0])
        e_xy = R @ np.array([dx, dy, 0.0])
        ex, ey = float(e_xy[0]), float(e_xy[1])
        dist = float(np.hypot(dx, dy))
        e_heading = float(np.arctan2(ey, ex))  # heading angle to target in robot frame
        v, w = self.last_action if hasattr(self, 'last_action') else (0.0, 0.0)

        # Lidar sectors
        lidar = self._lidar_sector_ranges(x, y, theta[0])

        obs = np.concatenate(([ex, ey, e_heading, dist, float(v), float(w)], lidar.astype(np.float32))).astype(np.float32)

        # Add observation noise
        if self.obs_noise_std > 0.0:
            noise = self.np_random.normal(0.0, self.obs_noise_std, size=obs.shape).astype(np.float32)
            obs = obs + noise
        return obs

    def _collided(self):
        for other in range(p.getNumBodies(self.client)):
            if other == self.robot_id:
                continue
            pts = p.getContactPoints(self.robot_id, other)
            if len(pts) > 0:
                return True
        return False

    # --------------------- Gym API ---------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Apply curriculum params for this episode
        if self.curriculum is not None:
            for k, v in self.curriculum.items():
                if k == 'v_limits':
                    self.v_min, self.v_max = v
                elif k == 'w_limits':
                    self.w_min, self.w_max = v
                else:
                    setattr(self, k, v)

        # Random dt jitter (domain rand)
        self.dt = float(self.base_dt * self.np_random.uniform(0.9, 1.1))
        self.connect()
        p.resetSimulation(physicsClientId=self.client)
        p.setTimeStep(self.dt, physicsClientId=self.client)
        self.plane_id = p.loadURDF("plane.urdf")

        # Randomize start pose
        start_xy = self._random_nonoverlap_xy(margin=0.8)
        start_theta = self.np_random.uniform(-np.pi, np.pi)
        self._spawn_robot(tuple(start_xy), start_theta)

        # Target min distance (curriculum) defaults
        target_min_dist = self.curriculum.get('target_min_dist', 2.0) if self.curriculum else 2.0
        # Randomize target
        for _ in range(1000):
            tgt = self._random_nonoverlap_xy(margin=0.8)
            if np.linalg.norm(tgt - start_xy) > target_min_dist:
                self.target_pos = tgt
                break
        self._spawn_target()

        # Obstacles
        self._spawn_obstacles()

        self.step_count = 0
        self.last_action = np.array([0.0, 0.0], dtype=np.float32)
        obs = self._compute_error_obs()
        return obs, {}

    def step(self, action):
        self.step_count += 1
        # Apply env-side action noise (domain randomization)
        if self.action_noise_std > 0.0:
            action = action + self.np_random.normal(0.0, self.action_noise_std, size=2)

        v = float(np.clip(action[0], self.v_min, self.v_max))
        w = float(np.clip(action[1], self.w_min, self.w_max))
        self.last_action = np.array([v, w], dtype=np.float32)

        # Kinematic update: approximate diff drive
        (x, y), theta = self._get_robot_xytheta()
        vx = v * np.cos(theta[0])
        vy = v * np.sin(theta[0])
        p.resetBaseVelocity(self.robot_id, linearVelocity=[vx, vy, 0.0], angularVelocity=[0.0, 0.0, w])
        p.stepSimulation()

        obs = self._compute_error_obs()
        dist = float(obs[3])
        collided = self._collided()
        success = dist < self.target_radius

        # Reward shaping
        progress_reward = -0.1 * dist
        smooth_penalty = -0.01 * (v**2 + 0.1*w**2)
        obstacle_buffer_penalty = 0.0
        # penalize being too close in any lidar sector
        if self.lidar_sectors > 0:
            min_norm = float(np.min(obs[6:]))  # 0 near, 1 far (normalized)
            obstacle_buffer_penalty = -0.2 * max(0.0, 0.5 - min_norm)  # encourage staying beyond ~0.5*max_range

        reward = progress_reward + smooth_penalty + obstacle_buffer_penalty
        if collided:
            reward -= 5.0
        if success:
            reward += 10.0

        terminated = bool(success)
        truncated = bool(self.step_count >= self.max_steps or collided)

        info = {
            "distance": float(dist),
            "success": success,
            "collided": collided
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        if self.client is not None:
            p.disconnect(self.client)
            self.client = None
