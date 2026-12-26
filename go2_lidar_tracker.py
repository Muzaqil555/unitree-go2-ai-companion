"""Real Unitree Go2 4D LiDAR L1 (rt/utlidar/cloud) companion & obstacle tracker.

Workflow for real hardware (Unitree Go2 EDU):
1. Front camera (FaceVisionEngine) recognizes and locks an enrolled owner.
2. lock_owner_from_camera() maps the camera bearing/size to the matching 360-deg
   LiDAR cluster right in front of Go2.
3. Once locked, update_cloud() keeps tracking that owner cluster in 360 deg even
   when they walk directly beside Go2 outside the front camera FOV.
4. All other clusters (walls, pillars, strangers, furniture) feed directly into
   cbf_avoid_obstacles_world() from go2_controller.py, and output velocities are
   clamped by clamp_sport_velocity() from real_safety.py.

Pure Python + NumPy core (zero MuJoCo imports; unitree_sdk2py is lazy-imported).
"""

import collections
from dataclasses import dataclass
import math
import threading
import time

from go2_controller import cbf_avoid_obstacles_world
from go2_controller import wrap_angle
import numpy as np
from real_safety import clamp_sport_velocity

LIDAR_WATCHDOG_SEC = 0.40
OWNER_LOST_TIMEOUT_SEC = 1.50
MAX_OWNER_RANGE_M = 3.20
MAX_ASSOC_JUMP_M = 0.65


@dataclass(frozen=True)
class LidarCluster:
  """Compact 2D obstacle/person cluster extracted from a 3D LiDAR cloud."""

  cx: float
  cy: float
  radius: float
  num_points: int
  z_min: float
  z_max: float


def parse_pointcloud2(msg) -> np.ndarray:
  """Parses a Unitree SDK2 / ROS2 PointCloud2_ message into float32 (N, 3) XYZ."""
  raw = bytes(msg.data)
  if not raw:
    return np.empty((0, 3), dtype=np.float32)

  point_step = int(getattr(msg, 'point_step', 16) or 16)
  offsets = {'x': 0, 'y': 4, 'z': 8}
  fields = getattr(msg, 'fields', None)
  if fields:
    for f in fields:
      name = str(getattr(f, 'name', '')).lower()
      if name in offsets:
        offsets[name] = int(getattr(f, 'offset', offsets[name]))

  if point_step < max(offsets.values()) + 4:
    return np.empty((0, 3), dtype=np.float32)

  n_pts = len(raw) // point_step
  if n_pts <= 0:
    return np.empty((0, 3), dtype=np.float32)

  buf = memoryview(raw)[: n_pts * point_step]
  dt = np.dtype({
      'names': ['x', 'y', 'z'],
      'formats': ['<f4', '<f4', '<f4'],
      'offsets': [offsets['x'], offsets['y'], offsets['z']],
      'itemsize': point_step,
  })
  arr = np.frombuffer(buf, dtype=dt)
  pts = np.column_stack((arr['x'], arr['y'], arr['z'])).astype(np.float32, copy=False)
  mask = np.all(np.isfinite(pts), axis=1)
  return pts[mask].copy()


def extract_2d_clusters(
    points_xyz: np.ndarray,
    cell_size: float = 0.14,
    min_pts: int = 4,
    min_z: float = 0.18,
    max_z: float = 1.55,
    min_range: float = 0.24,
    max_range: float = 3.50,
) -> list[LidarCluster]:
  """Filters floor/ceiling/self-body and clusters 2D occupancy cells via 8-connected BFS."""
  pts = np.asarray(points_xyz, dtype=np.float32)
  if pts.ndim != 2 or pts.shape[1] < 3 or pts.shape[0] == 0:
    return []

  pts = pts[np.all(np.isfinite(pts[:, :3]), axis=1)]
  if pts.shape[0] == 0:
    return []

  x = pts[:, 0]
  y = pts[:, 1]
  z = pts[:, 2]
  r = np.hypot(x, y)
  # Rectangular self-body mask matches Go2 footprint (0.70m x 0.31m) so a human
  # standing right beside Go2's shoulder stays 100% visible to 4D LiDAR L1!
  outside_body = (np.abs(x) > 0.34) | (np.abs(y) > 0.18)
  keep = (z >= min_z) & (z <= max_z) & outside_body & (r >= min_range) & (r <= max_range)
  pts = pts[keep]
  if pts.shape[0] == 0:
    return []

  inv = 1.0 / max(0.05, float(cell_size))
  gx = np.floor(pts[:, 0] * inv).astype(np.int32)
  gy = np.floor(pts[:, 1] * inv).astype(np.int32)
  cell_to_indices: dict[tuple[int, int], list[int]] = {}
  for idx in range(pts.shape[0]):
    key = (int(gx[idx]), int(gy[idx]))
    cell_to_indices.setdefault(key, []).append(idx)

  visited: set[tuple[int, int]] = set()
  clusters: list[LidarCluster] = []
  neighbors = (
      (-1, -1), (-1, 0), (-1, 1),
      (0, -1),           (0, 1),
      (1, -1),  (1, 0),  (1, 1),
  )

  for start_cell in cell_to_indices:
    if start_cell in visited:
      continue
    visited.add(start_cell)
    q = collections.deque([start_cell])
    comp_idxs: list[int] = []
    while q:
      cx_g, cy_g = q.popleft()
      comp_idxs.extend(cell_to_indices[(cx_g, cy_g)])
      for dx, dy in neighbors:
        nk = (cx_g + dx, cy_g + dy)
        if nk in cell_to_indices and nk not in visited:
          visited.add(nk)
          q.append(nk)

    if len(comp_idxs) < min_pts:
      continue
    sub = pts[comp_idxs]
    span_x = float(np.max(sub[:, 0]) - np.min(sub[:, 0]))
    span_y = float(np.max(sub[:, 1]) - np.min(sub[:, 1]))
    rad = float(np.clip(0.5 * math.hypot(span_x, span_y), 0.08, 0.45))
    clusters.append(
        LidarCluster(
            cx=float(np.mean(sub[:, 0])),
            cy=float(np.mean(sub[:, 1])),
            radius=rad,
            num_points=len(comp_idxs),
            z_min=float(np.min(sub[:, 2])),
            z_max=float(np.max(sub[:, 2])),
        )
    )
  return clusters


class LidarOwnerAndObstacleTracker:
  """Tracks one Face-ID-verified owner in 360 deg and exposes all other obstacles."""

  def __init__(self) -> None:
    self.locked: bool = False
    self.owner_name: str = ''
    self.owner_xy: tuple[float, float] = (0.0, 0.0)
    self.owner_vel: tuple[float, float] = (0.0, 0.0)
    self.owner_heading: float = 0.0
    self.owner_paused: bool = True
    self.last_owner_t: float = -1e9
    self.last_cloud_t: float = -1e9
    self._prev_cloud_t: float = -1e9
    self.clusters: list[LidarCluster] = []
    self.obstacles: list[tuple[float, float, float]] = []

  def unlock(self) -> None:
    self.locked = False
    self.owner_name = ''
    self.owner_vel = (0.0, 0.0)
    self.owner_paused = True
    self.last_owner_t = -1e9
    self._refresh_obstacles()

  def _refresh_obstacles(self) -> None:
    if not self.locked:
      self.obstacles = [(c.cx, c.cy, c.radius) for c in self.clusters]
      return
    ox, oy = self.owner_xy
    self.obstacles = [
        (c.cx, c.cy, c.radius)
        for c in self.clusters
        if math.hypot(c.cx - ox, c.cy - oy) > 0.36
    ]

  def lock_owner_from_camera(
      self,
      owner_name: str,
      cx_norm: float,
      h_norm: float,
      now_sec: float,
      hfov_deg: float = 90.0,
  ) -> bool:
    """Locks the LiDAR cluster ahead of Go2 matching a Face-ID-verified owner."""
    if not owner_name or owner_name == 'Unknown':
      return False
    bearing = -math.radians((float(cx_norm) - 0.5) * float(hfov_deg))
    est_d = float(np.clip(0.24 / max(0.06, float(h_norm)) * 1.15, 0.55, 2.80))

    best: LidarCluster | None = None
    best_score = 1e9
    max_ang = math.radians(30.0)
    for c in self.clusters:
      if c.cx <= 0.35:
        continue
      ang = math.atan2(c.cy, c.cx)
      ang_err = abs(wrap_angle(ang - bearing))
      if ang_err >= max_ang:
        continue
      dist = math.hypot(c.cx, c.cy)
      score = abs(dist - est_d) + 1.2 * ang_err
      if score < best_score:
        best_score = score
        best = c

    if best is None:
      return False

    self.locked = True
    self.owner_name = str(owner_name)
    self.owner_xy = (best.cx, best.cy)
    self.owner_vel = (0.0, 0.0)
    self.owner_heading = 0.0
    self.owner_paused = True
    self.last_owner_t = float(now_sec)
    self._refresh_obstacles()
    return True

  def update_cloud(
      self,
      points_xyz: np.ndarray,
      now_sec: float,
      robot_twist: tuple[float, float, float] = (0.0, 0.0, 0.0),
  ) -> list[LidarCluster]:
    """Updates 360-deg clusters with ego-motion compensation and tracks locked owner."""
    t = float(now_sec)
    dt = (
        float(np.clip(t - self._prev_cloud_t, 0.0, 0.5))
        if self._prev_cloud_t >= 0.0
        else 0.0
    )
    self._prev_cloud_t = t
    self.last_cloud_t = t
    self.clusters = extract_2d_clusters(points_xyz)

    if self.locked and dt > 0.0:
      ox, oy = self.owner_xy
      vx, vy = self.owner_vel
      vx_r, vy_r, vyaw_r = (
          float(robot_twist[0]),
          float(robot_twist[1]),
          float(robot_twist[2]),
      )
      c, s = math.cos(-vyaw_r * dt), math.sin(-vyaw_r * dt)
      dx0, dy0 = ox - vx_r * dt, oy - vy_r * dt
      psx = c * dx0 - s * dy0
      psy = s * dx0 + c * dy0
      vx_rot = c * vx - s * vy
      vy_rot = s * vx + c * vy
      self.owner_heading = wrap_angle(self.owner_heading - vyaw_r * dt)
      px = psx + vx_rot * dt
      py = psy + vy_rot * dt

      best: LidarCluster | None = None
      best_d = MAX_ASSOC_JUMP_M
      for cl in self.clusters:
        d = math.hypot(cl.cx - px, cl.cy - py)
        if d < best_d and math.hypot(cl.cx, cl.cy) <= MAX_OWNER_RANGE_M:
          best_d = d
          best = cl

      if best is not None:
        if dt > 0.02:
          rvx = (best.cx - psx) / dt
          rvy = (best.cy - psy) / dt
          vx = 0.45 * rvx + 0.55 * vx_rot
          vy = 0.45 * rvy + 0.55 * vy_rot
        else:
          vx, vy = vx_rot, vy_rot
        self.owner_xy = (best.cx, best.cy)
        spd = math.hypot(vx, vy)
        if spd < 0.09:
          self.owner_paused = True
          self.owner_vel = (0.0, 0.0)
        else:
          self.owner_paused = False
          self.owner_vel = (vx, vy)
          self.owner_heading = wrap_angle(
              self.owner_heading
              + 0.35 * wrap_angle(math.atan2(vy, vx) - self.owner_heading)
          )
        self.last_owner_t = t
      elif (t - self.last_owner_t) > OWNER_LOST_TIMEOUT_SEC:
        self.unlock()
      else:
        # Brief occlusion coasting so 1-2 missed frames re-lock seamlessly.
        self.owner_xy = (px, py)
        self.owner_vel = (vx_rot * 0.85, vy_rot * 0.85)

    self._refresh_obstacles()
    return self.clusters

  def compute_companion_velocity(
      self,
      now_sec: float,
      side: str = 'right',
      avoid_obstacles: bool = True,
  ) -> tuple[float, float, float, str, float, bool]:
    """Computes safe body-frame (vx, vy, vyaw) for real Go2 SportClient/ObstaclesAvoidClient."""
    if self.last_cloud_t < 0.0 or (float(now_sec) - self.last_cloud_t) > LIDAR_WATCHDOG_SEC:
      return 0.0, 0.0, 0.0, 'lidar_timeout', 9.9, False

    min_obs = (
        min(max(0.0, math.hypot(ox, oy) - rad) for ox, oy, rad in self.obstacles)
        if self.obstacles
        else 9.9
    )
    if not self.locked:
      return 0.0, 0.0, 0.0, 'sahib_gozlenir', min_obs, False

    ox, oy = self.owner_xy
    oh = self.owner_heading
    ch, sh = math.cos(oh), math.sin(oh)
    if side == 'left':
      tx = ox - 0.32 * ch - 0.50 * sh
      ty = oy - 0.32 * sh + 0.50 * ch
    elif side == 'center':
      tx = ox - 0.65 * ch
      ty = oy - 0.65 * sh
    else:
      tx = ox - 0.32 * ch + 0.50 * sh
      ty = oy - 0.32 * sh - 0.50 * ch

    err_d = math.hypot(tx, ty)
    if self.owner_paused and err_d < 0.20:
      vx, vy = 0.0, 0.0
    else:
      vx = float(self.owner_vel[0]) + 1.30 * tx
      vy = float(self.owner_vel[1]) + 1.30 * ty

    # Keep gentle personal-space buffer so Go2 never clips owner's legs.
    owner_dist = math.hypot(ox, oy)
    if 1e-4 < owner_dist < 0.44:
      push = 1.10 * (0.44 - owner_dist)
      vx -= push * (ox / owner_dist)
      vy -= push * (oy / owner_dist)

    nearest_obs = min_obs
    avoiding = False
    if avoid_obstacles and self.obstacles:
      vx, vy, nearest_obs, avoiding = cbf_avoid_obstacles_world(
          0.0, 0.0, vx, vy, self.obstacles, clearance=0.68, hard_r=0.44
      )

    if self.owner_paused and err_d < 0.20 and not avoiding and abs(oh) < 0.14:
      vyaw = 0.0
    else:
      vyaw = float(np.clip(1.2 * wrap_angle(oh), -0.60, 0.60))

    svx, svy, svyaw = clamp_sport_velocity(vx, vy, vyaw)
    if avoiding:
      label = f'manie yan ({nearest_obs:.2f}m)'
    elif self.owner_paused and err_d < 0.20:
      label = f'yaninda dayandi ({math.hypot(ox, oy):.2f}m)'
    else:
      label = f'yaninda gedir ({math.hypot(ox, oy):.2f}m)'
    return svx, svy, svyaw, label, nearest_obs, avoiding


class UnitreeLidarSubscriber:
  """Thread-safe subscriber for Unitree Go2 4D LiDAR L1 (rt/utlidar/cloud)."""

  def __init__(self, topic: str = 'rt/utlidar/cloud') -> None:
    self.topic = topic
    self._lock = threading.Lock()
    self._latest_pts: np.ndarray | None = None
    self._latest_t: float = -1e9
    self._sub = None

  def start(self) -> None:
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_

    def _on_cloud(msg: PointCloud2_) -> None:
      pts = parse_pointcloud2(msg)
      now = time.monotonic()
      with self._lock:
        self._latest_pts = pts
        self._latest_t = now

    self._sub = ChannelSubscriber(self.topic, PointCloud2_)
    self._sub.Init(_on_cloud, 5)

  def get_latest(self) -> tuple[np.ndarray | None, float]:
    with self._lock:
      if self._latest_pts is None:
        return None, -1e9
      return self._latest_pts.copy(), self._latest_t


def try_init_unitree_obstacles_avoid() -> object | None:
  """Enables Unitree Go2's firmware ObstaclesAvoidClient if available."""
  try:
    from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import (
        ObstaclesAvoidClient,
    )

    client = ObstaclesAvoidClient()
    client.SetTimeout(3.0)
    client.Init()
    client.SwitchSet(True)
    client.UseRemoteCommandFromApi(True)
    return client
  except Exception as exc:
    print(f'[lidar] ObstaclesAvoidClient unavailable (CBF still active): {exc}')
    return None
