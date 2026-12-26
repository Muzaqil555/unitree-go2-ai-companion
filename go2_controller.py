"""Simulation-independent Unitree Go2 locomotion & tricks controller (Sim-to-Real).

Combines an analytical 2-link leg IK + IMU-stabilized diagonal trot gait
('drive' mode), zero-hit/zero-hard-stop 360-degree backflip, vertical jump,
ball chaser, and playful tricks. Zero MuJoCo imports so the exact same
controller runs in MuJoCo and on a real Unitree Go2 via real_go2_adapter.py.
"""

import math
import numpy as np

# Standard 12-actuator / joint order matching go2.xml and Unitree Go2 SDK2.
JOINT_NAMES: tuple[str, ...] = (
    'FL_hip',
    'FL_thigh',
    'FL_calf',
    'FR_hip',
    'FR_thigh',
    'FR_calf',
    'RL_hip',
    'RL_thigh',
    'RL_calf',
    'RR_hip',
    'RR_thigh',
    'RR_calf',
)

HOME_Q = np.array(
    [0.0, 0.9, -1.8, 0.0, 0.9, -1.8, 0.0, 0.9, -1.8, 0.0, 0.9, -1.8],
    dtype=np.float64,
)

# Safe resting pose on the floor matching real_safety.py (>9 deg inside stops).
LIE_DOWN_Q = np.array([0.0, 1.25, -2.45] * 4, dtype=np.float64)

# Exact physical joint limits from go2.xml (abduction, front_hip, back_hip, knee).
RAW_JNT_MIN = np.array(
    [
        -1.0472, -1.5708, -2.7227,
        -1.0472, -1.5708, -2.7227,
        -1.0472, -0.5236, -2.7227,
        -1.0472, -0.5236, -2.7227,
    ],
    dtype=np.float64,
)
RAW_JNT_MAX = np.array(
    [
        1.0472, 3.4907, -0.83776,
        1.0472, 3.4907, -0.83776,
        1.0472, 4.5379, -0.83776,
        1.0472, 4.5379, -0.83776,
    ],
    dtype=np.float64,
)

# Slightly inset command joint limits for normal operation.
JOINT_MIN = np.array(
    [
        -1.00, -1.50, -2.68,
        -1.00, -1.50, -2.68,
        -1.00, -0.48, -2.68,
        -1.00, -0.48, -2.68,
    ],
    dtype=np.float64,
)
JOINT_MAX = np.array(
    [
        1.00, 3.40, -0.88,
        1.00, 3.40, -0.88,
        1.00, 4.45, -0.88,
        1.00, 4.45, -0.88,
    ],
    dtype=np.float64,
)

# Leg geometry (go2.xml): L1 = thigh length, L2 = calf length.
THIGH_LEN = 0.213
CALF_LEN = 0.213
# Nominal foot XY offsets from body center for yaw torque kinematics & balance.
LEG_HIPS: tuple[tuple[float, float, float, float, float], ...] = (
    # (hx, hy, sx, sy, trot_phase_offset)
    (0.1934, 0.142, 1.0, 1.0, 0.0),        # FL
    (0.1934, -0.142, 1.0, -1.0, math.pi),  # FR
    (-0.1934, 0.142, -1.0, 1.0, math.pi),  # RL
    (-0.1934, -0.142, -1.0, -1.0, 0.0),    # RR
)

SHOWTIME_SEQUENCE: tuple[str, ...] = (
    'bow',
    'wave',
    'dance',
    'pushup',
    'look_around',
)
SHOWTIME_STAGE_SEC = 5.0
SHOWTIME_SETTLE_SEC = 0.75

VALID_MODES: tuple[str, ...] = (
    'backflip',
    'jump',
    'drive',
    'walk_salto',
    'patrol',
    'figure8',
    'spin360',
    'chase_ball',
    'follow_owner',
    'companion_walk',
    'showtime',
    'goto_target',
    'pose_hold',
    'inspect_360',
    'lie_down',
    'dog_sit',
    'happy_wag',
    'stand',
    'wave',
    'bow',
    'dance',
    'pushup',
    'look_around',
    'trot',
    'off',
)


def wrap_angle(angle: float) -> float:
  """Wraps an angle in radians to [-pi, pi]."""
  return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_rpy(quat: np.ndarray) -> tuple[float, float, float]:
  """Converts quaternion [w, x, y, z] to (roll, pitch, yaw) in radians."""
  w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
  sinr_cosp = 2.0 * (w * x + y * z)
  cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
  roll = math.atan2(sinr_cosp, cosr_cosp)

  sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
  pitch = math.asin(sinp)

  siny_cosp = 2.0 * (w * z + x * y)
  cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
  yaw = math.atan2(siny_cosp, cosy_cosp)
  return roll, pitch, yaw


def cbf_avoid_obstacles_world(
    rx: float,
    ry: float,
    vx_w: float,
    vy_w: float,
    obstacles: tuple[tuple[float, float, float], ...] | list[tuple[float, float, float]],
    clearance: float = 0.76,
    hard_r: float = 0.46,
) -> tuple[float, float, float, bool]:
  """Projects world-frame velocity away from obstacles with smooth tangential bypass."""
  nvx, nvy = float(vx_w), float(vy_w)
  nearest = 99.0
  avoiding = False
  des_norm = math.hypot(vx_w, vy_w)
  for ox, oy, orad in obstacles:
    dx = float(rx) - float(ox)
    dy = float(ry) - float(oy)
    dist = math.hypot(dx, dy)
    gap = dist - float(orad)
    if gap < nearest:
      nearest = gap
    if gap < clearance and dist > 1e-4:
      avoiding = True
      nx, ny = dx / dist, dy / dist
      v_dot_n = nvx * nx + nvy * ny
      if v_dot_n < 0.0:
        block = min(1.0, max(0.0, (clearance - gap) / max(0.05, clearance - hard_r)))
        nvx -= (1.15 * block) * v_dot_n * nx
        nvy -= (1.15 * block) * v_dot_n * ny
      s = min(1.4, (clearance - gap) / max(0.05, clearance - hard_r))
      rep = 0.65 * (s ** 1.4)
      nvx += rep * nx
      nvy += rep * ny
      t1x, t1y = -ny, nx
      t2x, t2y = ny, -nx
      if des_norm > 0.02:
        tx, ty = (
            (t1x, t1y)
            if (t1x * vx_w + t1y * vy_w >= t2x * vx_w + t2y * vy_w)
            else (t2x, t2y)
        )
      else:
        tx, ty = t1x, t1y
      swirl = 0.40 * min(1.0, s)
      nvx += swirl * tx
      nvy += swirl * ty
  return nvx, nvy, nearest, avoiding


def leg_ik(x: float, dy: float, z: float) -> tuple[float, float, float]:
  """Analytical 2-link IK for one Go2 leg in the hip frame (z < 0 is down)."""
  z_down = max(0.05, -z)
  q_hip = math.atan2(dy, z_down)
  z_sag = -math.hypot(dy, z_down)
  d = float(np.clip(math.hypot(x, z_sag), 0.13, 0.395))
  cos_beta = float(
      np.clip((d * d) / (2.0 * THIGH_LEN * CALF_LEN) - 1.0, -0.99, 0.99)
  )
  q_calf = -math.acos(cos_beta)
  alpha = math.atan2(x, max(0.05, -z_sag))
  q_thigh = -0.5 * q_calf - alpha
  return q_hip, q_thigh, q_calf


class Go2TrickController:
  """Rate-limited 12-DOF controller for Go2 teleop walking and tricks."""

  def __init__(self, max_joint_vel: float = 14.0) -> None:
    self.max_joint_vel = float(max_joint_vel)
    self.mode: str = 'backflip'
    self.mode_start_time: float = 0.0
    self.cmd_vx: float = 0.45
    self.cmd_vy: float = 0.0
    self.cmd_vyaw: float = 0.0
    self.step_height: float = 0.095
    self.gait_freq: float = 2.2
    self.gait_type: str = 'dog_natural'  # 'dog_natural', 'trot', 'crawl', 'high_step'
    self.pose_roll_deg: float = 0.0
    self.pose_pitch_deg: float = 0.0
    self.pose_yaw_deg: float = 0.0
    self.pose_height_off: float = 0.0
    self.yaw_ref: float | None = None
    self._last_time: float | None = None
    self._q_cmd: np.ndarray = HOME_Q.copy()
    self._flip_pitch_acc: float = 0.0
    self._gait_phase: float = 0.0
    self._pause_elapsed: float = 0.0
    self._greet_until: float = -1.0
    self._flip_untucked: bool = False
    self._flip_untuck_time: float | None = None
    self._patrol_turning: bool = False

  def set_mode(self, mode: str, sim_time: float) -> None:
    if mode not in VALID_MODES:
      return
    if mode != self.mode:
      self.mode = mode
      self.mode_start_time = float(sim_time)
      if mode == 'drive':
        self.yaw_ref = None
      elif mode == 'backflip':
        self.trigger_backflip(sim_time)
      elif mode == 'jump':
        self.trigger_jump(sim_time)

  def trigger_jump(self, sim_time: float) -> None:
    """Starts a clean vertical hop/jump from sim_time."""
    self.mode = 'jump'
    self.mode_start_time = float(sim_time)

  def compute_jump_torque(
      self,
      sim_time: float,
      q_cur: np.ndarray,
      qd_cur: np.ndarray,
      ctrl_min: np.ndarray,
      ctrl_max: np.ndarray,
  ) -> tuple[np.ndarray, str]:
    """Computes torques for a zero-hit vertical hop and soft landing."""
    t = max(0.0, float(sim_time) - self.mode_start_time)
    self._last_time = float(sim_time)
    q_low = np.tile(np.array(leg_ik(0.0, 0.0, -0.195), dtype=np.float64), 4)
    q_high = np.tile(np.array(leg_ik(0.0, 0.0, -0.355), dtype=np.float64), 4)

    if t < 0.30:
      tau = 100.0 * (q_low - q_cur) - 2.8 * qd_cur
      label = 'jump:crouch'
    elif t < 0.395:
      tau = 130.0 * (q_high - q_cur) - 1.5 * qd_cur
      tau[0:6] *= 0.28
      label = 'jump:launch'
    else:
      tau = 115.0 * (HOME_Q - q_cur) - 3.0 * qd_cur
      label = 'jump:done' if t >= 0.90 else 'jump:land'

    self._q_cmd = np.clip(np.array(q_cur, dtype=np.float64), JOINT_MIN, JOINT_MAX)
    return np.clip(tau, ctrl_min, ctrl_max), label

  def trigger_backflip(self, sim_time: float) -> None:
    """Starts a fresh 360-degree backflip sequence from sim_time."""
    self.mode = 'backflip'
    self.mode_start_time = float(sim_time)
    self._flip_pitch_acc = 0.0
    self._flip_untucked = False
    self._flip_untuck_time = None

  def compute_backflip_torque(
      self,
      sim_time: float,
      dt: float,
      q_cur: np.ndarray,
      qd_cur: np.ndarray,
      base_angvel: np.ndarray,
      ctrl_min: np.ndarray,
      ctrl_max: np.ndarray,
  ) -> tuple[np.ndarray, str]:
    """Computes motor torques for an IMU-tracked 360-degree backflip."""
    t = max(0.0, float(sim_time) - self.mode_start_time)
    self._last_time = float(sim_time)
    t_crouch = 0.35
    t_front = 0.11
    t_rear = 0.16
    untuck_deg = 275.0

    if t >= t_crouch:
      self._flip_pitch_acc += float(base_angvel[1]) * float(dt)
    pitch_deg = math.degrees(self._flip_pitch_acc)

    if t < t_crouch:
      q_crouch = np.array(
          [0, 1.18, -2.28, 0, 1.18, -2.28, 0, 1.22, -2.36, 0, 1.22, -2.36],
          dtype=np.float64,
      )
      tau = 100.0 * (q_crouch - q_cur) - 2.8 * qd_cur
      label = 'backflip:crouch'
    elif t < t_crouch + t_front:
      q_des = np.array(
          [0, 0.45, -0.95, 0, 0.45, -0.95, 0, 1.17, -2.26, 0, 1.17, -2.26],
          dtype=np.float64,
      )
      tau = 110.0 * (q_des - q_cur) - 1.5 * qd_cur
      tau[1] = -23.7
      tau[4] = -23.7
      tau[2] = 45.4
      tau[5] = 45.4
      label = 'backflip:launch_front'
    elif t < t_crouch + t_front + t_rear:
      q_des = np.array(
          [0, 1.45, -2.62, 0, 1.45, -2.62, 0, 0.55, -0.92, 0, 0.55, -0.92],
          dtype=np.float64,
      )
      tau = 90.0 * (q_des - q_cur) - 0.8 * qd_cur
      tau[7] = 23.7
      tau[10] = 23.7
      # Soft-stop cushion on rear calves prevents slamming the -0.838 rad stop.
      for ci_idx in (8, 11):
        if q_cur[ci_idx] > -0.94:
          tau[ci_idx] = -2.5 * max(0.0, float(qd_cur[ci_idx]))
        else:
          tau[ci_idx] = 45.4
      label = 'backflip:launch_rear'
    elif not self._flip_untucked and -pitch_deg < untuck_deg and t < t_crouch + 0.95:
      q_des = np.array(
          [0, 1.55, -2.62, 0, 1.55, -2.62, 0, 1.55, -2.62, 0, 1.55, -2.62],
          dtype=np.float64,
      )
      tau = 75.0 * (q_des - q_cur) - 1.0 * qd_cur
      label = 'backflip:tuck'
    else:
      if not self._flip_untucked:
        self._flip_untucked = True
        self._flip_untuck_time = t
      since_untuck = t - (
          self._flip_untuck_time if self._flip_untuck_time is not None else t
      )
      q_land = HOME_Q.copy()
      q_land[1] -= 0.14
      q_land[2] += 0.28
      q_land[4] -= 0.14
      q_land[5] += 0.28
      if since_untuck < 0.35:
        tau = 75.0 * (q_land - q_cur) - 2.2 * qd_cur
        label = 'backflip:land'
      else:
        alpha = min(1.0, (since_untuck - 0.35) / 0.25)
        q_t = (1.0 - alpha) * q_land + alpha * HOME_Q
        tau = 95.0 * (q_t - q_cur) - 2.0 * qd_cur
        label = 'backflip:done' if since_untuck >= 0.60 else 'backflip:land'

    self._q_cmd = np.clip(np.array(q_cur, dtype=np.float64), JOINT_MIN, JOINT_MAX)
    return np.clip(tau, ctrl_min, ctrl_max), label

  def set_drive(
      self, vx: float, vy: float, vyaw: float, sim_time: float
  ) -> None:
    """Switches to drive mode and updates desired body velocities."""
    self.set_mode('drive', sim_time)
    self.cmd_vx = float(vx)
    self.cmd_vy = float(vy)
    self.cmd_vyaw = float(vyaw)
    if abs(self.cmd_vyaw) > 1e-3:
      self.yaw_ref = None

  def reset(
      self, sim_time: float = 0.0, q_init: np.ndarray | None = None
  ) -> None:
    self.mode_start_time = float(sim_time)
    self._last_time = float(sim_time)
    self.yaw_ref = None
    self._flip_pitch_acc = 0.0
    self._flip_untucked = False
    self._flip_untuck_time = None
    self._patrol_turning = False
    self._gait_phase = 0.0
    self._pause_elapsed = 0.0
    self._greet_until = -1.0
    self._q_cmd = (
        HOME_Q.copy() if q_init is None else np.array(q_init, dtype=np.float64)
    )

  def trigger_happy_greet(
      self, sim_time: float, duration: float = 1.35
  ) -> None:
    """Schedules a brief joyful tail-wag greeting."""
    self._greet_until = float(sim_time) + float(duration)

  def _pose_dog_sit(
      self, t_local: float, side_bias: float = 0.0
  ) -> np.ndarray:
    """Natural dog sit pose with breathing, gentle tail wag, and head tilt."""
    s = min(1.0, max(0.0, t_local) / 0.80)
    e = s * s * (3.0 - 2.0 * s)
    breath = 0.007 * math.sin(2.0 * math.pi * 0.40 * t_local)
    wag = e * 0.020 * math.sin(2.0 * math.pi * 2.2 * t_local)
    tilt = e * (
        0.010 * side_bias + 0.010 * math.sin(2.0 * math.pi * 0.42 * t_local)
    )
    z_f = -0.30 + (-0.360 + 0.30) * e + breath
    z_r = -0.30 + (-0.240 + 0.30) * e
    q = np.empty(12, dtype=np.float64)
    q[0:3] = leg_ik(0.02 * e, 0.0, z_f + tilt)
    q[3:6] = leg_ik(0.02 * e, 0.0, z_f - tilt)
    q[6:9] = leg_ik(-0.05 * e, wag, z_r)
    q[9:12] = leg_ik(-0.05 * e, wag, z_r)
    return np.clip(q, JOINT_MIN, JOINT_MAX)

  def _pose_happy_wag(self, t_local: float) -> np.ndarray:
    """Playful excited greeting with rapid rear wag and front paw tippy-taps."""
    s = min(1.0, max(0.0, t_local) / 0.35)
    e = s * s * (3.0 - 2.0 * s)
    wag = e * 0.042 * math.sin(2.0 * math.pi * 2.8 * t_local)
    bounce = e * 0.022 * math.sin(2.0 * math.pi * 2.8 * t_local + 0.4)
    tap_l = e * 0.045 * max(0.0, math.sin(2.0 * math.pi * 2.8 * t_local))
    tap_r = e * 0.045 * max(0.0, math.sin(2.0 * math.pi * 2.8 * t_local + math.pi))
    q = np.empty(12, dtype=np.float64)
    q[0:3] = leg_ik(0.015, -0.35 * wag, -0.275 + bounce + tap_l)
    q[3:6] = leg_ik(0.015, -0.35 * wag, -0.275 + bounce + tap_r)
    q[6:9] = leg_ik(-0.02, wag, -0.325 + 0.5 * bounce)
    q[9:12] = leg_ik(-0.02, wag, -0.325 + 0.5 * bounce)
    return np.clip(q, JOINT_MIN, JOINT_MAX)

  def _pose_attentive_lookup(
      self, t_local: float, side_bias: float = 0.0
  ) -> np.ndarray:
    """Attentive pause stance: nose slightly raised, soft wag, living breath."""
    s = min(1.0, max(0.0, t_local) / 0.45)
    e = s * s * (3.0 - 2.0 * s)
    breath = 0.007 * math.sin(2.0 * math.pi * 0.42 * t_local)
    wag = e * 0.024 * math.sin(2.0 * math.pi * 2.4 * t_local)
    head_tilt = e * (
        0.012 * side_bias + 0.010 * math.sin(2.0 * math.pi * 0.55 * t_local)
    )
    q = np.empty(12, dtype=np.float64)
    q[0:3] = leg_ik(0.01, -0.012 * e * side_bias, -0.335 + breath + head_tilt)
    q[3:6] = leg_ik(0.01, -0.012 * e * side_bias, -0.335 + breath - head_tilt)
    q[6:9] = leg_ik(-0.01, wag, -0.285 + breath)
    q[9:12] = leg_ik(-0.01, wag, -0.285 + breath)
    return np.clip(q, JOINT_MIN, JOINT_MAX)

  def _target_for_dog_natural(
      self,
      t_local: float,
      dt: float,
      crouch_offset: float,
      base_quat: np.ndarray | None,
      base_angvel: np.ndarray | None,
      vx: float,
      vy: float,
      vyaw: float,
  ) -> np.ndarray:
    """Speed-adaptive organic quadruped gait with continuous phase and banking."""
    del t_local
    if base_quat is not None:
      roll, pitch, yaw = quat_to_rpy(base_quat)
    else:
      roll, pitch, yaw = 0.0, 0.0, 0.0
    if base_angvel is not None:
      wx, wy, wz = (
          float(base_angvel[0]),
          float(base_angvel[1]),
          float(base_angvel[2]),
      )
    else:
      wx, wy, wz = 0.0, 0.0, 0.0

    if abs(vyaw) < 0.02:
      if self.yaw_ref is None:
        self.yaw_ref = yaw
      vyaw_eff = float(
          np.clip(-1.8 * wrap_angle(yaw - self.yaw_ref) - 0.35 * wz, -0.7, 0.7)
      )
    else:
      self.yaw_ref = yaw
      vyaw_eff = vyaw

    spd = math.hypot(vx, vy) + 0.28 * abs(vyaw_eff)
    freq_hz = float(np.clip(1.80 + 1.45 * spd, 1.80, 2.55))
    self._gait_phase = (
        self._gait_phase + 2.0 * math.pi * freq_hz * max(float(dt), 1e-4)
    ) % (2.0 * math.pi)
    t_stance = 0.5 / freq_hz
    step_h = float(
        np.clip(0.055 + 0.085 * spd, 0.055, min(0.105, self.step_height + 0.01))
    )
    z_nom = float(np.clip(-0.30 - 0.12 * crouch_offset, -0.34, -0.20))
    x_nom = -0.01
    bounce = 0.007 * abs(math.sin(self._gait_phase))
    bank = float(np.clip(0.018 * vyaw_eff, -0.013, 0.013))

    q = np.empty(12, dtype=np.float64)
    for i, (hx, hy, sx, sy, phase_offset) in enumerate(LEG_HIPS):
      dz_att = float(
          np.clip(
              (0.12 * roll + 0.02 * wx) * sy
              - (0.12 * pitch + 0.02 * wy) * sx,
              -0.04,
              0.04,
          )
      )
      vx_leg = vx - vyaw_eff * hy
      vy_leg = vy + vyaw_eff * hx
      stride_x = float(np.clip(vx_leg * t_stance * 1.40, -0.15, 0.15))
      stride_y = float(np.clip(vy_leg * t_stance * 1.40, -0.09, 0.09))
      # Proud front chest (-0.007 on front legs -> z slightly lower/more extended).
      z_leg = z_nom - 0.007 * sx + bounce + bank * sy + dz_att

      phi = (self._gait_phase + phase_offset) % (2.0 * math.pi)
      if phi < math.pi:
        x_f = x_nom - 0.5 * stride_x * math.cos(phi)
        dy_f = -0.5 * stride_y * math.cos(phi)
        z_f = z_leg + step_h * (math.sin(phi) ** 1.35)
      else:
        u = (phi - math.pi) / math.pi
        x_f = x_nom + 0.5 * stride_x * (1.0 - 2.0 * u)
        dy_f = 0.5 * stride_y * (1.0 - 2.0 * u)
        z_f = z_leg - 0.006 * math.sin(math.pi * u)
      q[3 * i : 3 * i + 3] = leg_ik(x_f, dy_f, z_f)

    return np.clip(q, JOINT_MIN, JOINT_MAX)

  def _target_for_crawl(
      self,
      t_local: float,
      crouch_offset: float,
      base_quat: np.ndarray | None,
      base_angvel: np.ndarray | None,
      vx: float,
      vy: float,
      vyaw: float,
  ) -> np.ndarray:
    """4-beat static-stability crawl gait (always >=3 feet planted)."""
    if base_quat is not None:
      roll, pitch, yaw = quat_to_rpy(base_quat)
    else:
      roll, pitch, yaw = 0.0, 0.0, 0.0
    if base_angvel is not None:
      wx, wy, wz = (
          float(base_angvel[0]),
          float(base_angvel[1]),
          float(base_angvel[2]),
      )
    else:
      wx, wy, wz = 0.0, 0.0, 0.0

    if abs(vyaw) < 0.02:
      if self.yaw_ref is None:
        self.yaw_ref = yaw
      vyaw_eff = float(
          np.clip(-1.8 * wrap_angle(yaw - self.yaw_ref) - 0.35 * wz, -0.6, 0.6)
      )
    else:
      self.yaw_ref = yaw
      vyaw_eff = vyaw

    offsets = (0.0, 0.50, 0.75, 0.25)  # FL, FR, RL, RR
    freq = 1.0
    period = 1.0 / freq
    duty = 0.78
    z_nom = float(np.clip(-0.305 - 0.10 * crouch_offset, -0.34, -0.21))
    step_h = float(np.clip(self.step_height, 0.045, 0.085))
    q = np.empty(12, dtype=np.float64)
    for i, (hx, hy, sx, sy, _) in enumerate(LEG_HIPS):
      dz_att = float(
          np.clip(
              (0.12 * roll + 0.02 * wx) * sy
              - (0.12 * pitch + 0.02 * wy) * sx,
              -0.035,
              0.035,
          )
      )
      vx_leg = vx - vyaw_eff * hy
      vy_leg = vy + vyaw_eff * hx
      stride_x = float(np.clip(vx_leg * period * 0.75, -0.11, 0.11))
      stride_y = float(np.clip(vy_leg * period * 0.75, -0.06, 0.06))
      u = (t_local * freq + offsets[i]) % 1.0
      if u < (1.0 - duty):
        s = u / (1.0 - duty)
        xf = -0.01 - 0.5 * stride_x * math.cos(math.pi * s)
        yf = -0.5 * stride_y * math.cos(math.pi * s)
        zf = z_nom + dz_att + step_h * math.sin(math.pi * s)
      else:
        s = (u - (1.0 - duty)) / duty
        xf = -0.01 + 0.5 * stride_x * (1.0 - 2.0 * s)
        yf = 0.5 * stride_y * (1.0 - 2.0 * s)
        zf = z_nom + dz_att
      q[3 * i : 3 * i + 3] = leg_ik(xf, yf, zf)
    return np.clip(q, JOINT_MIN, JOINT_MAX)

  def _target_for_pose_hold(
      self, roll_deg: float, pitch_deg: float, yaw_deg: float, height_off: float
  ) -> np.ndarray:
    """6-DOF torso attitude hold via inverse body rotation leg IK."""
    r = math.radians(max(-16.0, min(16.0, float(roll_deg))))
    p = math.radians(max(-16.0, min(16.0, float(pitch_deg))))
    y = math.radians(max(-14.0, min(14.0, float(yaw_deg))))
    z_nom = float(np.clip(-0.30 - float(height_off), -0.35, -0.21))
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rz = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, sr], [0.0, -sr, cr]])
    r_inv = rx @ ry @ rz
    q = np.empty(12, dtype=np.float64)
    for i, (hx, hy, _, _, _) in enumerate(LEG_HIPS):
      foot_body = r_inv @ np.array([hx, hy, z_nom])
      dx = float(np.clip(foot_body[0] - hx, -0.09, 0.09))
      dy = float(np.clip(foot_body[1] - hy, -0.08, 0.08))
      dz = float(np.clip(foot_body[2], -0.36, -0.185))
      q[3 * i : 3 * i + 3] = leg_ik(dx, dy, dz)
    return np.clip(q, JOINT_MIN, JOINT_MAX)

  def _target_for_drive(
      self,
      t_local: float,
      crouch_offset: float,
      base_quat: np.ndarray | None,
      base_angvel: np.ndarray | None,
      vx: float | None = None,
      vy: float | None = None,
      vyaw: float | None = None,
      dt: float = 0.002,
  ) -> np.ndarray:
    cmd_vx = self.cmd_vx if vx is None else float(vx)
    cmd_vy = self.cmd_vy if vy is None else float(vy)
    cmd_vyaw = self.cmd_vyaw if vyaw is None else float(vyaw)

    if base_quat is not None:
      roll, pitch, yaw = quat_to_rpy(base_quat)
    else:
      roll, pitch, yaw = 0.0, 0.0, 0.0

    if base_angvel is not None:
      wx, wy, wz = (
          float(base_angvel[0]),
          float(base_angvel[1]),
          float(base_angvel[2]),
      )
    else:
      wx, wy, wz = 0.0, 0.0, 0.0

    if self.gait_type == 'high_step':
      z_nom = float(np.clip(-0.32 - 0.10 * crouch_offset, -0.35, -0.22))
    else:
      z_nom = float(np.clip(-0.30 - 0.12 * crouch_offset, -0.34, -0.19))
    x_nom = -0.01

    stopped = (
        abs(cmd_vx) < 0.02
        and abs(cmd_vy) < 0.02
        and abs(cmd_vyaw) < 0.02
    )
    q = np.empty(12, dtype=np.float64)

    if stopped:
      self.yaw_ref = yaw
      breath = 0.006 * math.sin(2.0 * math.pi * 0.38 * t_local)
      shift_y = 0.004 * math.sin(2.0 * math.pi * 0.18 * t_local)
      for i, (_, _, sx, sy, _) in enumerate(LEG_HIPS):
        dz_att = float(
            np.clip(
                (0.10 * roll + 0.02 * wx) * sy
                - (0.10 * pitch + 0.02 * wy) * sx,
                -0.035,
                0.035,
            )
        )
        z_leg = (
            (z_nom - 0.006 + breath)
            if sx > 0.0
            else (z_nom + 0.004 + 0.5 * breath)
        )
        q[3 * i : 3 * i + 3] = leg_ik(x_nom, shift_y, z_leg + dz_att)
      return np.clip(q, JOINT_MIN, JOINT_MAX)

    if self.gait_type == 'dog_natural':
      return self._target_for_dog_natural(
          t_local, dt, crouch_offset, base_quat, base_angvel, cmd_vx, cmd_vy, cmd_vyaw
      )

    if self.gait_type == 'crawl':
      return self._target_for_crawl(
          t_local, crouch_offset, base_quat, base_angvel, cmd_vx, cmd_vy, cmd_vyaw
      )

    if abs(cmd_vyaw) < 0.02:
      if self.yaw_ref is None:
        self.yaw_ref = yaw
      vyaw_eff = float(
          np.clip(-1.8 * wrap_angle(yaw - self.yaw_ref) - 0.35 * wz, -0.7, 0.7)
      )
    else:
      self.yaw_ref = yaw
      vyaw_eff = cmd_vyaw

    freq_hz = float(np.clip(self.gait_freq, 1.5, 3.0))
    t_stance = 0.5 / freq_hz
    if self.gait_type == 'high_step':
      step_height = min(0.12, max(float(self.step_height), 0.115))
    else:
      step_height = float(np.clip(self.step_height, 0.04, 0.12))

    for i, (hx, hy, sx, sy, phase_offset) in enumerate(LEG_HIPS):
      dz_att = float(
          np.clip(
              (0.12 * roll + 0.02 * wx) * sy
              - (0.12 * pitch + 0.02 * wy) * sx,
              -0.04,
              0.04,
          )
      )
      vx_leg = cmd_vx - vyaw_eff * hy
      vy_leg = cmd_vy + vyaw_eff * hx
      stride_x = float(np.clip(vx_leg * t_stance * 1.40, -0.15, 0.15))
      stride_y = float(np.clip(vy_leg * t_stance * 1.40, -0.09, 0.09))

      phi = (2.0 * math.pi * freq_hz * t_local + phase_offset) % (2.0 * math.pi)
      if phi < math.pi:
        x_f = x_nom - 0.5 * stride_x * math.cos(phi)
        dy_f = -0.5 * stride_y * math.cos(phi)
        z_f = z_nom + dz_att + step_height * math.sin(phi)
      else:
        u = (phi - math.pi) / math.pi
        x_f = x_nom + 0.5 * stride_x * (1.0 - 2.0 * u)
        dy_f = 0.5 * stride_y * (1.0 - 2.0 * u)
        z_f = z_nom + dz_att - 0.008 * math.sin(math.pi * u)

      q[3 * i : 3 * i + 3] = leg_ik(x_f, dy_f, z_f)

    return np.clip(q, JOINT_MIN, JOINT_MAX)

  def _target_for_submode(
      self, submode: str, t_local: float, crouch_offset: float
  ) -> np.ndarray:
    q = HOME_Q.copy()

    if submode == 'stand':
      z_nom = float(np.clip(-0.30 - 0.12 * crouch_offset, -0.34, -0.19))
      breath = 0.006 * math.sin(2.0 * math.pi * 0.38 * t_local)
      shift_y = 0.004 * math.sin(2.0 * math.pi * 0.18 * t_local)
      front = np.array(leg_ik(0.0, shift_y, z_nom - 0.006 + breath), dtype=np.float64)
      rear = np.array(leg_ik(0.0, shift_y, z_nom + 0.004 + 0.5 * breath), dtype=np.float64)
      q[0:3] = front
      q[3:6] = front
      q[6:9] = rear
      q[9:12] = rear

    elif submode == 'dog_sit':
      q = self._pose_dog_sit(t_local)

    elif submode == 'happy_wag':
      q = self._pose_happy_wag(t_local)

    elif submode == 'bow':
      s = min(1.0, t_local / 0.55)
      e = s * s * (3.0 - 2.0 * s)
      zf = -0.30 + (-0.195 + 0.30) * e
      zr = -0.30 + (-0.340 + 0.30) * e
      wiggle = e * 0.035 * math.sin(2.0 * math.pi * 2.0 * t_local)
      q[0:3] = leg_ik(0.02 * e, 0.0, zf)
      q[3:6] = leg_ik(0.02 * e, 0.0, zf)
      q[6:9] = leg_ik(-0.02 * e, wiggle, zr)
      q[9:12] = leg_ik(-0.02 * e, wiggle, zr)

    elif submode == 'wave':
      s = min(1.0, t_local / 0.55)
      e = s * s * (3.0 - 2.0 * s)
      l = max(0.0, min(1.0, (t_local - 0.35) / 0.45))
      le = l * l * (3.0 - 2.0 * l)
      w = max(0.0, min(1.0, (t_local - 0.80) / 0.25))
      wt = max(0.0, t_local - 0.80)
      q[0:3] = (1.0 - e) * HOME_Q[0:3] + e * np.array(leg_ik(0.02, -0.05, -0.360))
      q[6:9] = (1.0 - e) * HOME_Q[6:9] + e * np.array(leg_ik(0.03, -0.04, -0.295))
      q[9:12] = (1.0 - e) * HOME_Q[9:12] + e * np.array(leg_ik(0.03, -0.01, -0.320))
      phase = 2.0 * math.pi * 1.65 * wt
      wave_ab = -0.05 + w * 0.50 * math.sin(phase)
      wave_th = -0.72 + w * 0.25 * math.cos(phase)
      wave_cf = -1.40 + w * 0.32 * math.sin(phase + 0.35)
      q[3:6] = (1.0 - le) * HOME_Q[3:6] + le * np.array([wave_ab, wave_th, wave_cf])

    elif submode == 'dance':
      s = min(1.0, t_local / 0.45)
      sy = s * 0.042 * math.sin(2.0 * math.pi * 1.10 * t_local)
      bz = s * 0.035 * math.sin(2.0 * math.pi * 2.20 * t_local)
      pz = s * 0.016 * math.cos(2.0 * math.pi * 1.10 * t_local)
      sx = s * 0.012 * math.sin(2.0 * math.pi * 1.10 * t_local)
      for i, (_, _, lx, _, _) in enumerate(LEG_HIPS):
        q[3 * i : 3 * i + 3] = leg_ik(sx, sy, -0.305 + bz + lx * pz)

    elif submode == 'pushup':
      alpha = 0.5 - 0.5 * math.cos(2.0 * math.pi * 0.75 * t_local)
      z = -0.340 + alpha * (-0.190 - (-0.340))
      q = np.tile(np.array(leg_ik(0.0, 0.0, z), dtype=np.float64), 4)

    elif submode == 'look_around':
      s = min(1.0, t_local / 0.45)
      pz = s * 0.035 * math.sin(2.0 * math.pi * 0.45 * t_local)
      rz = s * 0.025 * math.sin(2.0 * math.pi * 0.30 * t_local)
      py = s * 0.032 * math.sin(2.0 * math.pi * 0.25 * t_local)
      for i, (_, _, lx, ly, _) in enumerate(LEG_HIPS):
        q[3 * i : 3 * i + 3] = leg_ik(0.0, lx * py, -0.305 - lx * pz + ly * rz)

    elif submode == 'lie_down':
      s = min(1.0, t_local / 1.8)
      e = s * s * (3.0 - 2.0 * s)
      q = (1.0 - e) * HOME_Q + e * LIE_DOWN_Q

    elif submode == 'pose_hold':
      q = self._target_for_pose_hold(
          self.pose_roll_deg,
          self.pose_pitch_deg,
          self.pose_yaw_deg,
          self.pose_height_off,
      )

    elif submode == 'inspect_360':
      s = min(1.0, t_local / 0.45)
      yaw_d = s * 14.0 * math.sin(0.9 * t_local)
      pitch_d = s * 10.0 * math.sin(0.55 * t_local)
      q = self._target_for_pose_hold(0.0, pitch_d, yaw_d, 0.0)

    elif submode == 'trot':
      phase = 2.0 * math.pi * 2.4 * t_local
      sa = max(0.0, math.sin(phase))
      sb = max(0.0, math.sin(phase + math.pi))
      q[0:3] = leg_ik(0.0, 0.0, -0.305 + 0.065 * sa)
      q[3:6] = leg_ik(0.0, 0.0, -0.305 + 0.065 * sb)
      q[6:9] = leg_ik(0.0, 0.0, -0.305 + 0.065 * sb)
      q[9:12] = leg_ik(0.0, 0.0, -0.305 + 0.065 * sa)

    return np.clip(q, JOINT_MIN, JOINT_MAX)

  def step(
      self,
      sim_time: float,
      dt: float | None = None,
      crouch_offset: float = 0.0,
      base_quat: np.ndarray | None = None,
      base_angvel: np.ndarray | None = None,
  ) -> tuple[np.ndarray | None, str]:
    """Advances the controller and returns (rate_limited_q_des, active_submode)."""
    t = float(sim_time)
    if dt is None:
      dt = 0.002 if self._last_time is None else max(0.0, t - self._last_time)
    self._last_time = t

    if self.mode == 'off':
      return None, 'off'

    elapsed = max(0.0, t - self.mode_start_time)
    if self.mode == 'drive':
      submode = 'drive'
      q_raw = self._target_for_drive(
          elapsed, crouch_offset, base_quat, base_angvel, dt=dt
      )
      vel_limit = self.max_joint_vel
    elif self.mode == 'patrol':
      cycle_t = elapsed % 5.2
      turning = cycle_t >= 3.0
      if turning != self._patrol_turning:
        self._patrol_turning = turning
        self.yaw_ref = None
      if turning:
        submode = 'patrol:turn'
        q_raw = self._target_for_drive(
            elapsed, crouch_offset, base_quat, base_angvel, vx=0.0, vy=0.0, vyaw=0.75
        )
      else:
        submode = 'patrol:fwd'
        q_raw = self._target_for_drive(
            elapsed, crouch_offset, base_quat, base_angvel, vx=0.45, vy=0.0, vyaw=0.0
        )
      vel_limit = self.max_joint_vel
    elif self.mode == 'walk_salto':
      submode = 'walk_salto:walk'
      q_raw = self._target_for_drive(
          elapsed, crouch_offset, base_quat, base_angvel, vx=0.45, vy=0.0, vyaw=0.0
      )
      vel_limit = self.max_joint_vel
    elif self.mode == 'figure8':
      phase_t = elapsed % 9.0
      vyaw = 0.62 if phase_t < 4.5 else -0.62
      submode = 'figure8:L' if vyaw > 0.0 else 'figure8:R'
      q_raw = self._target_for_drive(
          elapsed, crouch_offset, base_quat, base_angvel, vx=0.45, vy=0.0, vyaw=vyaw
      )
      vel_limit = self.max_joint_vel
    elif self.mode == 'spin360':
      if elapsed < 4.2:
        submode = 'spin360'
        q_raw = self._target_for_drive(
            elapsed, crouch_offset, base_quat, base_angvel, vx=0.0, vy=0.0, vyaw=0.95
        )
      else:
        submode = 'spin360:done'
        q_raw = self._target_for_drive(
            elapsed, crouch_offset, base_quat, base_angvel, vx=0.0, vy=0.0, vyaw=0.0
        )
      vel_limit = self.max_joint_vel
    elif self.mode == 'showtime':
      idx = int(elapsed // SHOWTIME_STAGE_SEC) % len(SHOWTIME_SEQUENCE)
      t_local = elapsed % SHOWTIME_STAGE_SEC
      if t_local >= SHOWTIME_STAGE_SEC - SHOWTIME_SETTLE_SEC:
        submode = 'stand'
        q_raw = self._target_for_submode('stand', t_local, crouch_offset)
      else:
        submode = SHOWTIME_SEQUENCE[idx]
        q_raw = self._target_for_submode(submode, t_local, crouch_offset)
      vel_limit = 5.0
    else:
      submode = self.mode
      q_raw = self._target_for_submode(submode, elapsed, crouch_offset)
      vel_limit = 1.2 if submode == 'lie_down' else 5.0

    max_delta = vel_limit * max(dt, 1e-4)
    delta = np.clip(q_raw - self._q_cmd, -max_delta, max_delta)
    self._q_cmd = np.clip(self._q_cmd + delta, JOINT_MIN, JOINT_MAX)
    return self._q_cmd.copy(), submode

  def step_companion_walk(
      self,
      sim_time: float,
      dt: float | None,
      crouch_offset: float,
      base_pos: np.ndarray,
      base_quat: np.ndarray,
      base_angvel: np.ndarray,
      owner_xy: tuple[float, float],
      owner_heading: float,
      owner_paused: bool,
      side: str = 'right',
      obstacles: tuple[tuple[float, float, float], ...] | list[tuple[float, float, float]] = (),
      avoid_obstacles: bool = True,
      owner_vel: tuple[float, float] = (0.0, 0.0),
  ) -> tuple[np.ndarray, str, float, float, bool]:
    """Walks closely alongside an enrolled owner (real-dog heel) while dodging obstacles."""
    t = float(sim_time)
    if dt is None:
      dt_eff = 0.002 if self._last_time is None else max(0.0, t - self._last_time)
    else:
      dt_eff = max(0.0, float(dt))
    self._last_time = t

    ox, oy = float(owner_xy[0]), float(owner_xy[1])
    oh = float(owner_heading)
    ch, sh = math.cos(oh), math.sin(oh)
    if side == 'left':
      tx = ox - 0.32 * ch - 0.44 * sh
      ty = oy - 0.32 * sh + 0.44 * ch
    elif side == 'center':
      tx = ox - 0.65 * ch
      ty = oy - 0.65 * sh
    else:
      tx = ox - 0.32 * ch + 0.44 * sh
      ty = oy - 0.32 * sh - 0.44 * ch

    rx, ry = float(base_pos[0]), float(base_pos[1])
    _, _, ryaw = quat_to_rpy(base_quat)
    sep_m = math.hypot(ox - rx, oy - ry)
    dx, dy = tx - rx, ty - ry
    err_d = math.hypot(dx, dy)
    elapsed = max(0.0, t - self.mode_start_time)

    if owner_paused and err_d < 0.20:
      vx_w, vy_w = 0.0, 0.0
    else:
      vx_w = float(owner_vel[0]) + 1.45 * dx
      vy_w = float(owner_vel[1]) + 1.45 * dy

    nearest_obs = 9.9
    avoiding = False
    if avoid_obstacles and obstacles:
      vx_w, vy_w, nearest_obs, avoiding = cbf_avoid_obstacles_world(
          rx, ry, vx_w, vy_w, obstacles, clearance=0.68, hard_r=0.44
      )

    cy, sy = math.cos(ryaw), math.sin(ryaw)
    vx_c = float(np.clip(cy * vx_w + sy * vy_w, -0.25, 0.50))
    vy_c = float(np.clip(-sy * vx_w + cy * vy_w, -0.26, 0.26))
    eyaw = wrap_angle(oh - ryaw)
    side_bias = 1.0 if side == 'right' else (-1.0 if side == 'left' else 0.0)
    if t < self._greet_until and not avoiding:
      self._pause_elapsed = 0.0
      q_raw = self._pose_happy_wag(t - (self._greet_until - 1.35))
      label = f'sevinir! ({sep_m:.2f}m)'
      vel_limit = 5.0
    elif owner_paused and err_d < 0.22 and not avoiding and abs(eyaw) < 0.24:
      self._pause_elapsed += dt_eff
      if self._pause_elapsed < 1.65:
        q_raw = self._pose_attentive_lookup(
            self._pause_elapsed, side_bias=side_bias
        )
        label = f'sahibe baxir ({sep_m:.2f}m)'
        vel_limit = 4.5
      else:
        q_raw = self._pose_dog_sit(
            self._pause_elapsed - 1.65, side_bias=side_bias
        )
        label = f'yaninda oturdu ({sep_m:.2f}m)'
        vel_limit = 4.2
    else:
      self._pause_elapsed = 0.0
      vyaw_c = float(np.clip(1.6 * eyaw, -0.70, 0.70))
      label = (
          f'manie yan kecir ({nearest_obs:.2f}m)'
          if avoiding
          else (f'dayanir ({sep_m:.2f}m)' if owner_paused else f'yaninda gedir ({sep_m:.2f}m)')
      )
      q_raw = self._target_for_drive(
          elapsed,
          crouch_offset,
          base_quat,
          base_angvel,
          vx=vx_c,
          vy=vy_c,
          vyaw=vyaw_c,
          dt=dt_eff,
      )
      vel_limit = self.max_joint_vel

    max_delta = vel_limit * max(dt_eff, 1e-4)
    delta = np.clip(q_raw - self._q_cmd, -max_delta, max_delta)
    self._q_cmd = np.clip(self._q_cmd + delta, JOINT_MIN, JOINT_MAX)
    return self._q_cmd.copy(), label, sep_m, nearest_obs, avoiding

  def step_goto_target(
      self,
      sim_time: float,
      dt: float | None,
      crouch_offset: float,
      base_pos: np.ndarray,
      base_quat: np.ndarray,
      base_angvel: np.ndarray,
      target_xy: tuple[float, float],
      obstacles: tuple[tuple[float, float, float], ...] | list[tuple[float, float, float]] = (),
      avoid_obstacles: bool = True,
  ) -> tuple[np.ndarray, str, float, float, bool]:
    """Autonomous point-to-point navigation toward target_xy with CBF obstacle avoidance."""
    t = float(sim_time)
    if dt is None:
      dt_eff = 0.002 if self._last_time is None else max(0.0, t - self._last_time)
    else:
      dt_eff = max(0.0, float(dt))
    self._last_time = t

    rx, ry = float(base_pos[0]), float(base_pos[1])
    dx = float(target_xy[0]) - rx
    dy = float(target_xy[1]) - ry
    dist = math.hypot(dx, dy)
    _, _, yaw = quat_to_rpy(base_quat)
    elapsed = max(0.0, t - self.mode_start_time)

    nearest_obs = 9.9
    avoiding = False
    if dist < 0.18:
      q_raw = self._target_for_drive(
          elapsed, crouch_offset, base_quat, base_angvel, vx=0.0, vy=0.0, vyaw=0.0
      )
      label = f'catdi ({dist:.2f}m)'
    else:
      speed = float(np.clip(0.55 * dist, 0.20, 0.48))
      vx_w = speed * dx / max(dist, 1e-4)
      vy_w = speed * dy / max(dist, 1e-4)
      if avoid_obstacles and obstacles:
        vx_w, vy_w, nearest_obs, avoiding = cbf_avoid_obstacles_world(
            rx, ry, vx_w, vy_w, obstacles
        )
      cy, sy = math.cos(yaw), math.sin(yaw)
      vx_c = float(np.clip(cy * vx_w + sy * vy_w, -0.25, 0.48))
      vy_c = float(np.clip(-sy * vx_w + cy * vy_w, -0.26, 0.26))
      aim_yaw = math.atan2(vy_w, vx_w) if math.hypot(vx_w, vy_w) > 0.08 else math.atan2(dy, dx)
      err = wrap_angle(aim_yaw - yaw)
      vyaw_c = float(np.clip(1.5 * err, -0.70, 0.70))
      q_raw = self._target_for_drive(
          elapsed, crouch_offset, base_quat, base_angvel, vx=vx_c, vy=vy_c, vyaw=vyaw_c
      )
      label = f'manie yan ({nearest_obs:.2f}m)' if avoiding else f'hedefe ({dist:.2f}m)'

    max_delta = self.max_joint_vel * max(dt_eff, 1e-4)
    delta = np.clip(q_raw - self._q_cmd, -max_delta, max_delta)
    self._q_cmd = np.clip(self._q_cmd + delta, JOINT_MIN, JOINT_MAX)
    return self._q_cmd.copy(), label, dist, nearest_obs, avoiding

  def step_chase_ball(
      self,
      sim_time: float,
      dt: float | None,
      crouch_offset: float,
      base_pos: np.ndarray,
      base_quat: np.ndarray,
      base_angvel: np.ndarray,
      ball_pos: np.ndarray,
  ) -> tuple[np.ndarray, str]:
    """Steers Go2 toward ball_pos and walks to kick it."""
    t = float(sim_time)
    if dt is None:
      dt_eff = 0.002 if self._last_time is None else max(0.0, t - self._last_time)
    else:
      dt_eff = max(0.0, float(dt))
    self._last_time = t

    dx = float(ball_pos[0]) - float(base_pos[0])
    dy = float(ball_pos[1]) - float(base_pos[1])
    dist = math.hypot(dx, dy)
    _, _, yaw = quat_to_rpy(base_quat)
    err = wrap_angle(math.atan2(dy, dx) - yaw)
    vyaw = float(np.clip(1.6 * err, -0.85, 0.85))
    vx = 0.50 if abs(err) < 0.45 else 0.15

    elapsed = max(0.0, t - self.mode_start_time)
    q_raw = self._target_for_drive(
        elapsed, crouch_offset, base_quat, base_angvel, vx=vx, vy=0.0, vyaw=vyaw
    )
    max_delta = self.max_joint_vel * max(dt_eff, 1e-4)
    delta = np.clip(q_raw - self._q_cmd, -max_delta, max_delta)
    self._q_cmd = np.clip(self._q_cmd + delta, JOINT_MIN, JOINT_MAX)
    return self._q_cmd.copy(), f'chase_ball ({dist:.2f}m)'


def compute_pd_torque(
    q_des: np.ndarray,
    q_cur: np.ndarray,
    qd_cur: np.ndarray,
    kp: float,
    kd: float,
    ctrl_min: np.ndarray,
    ctrl_max: np.ndarray,
) -> np.ndarray:
  """Computes clipped PD motor torques for all 12 joints."""
  tau = kp * (q_des - q_cur) - kd * qd_cur
  return np.clip(tau, ctrl_min, ctrl_max)


def apply_safety_guardian(
    tau: np.ndarray,
    q_cur: np.ndarray,
    qd_cur: np.ndarray,
    base_quat: np.ndarray | None,
    ctrl_min: np.ndarray,
    ctrl_max: np.ndarray,
    allow_flip: bool = False,
    safe_mode: bool = True,
) -> tuple[np.ndarray, bool]:
  """Protects motors and frame on tip-over and caps normal-mode torques."""
  del q_cur
  if not allow_flip and base_quat is not None:
    qx, qy = float(base_quat[1]), float(base_quat[2])
    up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
    if up_z < 0.42:
      tau_safe = np.clip(-2.5 * qd_cur, ctrl_min * 0.3, ctrl_max * 0.3)
      return tau_safe, True

  if safe_mode and not allow_flip:
    return np.clip(tau, ctrl_min * 0.75, ctrl_max * 0.75), False

  return np.clip(tau, ctrl_min, ctrl_max), False
