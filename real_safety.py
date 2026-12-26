"""Hardware safety guards for connecting Unitree Go2 code to a real robot.

Pure Python + NumPy module (no MuJoCo or unitree_sdk2py imports) so every
safety check can be unit-tested offline and reused across real_go2_adapter.py
and real_go2_face_runner.py.
"""

from dataclasses import dataclass
import math
import os
import tempfile

from go2_controller import HOME_Q
from go2_controller import quat_to_rpy
from go2_controller import RAW_JNT_MAX
from go2_controller import RAW_JNT_MIN
import numpy as np

# Safe resting pose on the floor (>9 deg inside mechanical joint limits).
LIE_DOWN_Q = np.array([0.0, 1.25, -2.45] * 4, dtype=np.float64)
SAFE_STAND_Q = HOME_Q.copy()

# Software joint stop limits inset by 0.08 rad (~4.6 deg) from physical stops.
REAL_JNT_MIN = RAW_JNT_MIN + 0.08
REAL_JNT_MAX = RAW_JNT_MAX - 0.08

# Hardware peak torque limits vs. safe continuous torque limits (~65% peak).
HARDWARE_TORQUE_LIMIT = np.array([23.7, 23.7, 45.43] * 4, dtype=np.float64)
REAL_TORQUE_LIMIT_SAFE = np.array([16.0, 16.0, 30.0] * 4, dtype=np.float64)

# Unitree SDK2 Go2 standing PD gains and safe gain envelopes.
REAL_DEFAULT_KP = 60.0
REAL_DEFAULT_KD = 2.5
REAL_MAX_KP = 75.0
REAL_MIN_KD = 1.8
REAL_MAX_KD = 8.0

# Joint velocity limits (rad/s).
REAL_STARTUP_VEL = 0.50
REAL_PARK_VEL = 0.45
REAL_TRICK_VEL = 3.0

# Thermal, battery, watchdog, tilt, and jam/collision thresholds.
REAL_MAX_TEMP_WARN_C = 65.0
REAL_MAX_TEMP_ABORT_C = 75.0
REAL_MIN_BATTERY_SOC = 15
REAL_WATCHDOG_TIMEOUT_SEC = 0.12
REAL_MAX_TILT_DEG = 42.0
REAL_MIN_UP_Z = 0.55
REAL_MAX_TRACKING_ERR_RAD = 0.55

# Modes that require explicit --allow-high-risk-stunts opt-in on real hardware.
HIGH_RISK_MODES: tuple[str, ...] = ('backflip', 'jump', 'walk_salto')

# Safe velocity caps for Unitree SportClient.Move().
SPORT_SAFE_VX_MAX = 0.50
SPORT_SAFE_VY_MAX = 0.30
SPORT_SAFE_VYAW_MAX = 0.60


def cosine_interpolate(
    q_start: np.ndarray, q_end: np.ndarray, alpha: float
) -> np.ndarray:
  """Smooth zero-endpoint-velocity cosine blend between two joint vectors."""
  a = max(0.0, min(1.0, float(alpha)))
  u = 0.5 * (1.0 - math.cos(math.pi * a))
  q0 = np.asarray(q_start, dtype=np.float64)
  q1 = np.asarray(q_end, dtype=np.float64)
  return (1.0 - u) * q0 + u * q1


def clamp_sport_velocity(
    vx: float, vy: float, vyaw: float
) -> tuple[float, float, float]:
  """Clamps SportClient.Move() velocity commands to conservative indoor caps."""
  return (
      float(np.clip(vx, -SPORT_SAFE_VX_MAX, SPORT_SAFE_VX_MAX)),
      float(np.clip(vy, -SPORT_SAFE_VY_MAX, SPORT_SAFE_VY_MAX)),
      float(np.clip(vyaw, -SPORT_SAFE_VYAW_MAX, SPORT_SAFE_VYAW_MAX)),
  )


def is_high_risk_mode(mode: str) -> bool:
  """Returns True if mode commands explosive aerial/high-torque maneuvers."""
  return mode in HIGH_RISK_MODES


@dataclass(frozen=True)
class SafetyDecision:
  """Outcome of a single real-robot safety check."""

  ok: bool
  action: str  # 'OK', 'PARK_AND_STOP', 'ESTOP_DAMP'
  reason: str
  warning: str = ''


class RealSafetyMonitor:
  """Validates sensor state and sanitizes motor commands for real Unitree Go2."""

  def __init__(
      self,
      watchdog_timeout_sec: float = REAL_WATCHDOG_TIMEOUT_SEC,
      max_tilt_deg: float = REAL_MAX_TILT_DEG,
      max_temp_warn_c: float = REAL_MAX_TEMP_WARN_C,
      max_temp_abort_c: float = REAL_MAX_TEMP_ABORT_C,
      min_battery_soc: int = REAL_MIN_BATTERY_SOC,
      max_tracking_err_rad: float = REAL_MAX_TRACKING_ERR_RAD,
  ) -> None:
    self.watchdog_timeout_sec = float(watchdog_timeout_sec)
    self.max_tilt_deg = float(max_tilt_deg)
    self.max_temp_warn_c = float(max_temp_warn_c)
    self.max_temp_abort_c = float(max_temp_abort_c)
    self.min_battery_soc = int(min_battery_soc)
    self.max_tracking_err_rad = float(max_tracking_err_rad)

  def check_state(
      self,
      now_sec: float,
      last_state_sec: float | None,
      q_cur: np.ndarray,
      qd_cur: np.ndarray,
      quat: np.ndarray,
      temps_c: np.ndarray | list[float] | None = None,
      battery_soc: int | None = None,
      motor_faults: np.ndarray | list[int] | None = None,
      allow_flip: bool = False,
  ) -> SafetyDecision:
    """Checks freshness, telemetry validity, hardware faults, tilt, temp, and battery."""
    if last_state_sec is None or (now_sec - last_state_sec) > self.watchdog_timeout_sec:
      return SafetyDecision(
          ok=False,
          action='ESTOP_DAMP',
          reason=(
              f'rt/lowstate watchdog timeout (>'
              f'{self.watchdog_timeout_sec * 1000:.0f} ms)'
          ),
      )

    q_arr = np.asarray(q_cur, dtype=np.float64)
    qd_arr = np.asarray(qd_cur, dtype=np.float64)
    quat_arr = np.asarray(quat, dtype=np.float64)
    if (
        q_arr.shape != (12,)
        or qd_arr.shape != (12,)
        or quat_arr.shape != (4,)
        or not np.all(np.isfinite(q_arr))
        or not np.all(np.isfinite(qd_arr))
        or not np.all(np.isfinite(quat_arr))
    ):
      return SafetyDecision(
          ok=False,
          action='ESTOP_DAMP',
          reason='Non-finite or invalid sensor telemetry',
      )

    if motor_faults is not None:
      faults = np.asarray(motor_faults, dtype=np.int64)
      if np.any(faults != 0):
        return SafetyDecision(
            ok=False,
            action='ESTOP_DAMP',
            reason=f'Motor hardware fault reported: {faults.tolist()}',
        )

    q_norm = float(np.linalg.norm(quat_arr))
    if q_norm < 1e-6:
      return SafetyDecision(
          ok=False,
          action='ESTOP_DAMP',
          reason='Invalid zero-norm IMU quaternion',
      )
    qn = quat_arr / q_norm
    _, qx, qy, _ = float(qn[0]), float(qn[1]), float(qn[2]), float(qn[3])
    up_z = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll, pitch, _ = quat_to_rpy(qn)
    max_tilt = math.radians(self.max_tilt_deg)
    if not allow_flip and (
        up_z < REAL_MIN_UP_Z or abs(roll) > max_tilt or abs(pitch) > max_tilt
    ):
      return SafetyDecision(
          ok=False,
          action='ESTOP_DAMP',
          reason=(
              f'Tilt/fall safety cutoff (roll={math.degrees(roll):.1f} deg, '
              f'pitch={math.degrees(pitch):.1f} deg, up_z={up_z:.2f})'
          ),
      )

    warning = ''
    if temps_c is not None and len(temps_c) > 0:
      max_temp = float(np.max(np.asarray(temps_c, dtype=np.float64)))
      if not math.isfinite(max_temp):
        return SafetyDecision(
            ok=False,
            action='ESTOP_DAMP',
            reason='Non-finite motor temperature telemetry',
        )
      if max_temp >= self.max_temp_abort_c:
        return SafetyDecision(
            ok=False,
            action='PARK_AND_STOP',
            reason=f'Motor over-temperature ({max_temp:.1f} C >= {self.max_temp_abort_c:.1f} C)',
        )
      if max_temp >= self.max_temp_warn_c:
        warning = f'High motor temperature ({max_temp:.1f} C)'

    if battery_soc is not None and 0 < int(battery_soc) < self.min_battery_soc:
      return SafetyDecision(
          ok=False,
          action='PARK_AND_STOP',
          reason=f'Low battery SOC ({int(battery_soc)}% < {self.min_battery_soc}%)',
      )

    return SafetyDecision(ok=True, action='OK', reason='', warning=warning)

  def sanitize_position_cmd(
      self,
      q_prev: np.ndarray,
      q_des: np.ndarray,
      q_cur: np.ndarray,
      dt: float,
      kp: float,
      kd: float,
      max_vel: float = REAL_TRICK_VEL,
      check_tracking: bool = True,
  ) -> tuple[np.ndarray, float, float, SafetyDecision]:
    """Rate-limits, stop-clamps, gain-clamps, and jam-checks a 12-DOF position command."""
    q_prev_a = np.asarray(q_prev, dtype=np.float64)
    q_des_a = np.asarray(q_des, dtype=np.float64)
    q_cur_a = np.asarray(q_cur, dtype=np.float64)
    if (
        not np.all(np.isfinite(q_prev_a))
        or not np.all(np.isfinite(q_des_a))
        or not np.all(np.isfinite(q_cur_a))
        or not math.isfinite(float(kp))
        or not math.isfinite(float(kd))
    ):
      return (
          q_cur_a.copy(),
          0.0,
          REAL_MIN_KD,
          SafetyDecision(
              ok=False,
              action='ESTOP_DAMP',
              reason='Non-finite position command or gains',
          ),
      )

    kp_safe = float(np.clip(kp, 0.0, REAL_MAX_KP))
    kd_safe = float(np.clip(kd, REAL_MIN_KD, REAL_MAX_KD))
    max_delta = float(max(0.0, max_vel)) * max(float(dt), 1e-4)
    delta = np.clip(q_des_a - q_prev_a, -max_delta, max_delta)
    q_safe = np.clip(q_prev_a + delta, REAL_JNT_MIN, REAL_JNT_MAX)

    if check_tracking:
      max_err = float(np.max(np.abs(q_safe - q_cur_a)))
      if max_err > self.max_tracking_err_rad:
        return (
            q_cur_a.copy(),
            kp_safe,
            kd_safe,
            SafetyDecision(
                ok=False,
                action='PARK_AND_STOP',
                reason=(
                    f'Joint tracking error / possible collision or jam '
                    f'({max_err:.3f} rad > {self.max_tracking_err_rad:.3f} rad)'
                ),
            ),
        )

    return q_safe, kp_safe, kd_safe, SafetyDecision(ok=True, action='OK', reason='')

  def sanitize_torque_cmd(
      self,
      tau: np.ndarray,
      q_cur: np.ndarray,
      qd_cur: np.ndarray,
      allow_high_risk: bool = False,
  ) -> tuple[np.ndarray, SafetyDecision]:
    """Soft-stops and clips a 12-DOF feedforward torque command."""
    tau_a = np.asarray(tau, dtype=np.float64).copy()
    q_a = np.asarray(q_cur, dtype=np.float64)
    qd_a = np.asarray(qd_cur, dtype=np.float64)
    if (
        not np.all(np.isfinite(tau_a))
        or not np.all(np.isfinite(q_a))
        or not np.all(np.isfinite(qd_a))
    ):
      return (
          np.zeros(12, dtype=np.float64),
          SafetyDecision(
              ok=False,
              action='ESTOP_DAMP',
              reason='Non-finite torque command or joint telemetry',
          ),
      )

    # Zero outward torque when within 0.04 rad of software stop and moving toward it.
    margin = 0.04
    for i in range(12):
      if q_a[i] <= REAL_JNT_MIN[i] + margin and (qd_a[i] < 0.0 or tau_a[i] < 0.0):
        tau_a[i] = max(0.0, tau_a[i])
      elif q_a[i] >= REAL_JNT_MAX[i] - margin and (qd_a[i] > 0.0 or tau_a[i] > 0.0):
        tau_a[i] = min(0.0, tau_a[i])

    lim = HARDWARE_TORQUE_LIMIT if allow_high_risk else REAL_TORQUE_LIMIT_SAFE
    tau_a = np.clip(tau_a, -lim, lim)
    return tau_a, SafetyDecision(ok=True, action='OK', reason='')


def _pid_is_alive(pid: int) -> bool:
  """Best-effort cross-platform check for whether a PID is currently alive."""
  if pid <= 0:
    return False
  if os.name == 'nt':
    try:
      import ctypes

      kernel32 = ctypes.windll.kernel32
      PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
      STILL_ACTIVE = 259
      handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
      if not handle:
        return False
      try:
        code = ctypes.c_ulong()
        if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
          return code.value == STILL_ACTIVE
        return True
      finally:
        kernel32.CloseHandle(handle)
    except Exception:
      return False
  try:
    os.kill(pid, 0)
    return True
  except ProcessLookupError:
    return False
  except PermissionError:
    return True
  except OSError:
    return False


class SingleInstanceLock:
  """Prevents two processes from commanding the same real Unitree Go2 motor bus."""

  def __init__(self, lock_path: str | None = None) -> None:
    self.lock_path = lock_path or os.path.join(
        tempfile.gettempdir(), 'unitree_go2_real_bus.lock'
    )
    self._acquired = False

  def __enter__(self) -> 'SingleInstanceLock':
    if os.path.exists(self.lock_path):
      try:
        with open(self.lock_path, 'r', encoding='utf-8') as f:
          existing_pid = int(f.read().strip() or '0')
      except (OSError, ValueError):
        existing_pid = 0
      if existing_pid != os.getpid() and _pid_is_alive(existing_pid):
        raise RuntimeError(
            f'Another real Go2 controller (PID {existing_pid}) already holds '
            f'the motor bus lock ({self.lock_path}). Refusing concurrent access.'
        )
    # Atomic-ish create after removing stale lock.
    try:
      if os.path.exists(self.lock_path):
        os.remove(self.lock_path)
    except OSError:
      pass
    fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
      os.write(fd, str(os.getpid()).encode('ascii'))
    finally:
      os.close(fd)
    self._acquired = True
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    del exc_type, exc, tb
    if self._acquired:
      try:
        if os.path.exists(self.lock_path):
          os.remove(self.lock_path)
      except OSError:
        pass
      self._acquired = False
