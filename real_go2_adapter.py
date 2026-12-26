"""Real Unitree Go2 Sim-to-Real adapter with layered hardware safety.

Safety defaults:
- Runs in --dry-run mode by default so accidental invocation never moves motors.
- Defaults to --backend sport (Unitree firmware balance, fall, and thermal
  protection stay 100% active).
- Blocks high-risk aerial stunts ('backflip', 'jump', 'walk_salto') unless
  --allow-high-risk-stunts is explicitly passed.
- Low-level EDU mode (--backend lowlevel) enforces SingleInstanceLock,
  RealSafetyMonitor (watchdog, tilt E-stop, thermal, battery, joint soft-stops,
  tracking-error jam cutoff), cosine startup ramp (<=0.50 rad/s), and
  drop-proof park-to-floor teardown inside finally + SIGINT/SIGTERM.
"""

import argparse
import math
import signal
import time

from go2_controller import Go2TrickController
from go2_controller import HOME_Q
from go2_controller import VALID_MODES
import numpy as np
from real_safety import clamp_sport_velocity
from real_safety import cosine_interpolate
from real_safety import is_high_risk_mode
from real_safety import LIE_DOWN_Q
from real_safety import REAL_DEFAULT_KD
from real_safety import REAL_DEFAULT_KP
from real_safety import REAL_PARK_VEL
from real_safety import REAL_STARTUP_VEL
from real_safety import REAL_TRICK_VEL
from real_safety import RealSafetyMonitor
from real_safety import SingleInstanceLock

# Hardware motor index mapping for Unitree Go2 SDK2 (FR=0..2, FL=3..5, RR=6..8, RL=9..11).
# Maps go2_controller.py order (FL, FR, RL, RR) -> Unitree SDK2 motor_cmd index.
CTRL_TO_SDK2_IDX: tuple[int, ...] = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)


def _check_high_risk_gate(mode: str, allow_high_risk: bool) -> None:
  if is_high_risk_mode(mode) and not allow_high_risk:
    raise SystemExit(
        f'SAFETY BLOCK: mode={mode!r} is a high-risk aerial/peak-torque stunt '
        'and is blocked on real hardware. Pass --allow-high-risk-stunts only '
        'on an EDU Go2 over soft mats with a clear workspace.'
    )


def _install_stop_handlers() -> dict[str, bool]:
  stop_flag = {'requested': False}

  def _handler(signum, frame):
    del signum, frame
    stop_flag['requested'] = True

  for sig_name in ('SIGINT', 'SIGTERM'):
    sig = getattr(signal, sig_name, None)
    if sig is not None:
      signal.signal(sig, _handler)
  return stop_flag


def run_dry_run(
    backend: str,
    mode: str,
    vx: float,
    vy: float,
    vyaw: float,
    kp: float,
    kd: float,
    max_joint_vel: float,
    allow_high_risk: bool,
    steps: int,
) -> None:
  _check_high_risk_gate(mode, allow_high_risk)

  if backend == 'sport':
    svx, svy, svyaw = clamp_sport_velocity(vx, vy, vyaw)
    print(
        f'[dry-run/sport] mode={mode} safe_vel=({svx:.2f}, {svy:.2f}, {svyaw:.2f}) '
        'firmware_safety=ON (StopMove + StandDown on exit)'
    )
    return

  monitor = RealSafetyMonitor()
  ctrl = Go2TrickController(max_joint_vel=max_joint_vel)
  ctrl.reset(sim_time=0.0, q_init=HOME_Q)
  if mode == 'drive':
    ctrl.set_drive(vx, vy, vyaw, sim_time=0.0)
  elif mode == 'backflip':
    ctrl.trigger_backflip(sim_time=0.0)
  elif mode == 'jump':
    ctrl.trigger_jump(sim_time=0.0)
  else:
    ctrl.set_mode(mode, sim_time=0.0)

  dt = 0.002
  quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
  angvel = np.zeros(3, dtype=np.float64)
  q_prev = HOME_Q.copy()
  qd_zero = np.zeros(12, dtype=np.float64)
  ctrl_min = -np.array([23.7, 23.7, 45.43] * 4, dtype=np.float64)
  ctrl_max = np.array([23.7, 23.7, 45.43] * 4, dtype=np.float64)

  for i in range(steps):
    t = i * dt
    state_ok = monitor.check_state(
        t, t, HOME_Q, qd_zero, quat, temps_c=[35.0] * 12, battery_soc=85,
        allow_flip=(mode == 'backflip'),
    )
    if not state_ok.ok:
      raise RuntimeError(f'Unexpected dry-run safety abort: {state_ok.reason}')

    if mode == 'backflip':
      tau_raw, submode = ctrl.compute_backflip_torque(
          t, dt, HOME_Q, qd_zero, angvel, ctrl_min, ctrl_max
      )
      tau, dec = monitor.sanitize_torque_cmd(
          tau_raw, HOME_Q, qd_zero, allow_high_risk=allow_high_risk
      )
      info = f'tau=[{tau[0]:.2f}, {tau[1]:.2f}, {tau[2]:.2f}, ...] ok={dec.ok}'
    elif mode == 'jump':
      tau_raw, submode = ctrl.compute_jump_torque(
          t, HOME_Q, qd_zero, ctrl_min, ctrl_max
      )
      tau, dec = monitor.sanitize_torque_cmd(
          tau_raw, HOME_Q, qd_zero, allow_high_risk=allow_high_risk
      )
      info = f'tau=[{tau[0]:.2f}, {tau[1]:.2f}, {tau[2]:.2f}, ...] ok={dec.ok}'
    else:
      q_des, submode = ctrl.step(t, dt=dt, base_quat=quat, base_angvel=angvel)
      if q_des is None:
        info = 'None (damped)'
      else:
        q_safe, kp_safe, kd_safe, dec = monitor.sanitize_position_cmd(
            q_prev, q_des, HOME_Q, dt, kp, kd, max_vel=max_joint_vel
        )
        q_prev = q_safe
        info = (
            f'q_safe=[{q_safe[0]:.3f}, {q_safe[1]:.3f}, {q_safe[2]:.3f}, ...] '
            f'kp={kp_safe:.1f} kd={kd_safe:.1f} ok={dec.ok}'
        )
    if i == 0 or i == steps - 1:
      print(
          f'[dry-run/lowlevel] step={i} t={t:.3f}s mode={mode} ({submode}) {info}'
      )


def run_real_sport(
    iface: str,
    mode: str,
    vx: float,
    vy: float,
    vyaw: float,
    allow_high_risk: bool,
) -> None:
  """Safest real-robot mode: delegates balance/safety to Unitree firmware SportClient."""
  _check_high_risk_gate(mode, allow_high_risk)
  try:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.sport.sport_client import SportClient
  except ImportError as exc:
    raise RuntimeError(
        'unitree_sdk2py is not installed. Install Unitree SDK2 Python bindings '
        'on the robot/companion computer or use --dry-run.'
    ) from exc

  stop_flag = _install_stop_handlers()
  ChannelFactoryInitialize(0, iface)
  client = SportClient()
  client.SetTimeout(5.0)
  client.Init()

  svx, svy, svyaw = clamp_sport_velocity(vx, vy, vyaw)
  print(f'[sport] Connected on {iface}. Running mode={mode} (Ctrl+C to sit safely)...')
  try:
    if mode == 'off':
      client.StopMove()
      client.StandDown()
      client.Damp()
      return
    client.BalanceStand()
    if mode == 'stand':
      while not stop_flag['requested']:
        time.sleep(0.1)
    elif mode == 'wave':
      client.Hello()
      while not stop_flag['requested']:
        time.sleep(0.1)
    elif mode == 'bow':
      client.Stretch()
      while not stop_flag['requested']:
        time.sleep(0.1)
    elif mode == 'dance':
      client.Dance1()
      while not stop_flag['requested']:
        time.sleep(0.1)
    elif mode == 'look_around':
      t0 = time.monotonic()
      while not stop_flag['requested']:
        t = time.monotonic() - t0
        roll = 0.14 * math.sin(2.0 * math.pi * 0.25 * t)
        pitch = 0.16 * math.sin(2.0 * math.pi * 0.35 * t)
        yaw = 0.20 * math.sin(2.0 * math.pi * 0.20 * t)
        client.Euler(roll, pitch, yaw)
        time.sleep(0.05)
    elif mode in ('drive', 'patrol', 'spin360'):
      t0 = time.monotonic()
      while not stop_flag['requested']:
        t = time.monotonic() - t0
        if mode == 'patrol':
          cycle = t % 5.2
          if cycle >= 3.0:
            client.Move(0.0, 0.0, 0.50)
          else:
            client.Move(min(svx, 0.35), 0.0, 0.0)
        elif mode == 'spin360':
          if t < 4.5:
            client.Move(0.0, 0.0, 0.55)
          else:
            client.StopMove()
        else:
          client.Move(svx, svy, svyaw)
        time.sleep(0.05)
    else:
      print(f'[sport] Mode {mode!r} is not mapped in SportClient; holding BalanceStand.')
      while not stop_flag['requested']:
        time.sleep(0.1)
  finally:
    print('\n[sport] Stopping safely (StopMove -> StandDown)...')
    try:
      client.StopMove()
      time.sleep(0.2)
      client.StandDown()
    except Exception as exc:
      print(f'[sport] Cleanup warning: {exc}')


def _read_lowstate(state) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int | None, np.ndarray]:
  q = np.array(
      [state.motor_state[sdk_i].q for sdk_i in CTRL_TO_SDK2_IDX],
      dtype=np.float64,
  )
  qd = np.array(
      [state.motor_state[sdk_i].dq for sdk_i in CTRL_TO_SDK2_IDX],
      dtype=np.float64,
  )
  temps = np.array(
      [getattr(state.motor_state[sdk_i], 'temperature', 0.0) for sdk_i in CTRL_TO_SDK2_IDX],
      dtype=np.float64,
  )
  faults = np.array(
      [getattr(state.motor_state[sdk_i], 'lost', 0) for sdk_i in CTRL_TO_SDK2_IDX],
      dtype=np.int64,
  )
  quat = np.array(state.imu_state.quaternion, dtype=np.float64)
  angvel = np.array(state.imu_state.gyroscope, dtype=np.float64)
  bms = getattr(state, 'bms_state', None)
  soc = int(getattr(bms, 'soc', 0)) if bms is not None else None
  return q, qd, quat, angvel, temps, soc, faults


def _write_pos_cmd(pub, crc, cmd, q_des: np.ndarray, kp: float, kd: float) -> None:
  for ctrl_i, sdk_i in enumerate(CTRL_TO_SDK2_IDX):
    cmd.motor_cmd[sdk_i].mode = 0x01
    cmd.motor_cmd[sdk_i].q = float(q_des[ctrl_i])
    cmd.motor_cmd[sdk_i].dq = 0.0
    cmd.motor_cmd[sdk_i].kp = float(kp)
    cmd.motor_cmd[sdk_i].kd = float(kd)
    cmd.motor_cmd[sdk_i].tau = 0.0
  cmd.crc = crc.Crc(cmd)
  pub.Write(cmd)


def _write_damp_cmd(pub, crc, cmd, kd: float = 3.5) -> None:
  for sdk_i in CTRL_TO_SDK2_IDX:
    cmd.motor_cmd[sdk_i].mode = 0x01
    cmd.motor_cmd[sdk_i].q = 0.0
    cmd.motor_cmd[sdk_i].dq = 0.0
    cmd.motor_cmd[sdk_i].kp = 0.0
    cmd.motor_cmd[sdk_i].kd = float(kd)
    cmd.motor_cmd[sdk_i].tau = 0.0
  cmd.crc = crc.Crc(cmd)
  pub.Write(cmd)


def run_real_lowlevel(
    iface: str,
    mode: str,
    vx: float,
    vy: float,
    vyaw: float,
    kp: float,
    kd: float,
    max_joint_vel: float,
    allow_high_risk: bool,
) -> None:
  """Guarded EDU low-level 500 Hz controller with cosine startup and drop-proof park."""
  _check_high_risk_gate(mode, allow_high_risk)
  try:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.core.channel import ChannelPublisher
    from unitree_sdk2py.core.channel import ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
    from unitree_sdk2py.utils.crc import CRC
  except ImportError as exc:
    raise RuntimeError(
        'unitree_sdk2py is not installed. Install Unitree SDK2 Python bindings '
        'on the robot/companion computer or use --dry-run.'
    ) from exc

  monitor = RealSafetyMonitor()
  stop_flag = _install_stop_handlers()

  with SingleInstanceLock():
    ChannelFactoryInitialize(0, iface)
    state_box: dict[str, object] = {'msg': None, 'ts': None}

    def on_state(msg: LowState_) -> None:
      state_box['msg'] = msg
      state_box['ts'] = time.monotonic()

    sub = ChannelSubscriber('rt/lowstate', LowState_)
    sub.Init(on_state, 10)
    pub = ChannelPublisher('rt/lowcmd', LowCmd_)
    pub.Init()
    crc = CRC()

    print(f'[lowlevel] Waiting for rt/lowstate on {iface}...')
    while state_box['msg'] is None and not stop_flag['requested']:
      time.sleep(0.02)
    if state_box['msg'] is None:
      return

    q_start, _, _, _, _, _, _ = _read_lowstate(state_box['msg'])
    ctrl = Go2TrickController(max_joint_vel=max_joint_vel)
    ctrl.reset(sim_time=0.0, q_init=HOME_Q)
    if mode == 'drive':
      ctrl.set_drive(vx, vy, vyaw, sim_time=0.0)
    elif mode == 'backflip':
      ctrl.trigger_backflip(sim_time=0.0)
    elif mode == 'jump':
      ctrl.trigger_jump(sim_time=0.0)
    else:
      ctrl.set_mode(mode, sim_time=0.0)

    cmd = unitree_go_msg_dds__LowCmd_()
    cmd.head[0] = 0xFE
    cmd.head[1] = 0xEF
    cmd.level_flag = 0xFF
    cmd.gpio = 0
    for m in range(20):
      cmd.motor_cmd[m].mode = 0x01
      cmd.motor_cmd[m].q = 0.0
      cmd.motor_cmd[m].dq = 0.0
      cmd.motor_cmd[m].kp = 0.0
      cmd.motor_cmd[m].kd = 0.0
      cmd.motor_cmd[m].tau = 0.0

    dt = 0.002
    estop_triggered = False
    last_warn_t = -10.0

    def _safe_sleep(loop_start: float) -> None:
      left = dt - (time.monotonic() - loop_start)
      if left > 0:
        time.sleep(left)

    def _interpolate_phase(q_end: np.ndarray, kp_start: float, kp_end: float, max_vel: float, min_sec: float) -> bool:
      nonlocal estop_triggered
      q0, _, _, _, _, _, _ = _read_lowstate(state_box['msg'])
      dur = max(min_sec, float(np.max(np.abs(q_end - q0))) / max(0.1, max_vel))
      t_start = time.monotonic()
      while True:
        loop_start = time.monotonic()
        now = loop_start
        alpha = min(1.0, (now - t_start) / dur)
        q_cur, qd_cur, quat, _, temps, soc, faults = _read_lowstate(state_box['msg'])
        dec = monitor.check_state(
            now, state_box['ts'], q_cur, qd_cur, quat,
            temps_c=temps, battery_soc=soc, motor_faults=faults, allow_flip=False,
        )
        if not dec.ok:
          print(f'\n[SAFETY {dec.action}] {dec.reason}')
          if dec.action == 'ESTOP_DAMP':
            estop_triggered = True
          return False
        q_des = cosine_interpolate(q0, q_end, alpha)
        kp_eff = kp_start + (kp_end - kp_start) * alpha
        q_safe, kp_safe, kd_safe, cdec = monitor.sanitize_position_cmd(
            q_des, q_des, q_cur, dt, kp_eff, kd, max_vel=max_vel, check_tracking=True
        )
        if not cdec.ok:
          print(f'\n[SAFETY {cdec.action}] {cdec.reason}')
          if cdec.action == 'ESTOP_DAMP':
            estop_triggered = True
          return False
        _write_pos_cmd(pub, crc, cmd, q_safe, kp_safe, kd_safe)
        if alpha >= 1.0:
          return True
        if stop_flag['requested'] and q_end is HOME_Q:
          return False
        _safe_sleep(loop_start)

    try:
      print('[lowlevel] Phase 1: Smooth cosine startup to standing pose (<=0.50 rad/s)...')
      if not _interpolate_phase(HOME_Q, 35.0, min(kp, 60.0), REAL_STARTUP_VEL, 2.5):
        return

      print(f'[lowlevel] Phase 2: Running mode={mode} (Ctrl+C to park & sit down safely)...')
      t0 = time.monotonic()
      q_prev = HOME_Q.copy()
      while not stop_flag['requested']:
        loop_start = time.monotonic()
        now = loop_start
        t = now - t0
        q_cur, qd_cur, quat, angvel, temps, soc, faults = _read_lowstate(state_box['msg'])
        allow_flip = mode == 'backflip' and allow_high_risk
        sdec = monitor.check_state(
            now, state_box['ts'], q_cur, qd_cur, quat,
            temps_c=temps, battery_soc=soc, motor_faults=faults, allow_flip=allow_flip,
        )
        if not sdec.ok:
          print(f'\n[SAFETY {sdec.action}] {sdec.reason}')
          if sdec.action == 'ESTOP_DAMP':
            estop_triggered = True
          break
        if sdec.warning and (now - last_warn_t) > 2.0:
          print(f'[SAFETY WARN] {sdec.warning}')
          last_warn_t = now

        if mode in ('backflip', 'jump'):
          lim = np.array([23.7, 23.7, 45.43] * 4, dtype=np.float64)
          if mode == 'backflip':
            tau_raw, _ = ctrl.compute_backflip_torque(t, dt, q_cur, qd_cur, angvel, -lim, lim)
          else:
            tau_raw, _ = ctrl.compute_jump_torque(t, q_cur, qd_cur, -lim, lim)
          tau_safe, tdec = monitor.sanitize_torque_cmd(
              tau_raw, q_cur, qd_cur, allow_high_risk=allow_high_risk
          )
          if not tdec.ok:
            print(f'\n[SAFETY {tdec.action}] {tdec.reason}')
            estop_triggered = True
            break
          for ctrl_i, sdk_i in enumerate(CTRL_TO_SDK2_IDX):
            cmd.motor_cmd[sdk_i].mode = 0x01
            cmd.motor_cmd[sdk_i].q = 0.0
            cmd.motor_cmd[sdk_i].dq = 0.0
            cmd.motor_cmd[sdk_i].kp = 0.0
            cmd.motor_cmd[sdk_i].kd = 0.0
            cmd.motor_cmd[sdk_i].tau = float(tau_safe[ctrl_i])
          cmd.crc = crc.Crc(cmd)
          pub.Write(cmd)
        else:
          q_des, _ = ctrl.step(t, dt=dt, base_quat=quat, base_angvel=angvel)
          if q_des is None:
            _write_damp_cmd(pub, crc, cmd, kd=3.0)
          else:
            q_safe, kp_safe, kd_safe, cdec = monitor.sanitize_position_cmd(
                q_prev, q_des, q_cur, dt, kp, kd, max_vel=max_joint_vel
            )
            if not cdec.ok:
              print(f'\n[SAFETY {cdec.action}] {cdec.reason}')
              if cdec.action == 'ESTOP_DAMP':
                estop_triggered = True
              break
            q_prev = q_safe
            _write_pos_cmd(pub, crc, cmd, q_safe, kp_safe, kd_safe)
        _safe_sleep(loop_start)
    finally:
      if estop_triggered:
        print('[lowlevel] E-STOP: entering controlled damping (kp=0, kd=3.5)...')
        end_t = time.monotonic() + 0.4
        while time.monotonic() < end_t:
          t_l = time.monotonic()
          _write_damp_cmd(pub, crc, cmd, kd=3.5)
          _safe_sleep(t_l)
      else:
        print('[lowlevel] Phase 3: Drop-proof park (q_cur -> HOME_Q -> LIE_DOWN_Q -> damp)...')
        ok_stand = _interpolate_phase(HOME_Q, min(kp, 60.0), min(kp, 60.0), REAL_PARK_VEL, 1.0)
        if ok_stand:
          _interpolate_phase(LIE_DOWN_Q, min(kp, 60.0), 50.0, REAL_PARK_VEL, 2.0)
          hold_end = time.monotonic() + 0.3
          while time.monotonic() < hold_end:
            t_l = time.monotonic()
            _write_pos_cmd(pub, crc, cmd, LIE_DOWN_Q, 50.0, 2.5)
            _safe_sleep(t_l)
        damp_end = time.monotonic() + 0.3
        while time.monotonic() < damp_end:
          t_l = time.monotonic()
          _write_damp_cmd(pub, crc, cmd, kd=3.5)
          _safe_sleep(t_l)


def main() -> None:
  parser = argparse.ArgumentParser(description='Run Go2 walking/tricks safely on real Unitree Go2.')
  parser.add_argument('--backend', default='sport', choices=('sport', 'lowlevel'))
  parser.add_argument('--mode', default='wave', choices=VALID_MODES)
  parser.add_argument('--vx', type=float, default=0.35)
  parser.add_argument('--vy', type=float, default=0.0)
  parser.add_argument('--vyaw', type=float, default=0.0)
  parser.add_argument('--iface', default='eth0', help='Network interface to Go2')
  parser.add_argument('--kp', type=float, default=REAL_DEFAULT_KP)
  parser.add_argument('--kd', type=float, default=REAL_DEFAULT_KD)
  parser.add_argument('--max-joint-vel', type=float, default=REAL_TRICK_VEL)
  parser.add_argument('--allow-high-risk-stunts', action='store_true', default=False)
  parser.add_argument('--dry-run', action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument('--steps', type=int, default=5, help='Steps for --dry-run')
  args = parser.parse_args()

  if args.dry_run:
    run_dry_run(
        args.backend, args.mode, args.vx, args.vy, args.vyaw,
        args.kp, args.kd, args.max_joint_vel, args.allow_high_risk_stunts, args.steps,
    )
  elif args.backend == 'sport':
    run_real_sport(
        args.iface, args.mode, args.vx, args.vy, args.vyaw, args.allow_high_risk_stunts
    )
  else:
    run_real_lowlevel(
        args.iface, args.mode, args.vx, args.vy, args.vyaw,
        args.kp, args.kd, args.max_joint_vel, args.allow_high_risk_stunts,
    )


if __name__ == '__main__':
  main()
