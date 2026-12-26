"""Sim-to-Real runner connecting FaceVisionEngine + 4D LiDAR L1 to Unitree Go2.

Modes:
1. Default (camera reaction mode): recognizes enrolled faces from webcam or Go2
   VideoClient and triggers safe SportClient gestures (Hello, Stretch, Dance1).
2. --follow-owner <name|__any__>: front-camera visual following (SportClient).
3. --lidar-companion: Face-ID unlocks the matching 360-deg LiDAR cluster on
   rt/utlidar/cloud, then tracks that owner side-by-side even beside Go2 outside
   the camera FOV while dodging all other clusters via CBF + ObstaclesAvoidClient.
"""

import argparse
import os
import signal
import time

from face_vision import FaceVisionEngine
from go2_controller import Go2TrickController
from go2_controller import HOME_Q
from go2_lidar_tracker import LidarOwnerAndObstacleTracker
from go2_lidar_tracker import try_init_unitree_obstacles_avoid
from go2_lidar_tracker import UnitreeLidarSubscriber
import numpy as np
from real_safety import clamp_sport_velocity
from real_safety import is_high_risk_mode

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))

FOLLOW_SIDE_CX: dict[str, float] = {
    'center': 0.50,
    'right': 0.38,
    'left': 0.62,
}


def _open_webcam(index: int = 0):
  import cv2

  cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == 'nt' else None
  if cap is None or not cap.isOpened():
    if cap is not None:
      cap.release()
    cap = cv2.VideoCapture(index)
  if not cap.isOpened():
    raise RuntimeError(f'Failed to open webcam index {index}')
  return cap


def _execute_sport_action(sport_client, action: str) -> None:
  if action == 'wave':
    sport_client.Hello()
  elif action == 'bow':
    sport_client.Stretch()
  elif action == 'dance':
    sport_client.Dance1()
  elif action == 'look_around':
    sport_client.Euler(0.0, 0.12, 0.18)
  elif action == 'stand':
    sport_client.BalanceStand()
  else:
    print(f'  [sport] Action {action!r} not mapped on SportClient; holding BalanceStand.')
    sport_client.BalanceStand()


def _synthetic_lidar_cloud(owner_xy: tuple[float, float], pillar_xy: tuple[float, float]) -> np.ndarray:
  """Generates a small realistic 3D point cloud (floor + owner + pillar) for dry-run tests."""
  pts: list[np.ndarray] = []
  # Floor noise (should be filtered out by min_z=0.18)
  fx, fy = np.meshgrid(np.linspace(0.5, 2.0, 4), np.linspace(-0.8, 0.8, 4))
  pts.append(np.column_stack((fx.ravel(), fy.ravel(), np.full(fx.size, 0.02))))
  # Owner body/legs cluster (z = 0.25..1.35)
  ox, oy = owner_xy
  oz = np.linspace(0.25, 1.35, 12)
  pts.append(np.column_stack((np.full(oz.size, ox), np.full(oz.size, oy), oz)))
  pts.append(np.column_stack((np.full(6, ox + 0.04), np.full(6, oy + 0.05), np.linspace(0.3, 1.2, 6))))
  # Pillar obstacle cluster
  px, py = pillar_xy
  pz = np.linspace(0.22, 1.0, 10)
  pts.append(np.column_stack((np.full(pz.size, px), np.full(pz.size, py), pz)))
  return np.vstack(pts).astype(np.float32)


def _run_lidar_companion(
    args, engine: FaceVisionEngine, stop_requested: dict[str, bool]
) -> None:
  import cv2
  from PIL import Image

  follow_owner = args.follow_owner or '__any__'
  tracker = LidarOwnerAndObstacleTracker()
  cap = None
  video_client = None
  lidar_sub = None
  sport_client = None
  avoid_client = None
  sim_owner_rgb: np.ndarray | None = None

  if args.dry_run_lidar_sim:
    demo_path = os.path.join(WORKSPACE_DIR, 'faces', 'demo_sahib.jpg')
    if os.path.exists(demo_path):
      sim_owner_rgb = np.array(Image.open(demo_path).convert('RGB'))
    print(
        f'[lidar-sim] Offline 4D LiDAR companion dry-run '
        f'(owner={follow_owner}, side={args.follow_side})'
    )
  else:
    if args.source == 'webcam':
      cap = _open_webcam(args.cam_index)
    else:
      from unitree_sdk2py.core.channel import ChannelFactoryInitialize
      from unitree_sdk2py.go2.video.video_client import VideoClient

      ChannelFactoryInitialize(0, args.iface)
      video_client = VideoClient()
      video_client.SetTimeout(3.0)
      video_client.Init()
      lidar_sub = UnitreeLidarSubscriber(args.lidar_topic)
      lidar_sub.start()

    if not args.dry_run:
      from unitree_sdk2py.core.channel import ChannelFactoryInitialize
      from unitree_sdk2py.go2.sport.sport_client import SportClient

      if args.source != 'go2':
        ChannelFactoryInitialize(0, args.iface)
      sport_client = SportClient()
      sport_client.SetTimeout(5.0)
      sport_client.Init()
      sport_client.BalanceStand()
      if args.use_unitree_avoid:
        avoid_client = try_init_unitree_obstacles_avoid()

  t0 = time.monotonic()
  frame_i = 0
  last_twist = (0.0, 0.0, 0.0)
  try:
    while not stop_requested['flag']:
      if args.max_frames > 0 and frame_i >= args.max_frames:
        break
      now = time.monotonic() - t0 if not args.dry_run_lidar_sim else frame_i * 0.12

      if args.dry_run_lidar_sim:
        # Owner starts directly ahead (1.2, 0.0) for Face-ID lock, then moves right-side (0.3, -0.55)
        if frame_i < 2:
          owner_xy = (1.20, 0.0)
        elif frame_i < 7:
          s = (frame_i - 1) / 5.0
          owner_xy = (1.20 - 0.90 * s, -0.55 * s)
        else:
          owner_xy = (0.30, -0.55)
        pillar_xy = (0.50, 0.02)
        pts = _synthetic_lidar_cloud(owner_xy, pillar_xy)
        tracker.update_cloud(pts, now, robot_twist=last_twist)
        rgb = sim_owner_rgb if (frame_i == 0 and sim_owner_rgb is not None) else None
      else:
        if lidar_sub is not None:
          pts, pts_t = lidar_sub.get_latest()
          if pts is not None and pts_t > 0.0:
            tracker.update_cloud(pts, now, robot_twist=last_twist)
        rgb = None
        if cap is not None:
          ok, bgr = cap.read()
          if ok and bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        elif video_client is not None:
          code, data = video_client.GetImageSample()
          if code == 0 and data:
            bgr = cv2.imdecode(np.frombuffer(bytes(data), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
              rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

      if rgb is not None:
        res = engine.process_rgb(
            rgb,
            now_sec=now,
            auto_react=False,
            follow_owner=follow_owner,
            target_cx=FOLLOW_SIDE_CX.get(args.follow_side, 0.50),
            target_h=args.follow_target_h,
        )
        if res.owner_locked and not tracker.locked:
          locked = tracker.lock_owner_from_camera(
              res.owner_name, res.owner_cx_norm, res.owner_h_norm, now
          )
          print(
              f'[t={now:5.2f}s] FACE->LIDAR HANDOFF {res.owner_name} '
              f'(sim={res.owner_similarity:.2f}) -> locked={locked} xy={tracker.owner_xy}'
          )

      vx, vy, vyaw, label, near_m, avoiding = tracker.compute_companion_velocity(
          now, side=args.follow_side, avoid_obstacles=True
      )
      last_twist = (vx, vy, vyaw)
      print(
          f'[t={now:5.2f}s] locked={tracker.locked} ({tracker.owner_name or "-"}) '
          f'Move({vx:+.2f}, {vy:+.2f}, {vyaw:+.2f}) near={near_m:.2f}m avoid={avoiding} [{label}]'
      )

      if not args.dry_run and sport_client is not None:
        if vx == 0.0 and vy == 0.0 and vyaw == 0.0:
          sport_client.StopMove()
        elif avoid_client is not None:
          avoid_client.Move(vx, vy, vyaw)
        else:
          sport_client.Move(vx, vy, vyaw)

      frame_i += 1
      time.sleep(0.05 if not args.dry_run_lidar_sim else 0.01)
  finally:
    if avoid_client is not None:
      try:
        avoid_client.UseRemoteCommandFromApi(False)
      except Exception:
        pass
    if sport_client is not None:
      print('\n[lidar] Stopping safely (StopMove -> StandDown)...')
      try:
        sport_client.StopMove()
        time.sleep(0.2)
        sport_client.StandDown()
      except Exception as exc:
        print(f'[lidar] Cleanup warning: {exc}')
    if cap is not None:
      cap.release()


def main() -> None:
  import cv2

  parser = argparse.ArgumentParser(
      description='Run Unitree Go2 face-triggered reactions or 4D LiDAR companion safely.'
  )
  parser.add_argument('--source', default='webcam', choices=('webcam', 'go2'))
  parser.add_argument('--iface', default='eth0', help='Go2 network interface')
  parser.add_argument('--cam-index', type=int, default=0)
  parser.add_argument('--dry-run', action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument('--allow-high-risk-stunts', action='store_true', default=False)
  parser.add_argument(
      '--follow-owner',
      default='',
      help="Owner name to follow (or '__any__' for any enrolled face in faces/)",
  )
  parser.add_argument(
      '--follow-side', default='right', choices=('center', 'right', 'left')
  )
  parser.add_argument('--follow-target-h', type=float, default=0.24)
  parser.add_argument(
      '--lidar-companion',
      action='store_true',
      default=False,
      help='Face-ID unlock -> 360-deg Go2 4D LiDAR L1 companion + CBF/Unitree obstacle avoidance',
  )
  parser.add_argument('--lidar-topic', default='rt/utlidar/cloud')
  parser.add_argument(
      '--use-unitree-avoid', action=argparse.BooleanOptionalAction, default=True
  )
  parser.add_argument(
      '--dry-run-lidar-sim',
      action='store_true',
      default=False,
      help='Run offline synthetic 3D LiDAR + Face-ID handoff simulation',
  )
  parser.add_argument('--max-frames', type=int, default=0, help='0 = run until Ctrl+C')
  args = parser.parse_args()

  stop_requested = {'flag': False}

  def _handle_stop(signum, frame):
    del signum, frame
    stop_requested['flag'] = True

  for sig_name in ('SIGINT', 'SIGTERM'):
    sig = getattr(signal, sig_name, None)
    if sig is not None:
      signal.signal(sig, _handle_stop)

  engine = FaceVisionEngine(WORKSPACE_DIR)
  if not engine.ready:
    raise RuntimeError(engine.init_error or 'FaceVisionEngine not ready')
  people, photos = engine.reload_database()
  print(f'Loaded {people} enrolled people ({photos} photos) from faces/.')

  if args.lidar_companion:
    _run_lidar_companion(args, engine, stop_requested)
    return

  ctrl = Go2TrickController()
  ctrl.reset(0.0, HOME_Q)
  ctrl.set_mode('stand', 0.0)

  cap = None
  video_client = None
  sport_client = None
  if args.source == 'webcam':
    cap = _open_webcam(args.cam_index)
  else:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.video.video_client import VideoClient

    ChannelFactoryInitialize(0, args.iface)
    video_client = VideoClient()
    video_client.SetTimeout(3.0)
    video_client.Init()

  if not args.dry_run:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.go2.sport.sport_client import SportClient

    if args.source != 'go2':
      ChannelFactoryInitialize(0, args.iface)
    sport_client = SportClient()
    sport_client.SetTimeout(5.0)
    sport_client.Init()
    sport_client.BalanceStand()

  print(
      f'Face AI runner active (source={args.source}, dry_run={args.dry_run}, '
      f'follow_owner={args.follow_owner or "OFF"}, '
      f'allow_high_risk={args.allow_high_risk_stunts}). Ctrl+C to stop safely.'
  )
  frame_i = 0
  t0 = time.monotonic()
  last_owner_seen = -1e9
  target_cx = FOLLOW_SIDE_CX.get(args.follow_side, 0.50)
  try:
    while not stop_requested['flag']:
      if args.max_frames > 0 and frame_i >= args.max_frames:
        break
      if cap is not None:
        ok, bgr = cap.read()
        if not ok or bgr is None:
          time.sleep(0.02)
          continue
      else:
        code, data = video_client.GetImageSample()
        if code != 0 or not data:
          time.sleep(0.05)
          continue
        arr = np.frombuffer(bytes(data), dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
          continue

      rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
      now = time.monotonic() - t0
      if args.follow_owner:
        res = engine.process_rgb(
            rgb,
            now_sec=now,
            auto_react=False,
            follow_owner=args.follow_owner,
            target_cx=target_cx,
            target_h=args.follow_target_h,
        )
        if res.owner_locked:
          last_owner_seen = now
          svx, svy, svyaw = clamp_sport_velocity(
              res.follow_vx, res.follow_vy, res.follow_vyaw
          )
          print(
              f'[t={now:6.2f}s] OWNER LOCK {res.owner_name} '
              f'({res.owner_similarity:.2f}) -> Move({svx:.2f}, {svy:.2f}, {svyaw:.2f}) '
              f'ignored={res.strangers_ignored}'
          )
          if sport_client is not None:
            sport_client.Move(svx, svy, svyaw)
        else:
          if now - last_owner_seen > 0.50 and sport_client is not None:
            sport_client.StopMove()
          if res.strangers_ignored > 0:
            print(
                f'[t={now:6.2f}s] IGNORED {res.strangers_ignored} stranger(s) - STOPPED'
            )
      else:
        res = engine.process_rgb(rgb, now_sec=now, auto_react=True)
        if res.triggered_action:
          action = res.triggered_action
          if is_high_risk_mode(action) and not args.allow_high_risk_stunts:
            print(
                f'[SAFETY BLOCK] Face rule requested high-risk action {action!r} '
                f'for {res.recognized_name} -> falling back to safe wave.'
            )
            action = 'wave'
          print(
              f'[t={now:6.2f}s] Recognized {res.recognized_name} ({res.similarity:.2f}) '
              f'-> TRIGGER {action}'
          )
          ctrl.set_mode(action, sim_time=now)
          if sport_client is not None:
            _execute_sport_action(sport_client, action)
      frame_i += 1
      time.sleep(0.05)
  finally:
    if sport_client is not None:
      print('\n[sport] Stopping face runner safely (StopMove -> StandDown)...')
      try:
        sport_client.StopMove()
        time.sleep(0.2)
        sport_client.StandDown()
      except Exception as exc:
        print(f'[sport] Cleanup warning: {exc}')
    if cap is not None:
      cap.release()


if __name__ == '__main__':
  main()
