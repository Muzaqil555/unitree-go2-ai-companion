"""Simulation-side Studio plugin for Unitree Go2 with teleop, stunts, playground, cameras, and safety."""

import csv
import datetime
import math
import os
import random

from go2_controller import apply_safety_guardian
from go2_controller import cbf_avoid_obstacles_world
from go2_controller import compute_pd_torque
from go2_controller import Go2TrickController
from go2_controller import HOME_Q
from go2_controller import JOINT_NAMES
from go2_controller import quat_to_rpy
from go2_controller import wrap_angle
from real_safety import REAL_TORQUE_LIMIT_SAFE
from face_vision import FaceVisionEngine
from face_vision import WebcamGrabber
import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np
from PIL import Image

WORKSPACE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(os.path.dirname(WORKSPACE_DIR), 'go2_logs')
GO2_XML = os.path.join(WORKSPACE_DIR, 'unitree_go2', 'go2.xml')
BALL_HOME_QPOS = [2.4, 0.0, 0.11, 1.0, 0.0, 0.0, 0.0]

RUNWAY_PYLONS: tuple[tuple[float, tuple[float, float, float, float]], ...] = (
    (1.5, (0.98, 0.76, 0.05, 1.0)),
    (3.0, (0.16, 0.52, 0.96, 1.0)),
    (4.5, (0.18, 0.74, 0.38, 1.0)),
    (6.0, (0.98, 0.76, 0.05, 1.0)),
)

VALID_CAM_SOURCES: tuple[str, ...] = (
    'head_cam',
    'front_cam',
    'chase_cam',
    'top_cam',
)


def _draw_hud(rgba: np.ndarray, fall_protected: bool, warning: bool) -> None:
  """Draws a crisp green/amber operator HUD overlay onto a 320x200 RGBA frame."""
  h, w, _ = rgba.shape
  col = (
      np.array([255, 190, 40, 255], dtype=np.uint8)
      if fall_protected
      else (
          np.array([255, 75, 65, 255], dtype=np.uint8)
          if warning
          else np.array([70, 240, 130, 255], dtype=np.uint8)
      )
  )
  m, ln = 8, 16
  rgba[m : m + 2, m : m + ln] = col
  rgba[m : m + ln, m : m + 2] = col
  rgba[m : m + 2, w - m - ln : w - m] = col
  rgba[m : m + ln, w - m - 2 : w - m] = col
  rgba[h - m - 2 : h - m, m : m + ln] = col
  rgba[h - m - ln : h - m, m : m + 2] = col
  rgba[h - m - 2 : h - m, w - m - ln : w - m] = col
  rgba[h - m - ln : h - m, w - m - 2 : w - m] = col
  cx, cy = w // 2, h // 2
  rgba[cy - 1 : cy + 1, cx - 8 : cx - 2] = col
  rgba[cy - 1 : cy + 1, cx + 3 : cx + 9] = col
  rgba[cy - 8 : cy - 2, cx - 1 : cx + 1] = col
  rgba[cy + 3 : cy + 9, cx - 1 : cx + 1] = col
  rgba[14:22, 14:24] = col


class RandomHumanWalker:
  """Simulates natural, unpredictable human strolling with turns and pauses."""

  def __init__(
      self,
      x_bounds: tuple[float, float] = (-0.8, 4.8),
      y_bounds: tuple[float, float] = (-0.90, 0.90),
      min_speed: float = 0.22,
      max_speed: float = 0.34,
  ) -> None:
    self.x_bounds = x_bounds
    self.y_bounds = y_bounds
    self.min_speed = float(min_speed)
    self.max_speed = float(max_speed)
    self.rng = random.Random()
    self.x: float = 1.04
    self.y: float = 0.23
    self.heading: float = 0.0
    self.speed: float = 0.0
    self.target_x: float = 2.6
    self.target_y: float = 0.2
    self.target_speed: float = 0.28
    self.paused: bool = False
    self.pause_until: float = 0.0
    self.walk_dist: float = 0.0
    self.waypoints_reached: int = 0

  def _pick_waypoint(
      self,
      pylons: list[tuple[float, float, float]],
      avoid_xy: tuple[float, float] | None = None,
  ) -> None:
    for _ in range(40):
      tx = self.rng.uniform(self.x_bounds[0], self.x_bounds[1])
      ty = self.rng.uniform(self.y_bounds[0], self.y_bounds[1])
      if math.hypot(tx - self.x, ty - self.y) < 1.15:
        continue
      if any(math.hypot(tx - px, ty - py) < 0.72 + pr for px, py, pr in pylons):
        continue
      if avoid_xy is not None and math.hypot(tx - avoid_xy[0], ty - avoid_xy[1]) < 1.05:
        continue
      self.target_x = tx
      self.target_y = ty
      self.target_speed = self.rng.uniform(self.min_speed, self.max_speed)
      return
    self.target_x = 0.5 * (self.x_bounds[0] + self.x_bounds[1])
    self.target_y = 0.0
    self.target_speed = self.min_speed

  def reset(
      self,
      x0: float,
      y0: float,
      heading0: float,
      pylons: list[tuple[float, float, float]],
      seed: int | None = None,
  ) -> None:
    if seed is not None:
      self.rng.seed(seed)
    self.x = float(x0)
    self.y = float(y0)
    self.heading = float(heading0)
    self.speed = 0.0
    self.paused = False
    self.pause_until = 0.0
    self.walk_dist = 0.0
    self.waypoints_reached = 0
    self._pick_waypoint(pylons)

  def step(
      self,
      t: float,
      dt: float,
      pylons: list[tuple[float, float, float]],
      avoid_xy: tuple[float, float] | None = None,
  ) -> tuple[float, float, float, float, float, bool, float]:
    dt_e = max(1e-4, float(dt))
    if self.paused:
      self.speed = max(0.0, self.speed - 0.65 * dt_e)
      if t >= self.pause_until:
        self.paused = False
        self._pick_waypoint(pylons, avoid_xy=avoid_xy)
      vx = self.speed * math.cos(self.heading)
      vy = self.speed * math.sin(self.heading)
      return self.x, self.y, self.heading, vx, vy, True, self.walk_dist

    dx = self.target_x - self.x
    dy = self.target_y - self.y
    dist = math.hypot(dx, dy)
    if dist < 0.30:
      self.waypoints_reached += 1
      if self.rng.random() < 0.75:
        self.paused = True
        self.pause_until = float(t) + self.rng.uniform(1.8, 3.4)
        vx = self.speed * math.cos(self.heading)
        vy = self.speed * math.sin(self.heading)
        return self.x, self.y, self.heading, vx, vy, True, self.walk_dist
      self._pick_waypoint(pylons, avoid_xy=avoid_xy)
      dx = self.target_x - self.x
      dy = self.target_y - self.y

    if avoid_xy is not None:
      adx = self.x - avoid_xy[0]
      ady = self.y - avoid_xy[1]
      adist = math.hypot(adx, ady)
      if 1e-4 < adist < 0.95:
        push = 1.4 * (0.95 - adist)
        dx += push * adx / adist
        dy += push * ady / adist

    des_yaw = math.atan2(dy, dx)
    err = wrap_angle(des_yaw - self.heading)
    max_turn = 0.75 * dt_e
    self.heading = wrap_angle(self.heading + max(-max_turn, min(max_turn, 2.2 * err * dt_e)))

    turn_scale = 0.50 if abs(err) > 0.60 else 1.0
    des_spd = self.target_speed * turn_scale
    if des_spd > self.speed:
      self.speed = min(des_spd, self.speed + 0.45 * dt_e)
    else:
      self.speed = max(des_spd, self.speed - 0.55 * dt_e)

    vx = self.speed * math.cos(self.heading)
    vy = self.speed * math.sin(self.heading)
    nx = float(np.clip(self.x + vx * dt_e, self.x_bounds[0], self.x_bounds[1]))
    ny = float(np.clip(self.y + vy * dt_e, self.y_bounds[0], self.y_bounds[1]))
    self.walk_dist += math.hypot(nx - self.x, ny - self.y)
    self.x, self.y = nx, ny
    return self.x, self.y, self.heading, vx, vy, False, self.walk_dist


class SimPlugin(plugin.SimPlugin):
  """Loads Unitree Go2 with cameras, runway props, playground physics, and safety."""

  mode: str = 'companion_walk'
  vx: float = 0.45
  vy: float = 0.0
  vyaw: float = 0.0
  kp: float = 95.0
  kd: float = 1.2
  crouch_offset: float = 0.0
  step_height: float = 0.095
  gait_freq: float = 2.2
  gravity: float = 9.81
  cam_source: str = 'head_cam'
  hud_overlay: bool = True
  stream_camera: bool = True
  safe_mode: bool = True

  face_ai_enabled: bool = True
  face_input_source: str = 'head_cam'
  face_auto_react: bool = True
  face_threshold: float = 0.49
  face_cooldown_sec: float = 5.0
  board_person: str = ''
  gait_type: str = 'dog_natural'
  pose_roll_deg: float = 0.0
  pose_pitch_deg: float = 0.0
  pose_yaw_deg: float = 0.0
  pose_height_off: float = 0.0
  target_x: float = 2.0
  target_y: float = 0.0
  real_torque_cap: bool = False
  follow_owner_name: str = '__any__'
  follow_side: str = 'right'
  follow_target_h: float = 0.24
  board_walk_demo: bool = False
  avoid_obstacles: bool = True
  random_owner_walk: bool = True

  _needs_init: bool = True
  _reset_to_home: bool = False
  _backflip_requested: bool = False
  _jump_requested: bool = False
  _ws_start_time: float | None = None
  _ws_cycle_idx: int = -1
  _ws_flip_done: bool = False
  _push_pending: bool = False
  _push_end_time: float = -1.0
  _push_duration: float = 0.16
  _push_force: tuple[float, float] = (0.0, 0.0)
  _pending_ball_action: str | None = None

  _home_key_id: int = -1
  _qpos_adr: np.ndarray | None = None
  _dof_adr: np.ndarray | None = None
  _jnt_min: np.ndarray | None = None
  _jnt_max: np.ndarray | None = None
  _ctrl_min: np.ndarray | None = None
  _ctrl_max: np.ndarray | None = None
  _controller: Go2TrickController | None = None
  _active_trick: str = 'companion_walk'

  _face_engine: FaceVisionEngine | None = None
  _webcam: WebcamGrabber | None = None
  _last_raw_rgb: np.ndarray | None = None
  _face_status_msg: str = ''
  _last_face_trigger: str = ''
  _last_detected_count: int = 0
  _last_recognized_name: str = ''
  _last_similarity: float = 0.0

  _base_body_id: int = -1
  _floor_geom_id: int = -1
  _head_geom_id: int = -1
  _ball_body_id: int = -1
  _ball_qpos_adr: int = -1
  _ball_dof_adr: int = -1
  _beacon_mocap_id: int = -1
  _owner_board_mocap_id: int = -1
  _owner_avatar_mocap_id: int = -1
  _stranger_avatar_mocap_id: int = -1
  _companion_t0: float = -1.0
  _companion_verified_t: float = -1e9
  _companion_verified_name: str = ''
  _companion_session_locked: bool = False
  _owner_walker: RandomHumanWalker | None = None
  _stranger_walker: RandomHumanWalker | None = None
  _board_walk_t0: float = -1.0
  _pylon_geom_ids: set[int] | None = None
  _robot_body_ids: set[int] | None = None
  _obstacle_hits: int = 0
  _nearest_obstacle_m: float = 9.9
  _avoiding_obstacle: bool = False
  _follow_vx: float = 0.0
  _follow_vy: float = 0.0
  _follow_vyaw: float = 0.0
  _last_owner_seen_t: float = -1e9
  _owner_locked: bool = False
  _owner_name: str = ''
  _strangers_ignored: int = 0
  _foot_geom_ids: tuple[int, ...] = ()
  _foot_contacts: tuple[bool, bool, bool, bool] = (False, False, False, False)
  _foot_forces_n: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
  _joint_temps_c: list[float] | None = None
  _energy_wh: float = 0.0
  _power_watts: float = 0.0
  _target_dist_m: float = 0.0
  _recording: bool = False
  _record_rows: list[list[float | str]] | None = None
  _last_record_t: float = -1.0
  _last_log_path: str = ''
  _total_distance_m: float = 0.0
  _prev_xy: tuple[float, float] | None = None
  _min_head_z: float = 999.0
  _body_floor_hits: int = 0
  _joint_stop_slams: int = 0
  _min_joint_margin_deg: float = 999.0
  _peak_foot_force_n: float = 0.0
  _peak_g_load: float = 0.0
  _prev_vz: float = 0.0
  _has_prev_vz: bool = False
  _fall_protected: bool = False

  _renderer: mujoco.Renderer | None = None
  _cam_failed: bool = False
  _last_cam_time: float = -1.0

  def _ensure_controller(self, sim_time: float = 0.0) -> Go2TrickController:
    if self._controller is None:
      self._controller = Go2TrickController()
      self._controller.reset(sim_time=sim_time, q_init=HOME_Q)
      self._sync_controller(sim_time)
    return self._controller

  def _sync_controller(self, sim_time: float) -> None:
    if self._controller is None:
      return
    self._controller.step_height = self.step_height
    self._controller.gait_freq = self.gait_freq
    self._controller.gait_type = (
        self.gait_type
        if self.gait_type in ('dog_natural', 'trot', 'crawl', 'high_step')
        else 'dog_natural'
    )
    self._controller.pose_roll_deg = self.pose_roll_deg
    self._controller.pose_pitch_deg = self.pose_pitch_deg
    self._controller.pose_yaw_deg = self.pose_yaw_deg
    self._controller.pose_height_off = self.pose_height_off
    if self.mode == 'drive':
      self._controller.set_drive(self.vx, self.vy, self.vyaw, sim_time=sim_time)
    elif self.mode not in (
        'walk_salto', 'chase_ball', 'goto_target', 'follow_owner', 'companion_walk'
    ):
      self._controller.set_mode(self.mode, sim_time=sim_time)

  def _ensure_face_engine(self) -> FaceVisionEngine:
    if self._face_engine is None:
      self._face_engine = FaceVisionEngine(WORKSPACE_DIR)
      self._face_engine.set_thresholds(
          self.face_threshold, self.face_cooldown_sec
      )
      if self._face_engine.ready:
        people, photos = self._face_engine.reload_database()
        self._face_status_msg = f'{people} nefer ({photos} sekil) yuklendi'
      else:
        self._face_status_msg = self._face_engine.init_error
    return self._face_engine

  def _ensure_webcam_state(self) -> None:
    need_cam = self.face_ai_enabled and self.face_input_source == 'webcam'
    if need_cam:
      if self._webcam is None:
        self._webcam = WebcamGrabber(0)
      if not self._webcam.active:
        self._webcam.start()
    elif self._webcam is not None:
      self._webcam.stop()

  def _send_face_telemetry(self) -> None:
    engine = self._ensure_face_engine()
    self.handle.send_to_viewer(
        user_messages.FaceAiTelemetry(
            ready=engine.ready,
            webcam_active=bool(self._webcam is not None and self._webcam.active),
            input_source=self.face_input_source,
            detected_count=self._last_detected_count,
            recognized_name=self._last_recognized_name,
            similarity=self._last_similarity,
            last_trigger=self._last_face_trigger,
            status_msg=self._face_status_msg,
            enrolled_rules=engine.get_rules_snapshot(),
            unknown_action=engine.unknown_action,
            board_person=self.board_person,
            owner_locked=self._owner_locked,
            owner_name=self._owner_name,
            strangers_ignored=self._strangers_ignored,
            follow_vx=self._follow_vx,
            follow_vyaw=self._follow_vyaw,
            session_locked=self._companion_session_locked,
            session_owner=self._companion_verified_name,
        )
    )

  def _close_renderer(self) -> None:
    if self._renderer is not None:
      try:
        self._renderer.close()
      except Exception:
        pass
      self._renderer = None

  def _reset_health_counters(self, data: mujoco.MjData | None = None) -> None:
    self._min_head_z = (
        float(data.geom_xpos[self._head_geom_id][2])
        if data is not None and self._head_geom_id >= 0
        else 999.0
    )
    self._body_floor_hits = 0
    self._joint_stop_slams = 0
    self._min_joint_margin_deg = 999.0
    self._peak_foot_force_n = 0.0
    self._peak_g_load = 0.0
    self._prev_vz = float(data.qvel[2]) if data is not None else 0.0
    self._has_prev_vz = data is not None
    self._fall_protected = False
    self._joint_temps_c = [32.0] * 12
    self._energy_wh = 0.0
    self._power_watts = 0.0
    self._obstacle_hits = 0
    self._nearest_obstacle_m = 9.9
    self._avoiding_obstacle = False

  def build_spec(self) -> mujoco.MjSpec:
    """Loads go2.xml and adds cameras, runway props, lighting, and floor."""
    spec = mujoco.MjSpec.from_file(GO2_XML)
    spec.modelname = 'unitree_go2_scene'

    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    spec.visual.rgba.haze = [0.15, 0.25, 0.35, 1.0]
    spec.visual.global_.azimuth = -130.0
    spec.visual.global_.elevation = -20.0
    # Keep default camera framing centered on the robot, not the long runway.
    spec.stat.center = [0.0, 0.0, 0.28]
    spec.stat.extent = 1.25

    spec.add_texture(
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.3, 0.5, 0.7],
        rgb2=[0.0, 0.0, 0.0],
        width=512,
        height=3072,
    )
    spec.add_texture(
        name='groundplane',
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.2, 0.3, 0.4],
        rgb2=[0.1, 0.2, 0.3],
        markrgb=[0.8, 0.8, 0.8],
        width=300,
        height=300,
    )
    ground = spec.add_material(
        name='groundplane',
        texrepeat=[5.0, 5.0],
        texuniform=True,
        reflectance=0.2,
    )
    ground.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'groundplane'

    world = spec.worldbody
    world.add_light(
        pos=[0.0, 0.0, 2.5],
        dir=[0.0, 0.0, -1.0],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
    )
    world.add_geom(
        name='floor',
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        material='groundplane',
    )

    # Onboard nose camera (Robot POV) + tiny visual lens on base.
    base = spec.body('base')
    base.add_geom(
        name='front_cam_lens',
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.014, 0.0, 0.0],
        pos=[0.32, 0.0, 0.04],
        rgba=[0.05, 0.65, 0.95, 1.0],
        contype=0,
        conaffinity=0,
    )
    base.add_camera(
        name='head_cam',
        pos=[0.33, 0.0, 0.04],
        xyaxes=[0.0, -1.0, 0.0, -0.2079, 0.0, 0.9781],
        fovy=80.0,
    )

    # Tracking cameras around the robot.
    world.add_camera(
        name='chase_cam',
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
        targetbody='base',
        pos=[-1.35, -0.45, 0.65],
        xyaxes=[0.32, -0.95, 0.0, 0.34, 0.11, 0.93],
        fovy=52.0,
    )
    world.add_camera(
        name='front_cam',
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
        targetbody='base',
        pos=[1.25, -0.50, 0.48],
        xyaxes=[0.37, 0.93, 0.0, -0.25, 0.10, 0.96],
        fovy=52.0,
    )
    world.add_camera(
        name='side_cam',
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
        targetbody='base',
        pos=[0.0, -1.45, 0.45],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 0.18, 0.9836],
        fovy=48.0,
    )
    world.add_camera(
        name='top_cam',
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
        targetbody='base',
        pos=[0.0, 0.0, 2.0],
        xyaxes=[0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
        fovy=55.0,
    )

    # Interactive red ball + straight runway pylons ahead of Go2.
    ball = world.add_body(name='toy_ball', pos=BALL_HOME_QPOS[:3])
    ball.add_freejoint(name='toy_ball_free')
    ball.add_geom(
        name='toy_ball_geom',
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.10, 0.0, 0.0],
        mass=0.3,
        rgba=[0.92, 0.22, 0.18, 1.0],
        friction=[0.6, 0.005, 0.005],
    )
    for idx, (x_pos, rgba) in enumerate(RUNWAY_PYLONS):
      for side, y_pos in (('left', 1.20), ('right', -1.20)):
        world.add_geom(
            name=f'pylon_{idx}_{side}',
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.07, 0.14, 0.0],
            pos=[x_pos, y_pos, 0.14],
            rgba=list(rgba),
        )

    # Subtle engineering distance marker strips on floor (x = 1..5 m).
    for d_m in (1, 2, 3, 4, 5):
      world.add_geom(
          name=f'dist_strip_{d_m}m',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=[0.015, 0.65, 0.002],
          pos=[float(d_m), 0.0, 0.002],
          rgba=[0.25, 0.85, 0.95, 0.45],
          contype=0,
          conaffinity=0,
      )

    # Mocap glowing waypoint target beacon (hidden below floor when inactive).
    beacon = world.add_body(
        name='waypoint_beacon', pos=[2.0, 0.0, -5.0], mocap=True
    )
    beacon.add_geom(
        name='waypoint_beacon_ring',
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.22, 0.012, 0.0],
        rgba=[0.15, 0.95, 0.45, 0.72],
        contype=0,
        conaffinity=0,
    )

    # 3D stylized human Owner & Stranger avatars (mocap, non-colliding so Go2 never trips).
    owner_tex_src: str | None = None
    engine = self._ensure_face_engine()
    if self.board_person and self.board_person in engine.sample_paths:
      owner_tex_src = str(engine.sample_paths[self.board_person])
    elif (
        self.follow_owner_name
        and self.follow_owner_name != '__any__'
        and self.follow_owner_name in engine.sample_paths
    ):
      owner_tex_src = str(engine.sample_paths[self.follow_owner_name])
    elif engine.sample_paths:
      first_key = sorted(engine.sample_paths.keys())[0]
      owner_tex_src = str(engine.sample_paths[first_key])
    else:
      fallback_owner = os.path.join(WORKSPACE_DIR, 'faces', 'demo_sahib.jpg')
      if os.path.exists(fallback_owner):
        owner_tex_src = fallback_owner

    def _prep_portrait(src_path: str, out_name: str) -> str | None:
      try:
        out_path = os.path.join(WORKSPACE_DIR, 'models', out_name)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with Image.open(src_path) as im:
          im = im.convert('RGB')
          iw, ih = im.size
          side = min(iw, ih)
          left = (iw - side) // 2
          top = (ih - side) // 2
          im = im.crop((left, top, left + side, top + side)).resize((256, 256))
          im.save(out_path)
        return out_path
      except Exception:
        return None

    def _add_human_avatar(
        name: str,
        init_pos: list[float],
        jacket_rgba: list[float],
        ring_rgba: list[float],
        tex_file: str | None,
        tex_name: str,
    ) -> None:
      ab = world.add_body(name=name, pos=init_pos, mocap=True)
      # Glowing ground ring
      ab.add_geom(
          name=f'{name}_ring',
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          size=[0.30, 0.012, 0.0],
          pos=[0.0, 0.0, 0.012],
          rgba=ring_rgba,
          contype=0,
          conaffinity=0,
      )
      # Legs
      for side_lbl, ly in (('L', 0.095), ('R', -0.095)):
        ab.add_geom(
            name=f'{name}_leg_{side_lbl}',
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[0.055, 0.24, 0.0],
            pos=[0.0, ly, 0.29],
            rgba=[0.14, 0.16, 0.20, 1.0],
            contype=0,
            conaffinity=0,
        )
      # Torso jacket
      ab.add_geom(
          name=f'{name}_torso',
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=[0.105, 0.185, 0.24],
          pos=[0.0, 0.0, 0.78],
          rgba=jacket_rgba,
          contype=0,
          conaffinity=0,
      )
      # Arms
      for side_lbl, ay in (('L', 0.24), ('R', -0.24)):
        ab.add_geom(
            name=f'{name}_arm_{side_lbl}',
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=[0.044, 0.20, 0.0],
            pos=[0.0, ay, 0.76],
            rgba=jacket_rgba,
            contype=0,
            conaffinity=0,
        )
      # Head sphere
      ab.add_geom(
          name=f'{name}_head',
          type=mujoco.mjtGeom.mjGEOM_SPHERE,
          size=[0.125, 0.0, 0.0],
          pos=[0.0, 0.0, 1.15],
          rgba=[0.90, 0.76, 0.65, 1.0],
          contype=0,
          conaffinity=0,
      )
      # Front portrait plaque placed squarely in Go2's 75 deg head_cam FOV.
      if tex_file is not None:
        spec.add_texture(
            name=tex_name,
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=tex_file,
        )
        tmat = spec.add_material(name=f'{tex_name}_mat')
        tmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex_name
        ab.add_geom(
            name=f'{name}_portrait',
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[0.23, 0.23, 0.01],
            pos=[-0.125, 0.0, 0.78],
            xyaxes=[0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
            material=f'{tex_name}_mat',
            contype=0,
            conaffinity=0,
        )

    owner_tex_out = _prep_portrait(owner_tex_src, 'owner_avatar_tex.png') if owner_tex_src else None
    _add_human_avatar(
        'owner_avatar',
        [0.95, 0.38, 0.0],
        [0.14, 0.36, 0.68, 1.0],
        [0.15, 0.92, 0.45, 0.58],
        owner_tex_out,
        'owner_avatar_tex',
    )

    stranger_src = os.path.join(WORKSPACE_DIR, 'models', 'demo_yad.jpg')
    stranger_tex_out = _prep_portrait(stranger_src, 'stranger_avatar_tex.png') if os.path.exists(stranger_src) else None
    _add_human_avatar(
        'stranger_avatar',
        [2.35, -1.15, 0.0],
        [0.78, 0.24, 0.16, 1.0],
        [1.0, 0.45, 0.15, 0.52],
        stranger_tex_out,
        'stranger_avatar_tex',
    )

    # Optional 3D portrait board in front of head_cam for in-sim face recognition.
    if self.board_person:
      sample_path = engine.sample_paths.get(self.board_person)
      if sample_path is not None and sample_path.exists():
        tex_path = _prep_portrait(str(sample_path), 'board_texture.png')
        if tex_path is not None:
          try:
            spec.add_texture(
                name='face_board_tex',
                type=mujoco.mjtTexture.mjTEXTURE_2D,
                file=tex_path,
            )
            bmat = spec.add_material(name='face_board_mat')
            bmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'face_board_tex'
            obody = world.add_body(
                name='owner_board', pos=[1.05, 0.0, 0.36], mocap=True
            )
            obody.add_geom(
                name='face_board',
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                size=[0.24, 0.24, 0.01],
                pos=[0.0, 0.0, 0.0],
                xyaxes=[0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
                material='face_board_mat',
                contype=0,
                conaffinity=0,
            )
          except Exception:
            pass

    if spec.keys:
      spec.keys[0].qpos = list(spec.keys[0].qpos) + BALL_HOME_QPOS

    return spec

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    spec = self.build_spec()
    self.handle.set_model(spec, watch=[GO2_XML])
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    model = event.model
    data = event.data

    self._close_renderer()
    self._cam_failed = False
    self._last_cam_time = -1.0

    act_by_name = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i
        for i in range(int(model.nu))
    }
    act_ids = [act_by_name[name] for name in JOINT_NAMES]
    if act_ids != list(range(len(JOINT_NAMES))):
      raise RuntimeError('Unexpected Go2 actuator ordering in go2.xml')

    qpos_adr = np.empty(len(act_ids), dtype=np.int32)
    dof_adr = np.empty(len(act_ids), dtype=np.int32)
    jnt_min = np.empty(len(act_ids), dtype=np.float64)
    jnt_max = np.empty(len(act_ids), dtype=np.float64)
    ctrl_min = np.empty(len(act_ids), dtype=np.float64)
    ctrl_max = np.empty(len(act_ids), dtype=np.float64)

    for idx, act_i in enumerate(act_ids):
      jnt = int(model.actuator_trnid[act_i, 0])
      qpos_adr[idx] = int(model.jnt_qposadr[jnt])
      dof_adr[idx] = int(model.jnt_dofadr[jnt])
      jnt_min[idx], jnt_max[idx] = model.jnt_range[jnt]
      ctrl_min[idx], ctrl_max[idx] = model.actuator_ctrlrange[act_i]

    self._qpos_adr = qpos_adr
    self._dof_adr = dof_adr
    self._jnt_min = jnt_min
    self._jnt_max = jnt_max
    self._ctrl_min = ctrl_min
    self._ctrl_max = ctrl_max

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home')
    self._home_key_id = int(key_id)
    if key_id >= 0 and self._needs_init:
      mujoco.mj_resetDataKeyframe(model, data, key_id)
      mujoco.mj_forward(model, data)
      self._needs_init = False

    self._base_body_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'base')
    )
    self._floor_geom_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    )
    self._head_geom_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'front_cam_lens')
    )
    self._ball_body_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'toy_ball')
    )
    ball_jnt = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'toy_ball_free')
    )
    self._ball_qpos_adr = int(model.jnt_qposadr[ball_jnt]) if ball_jnt >= 0 else -1
    self._ball_dof_adr = int(model.jnt_dofadr[ball_jnt]) if ball_jnt >= 0 else -1
    beacon_bid = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'waypoint_beacon')
    )
    self._beacon_mocap_id = (
        int(model.body_mocapid[beacon_bid]) if beacon_bid >= 0 else -1
    )
    ob_bid = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'owner_board')
    )
    self._owner_board_mocap_id = (
        int(model.body_mocapid[ob_bid]) if ob_bid >= 0 else -1
    )
    oa_bid = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'owner_avatar')
    )
    self._owner_avatar_mocap_id = (
        int(model.body_mocapid[oa_bid]) if oa_bid >= 0 else -1
    )
    sa_bid = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'stranger_avatar')
    )
    self._stranger_avatar_mocap_id = (
        int(model.body_mocapid[sa_bid]) if sa_bid >= 0 else -1
    )
    self._companion_t0 = -1.0
    self._companion_verified_t = -1e9
    self._companion_verified_name = ''
    self._owner_walker = None
    self._stranger_walker = None
    self._board_walk_t0 = -1.0
    self._foot_geom_ids = tuple(
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
        for name in ('FL', 'FR', 'RL', 'RR')
    )
    self._pylon_geom_ids = {
        int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'pylon_{i}_{s}'))
        for i in range(len(RUNWAY_PYLONS))
        for s in ('left', 'right')
    }
    self._robot_body_ids = (
        set(range(1, self._ball_body_id))
        if self._ball_body_id > 1
        else set(range(1, int(model.nbody)))
    )
    self._total_distance_m = 0.0
    self._prev_xy = (float(data.qpos[0]), float(data.qpos[1]))
    self._push_pending = False
    self._push_end_time = -1.0
    self._pending_ball_action = None
    self._reset_health_counters(data)

    ctrl = self._ensure_controller(sim_time=float(data.time))
    ctrl.reset(sim_time=float(data.time), q_init=data.qpos[qpos_adr])
    if self.mode == 'backflip':
      ctrl.trigger_backflip(sim_time=float(data.time))
    elif self.mode == 'jump':
      ctrl.trigger_jump(sim_time=float(data.time))
    else:
      self._sync_controller(sim_time=float(data.time))

  @messages.handler
  def on_reset(self, event: messages.ResetEvent) -> None:
    self._last_cam_time = -1.0
    self._ws_start_time = None
    self._ws_cycle_idx = -1
    self._ws_flip_done = False
    self._push_pending = False
    self._push_end_time = -1.0
    self._pending_ball_action = None
    self._total_distance_m = 0.0
    self._prev_xy = None
    self._reset_health_counters()
    if event.key is None and self._home_key_id >= 0:
      self._reset_to_home = True
    else:
      self._ensure_controller(0.0).reset(sim_time=0.0, q_init=HOME_Q)
      if self.mode == 'backflip':
        self._backflip_requested = True
      elif self.mode == 'jump':
        self._jump_requested = True
      else:
        self._sync_controller(0.0)

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.handle.reload()

  def _flush_recording(self) -> None:
    if not self._record_rows:
      self._recording = False
      return
    try:
      os.makedirs(LOG_DIR, exist_ok=True)
      ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
      path = os.path.join(LOG_DIR, f'go2_log_{ts}.csv')
      header = [
          'sim_time', 'mode', 'pos_x', 'pos_y', 'base_z', 'vel_fwd',
          'roll_deg', 'pitch_deg', 'yaw_deg', 'max_torque', 'power_w',
          'battery_pct', 'fl_n', 'fr_n', 'rl_n', 'rr_n',
      ] + [f'tau_{n}' for n in JOINT_NAMES] + [f'temp_{n}' for n in JOINT_NAMES]
      with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(self._record_rows)
      self._last_log_path = path
    except Exception as exc:
      self._last_log_path = f'Xeta: {exc}'
    finally:
      self._recording = False

  @messages.handler
  def on_exit(self, event: messages.ExitEvent) -> None:
    del event
    if self._recording:
      self._flush_recording()
    self._close_renderer()
    if self._webcam is not None:
      self._webcam.stop()

  @messages.handler
  def on_recording(self, event: user_messages.RecordingEvent) -> None:
    act = event.action
    should_start = (
        act == 'start' or (act == 'toggle' and not self._recording)
    )
    if should_start:
      self._recording = True
      self._record_rows = []
      self._last_record_t = -1.0
    else:
      self._flush_recording()

  @messages.handler
  def on_waypoint(self, event: user_messages.WaypointEvent) -> None:
    self.target_x = float(event.x)
    self.target_y = float(event.y)
    if event.start_nav:
      self.mode = 'goto_target'
      self._ws_start_time = None
      if self._controller is not None:
        self._controller.yaw_ref = None
        self._controller.set_mode('goto_target', self._controller._last_time or 0.0)

  @messages.handler
  def on_enroll_face(self, event: user_messages.EnrollFaceEvent) -> None:
    engine = self._ensure_face_engine()
    if self._last_raw_rgb is None:
      self._face_status_msg = 'Kamera kadri hele yoxdur'
    else:
      _, self._face_status_msg = engine.enroll_from_rgb(
          event.name, self._last_raw_rgb
      )
    self._send_face_telemetry()

  @messages.handler
  def on_reload_faces(self, event: user_messages.ReloadFacesEvent) -> None:
    del event
    engine = self._ensure_face_engine()
    people, photos = engine.reload_database()
    self._face_status_msg = f'{people} nefer ({photos} sekil) yuklendi'
    self._send_face_telemetry()

  @messages.handler
  def on_set_face_rule(self, event: user_messages.SetFaceRuleEvent) -> None:
    engine = self._ensure_face_engine()
    engine.set_person_action(event.person, event.action)
    target = 'Namalum' if event.person == '__unknown__' else event.person
    self._face_status_msg = f'Qayda: {target} -> {event.action}'
    self._send_face_telemetry()

  @messages.handler
  def on_delete_face(self, event: user_messages.DeleteFaceEvent) -> None:
    engine = self._ensure_face_engine()
    _, self._face_status_msg = engine.delete_person(event.person)
    if self.board_person == event.person:
      self.board_person = ''
      self.handle.reload()
    self._send_face_telemetry()

  @messages.handler
  def on_set_board_person(self, event: user_messages.SetBoardPersonEvent) -> None:
    self.board_person = event.person
    self._face_status_msg = (
        f'3D lovhe: {event.person}' if event.person else '3D lovhe gizledildi'
    )
    self.handle.reload()

  @messages.handler
  def on_backflip(self, event: user_messages.BackflipEvent) -> None:
    del event
    self.mode = 'backflip'
    self._backflip_requested = True
    self._ws_start_time = None
    self._reset_health_counters()

  @messages.handler
  def on_jump(self, event: user_messages.JumpEvent) -> None:
    del event
    self.mode = 'jump'
    self._jump_requested = True
    self._ws_start_time = None
    self._reset_health_counters()

  @messages.handler
  def on_push(self, event: user_messages.PushEvent) -> None:
    self._push_force = (float(event.fx), float(event.fy))
    self._push_duration = max(0.05, float(event.duration))
    self._push_pending = True

  @messages.handler
  def on_ball_action(self, event: user_messages.BallActionEvent) -> None:
    self._pending_ball_action = event.action

  @messages.handler
  def on_reset_health(self, event: user_messages.ResetHealthEvent) -> None:
    del event
    self._reset_health_counters()

  @messages.handler
  def on_reset_companion_lock(
      self, event: user_messages.ResetCompanionLockEvent
  ) -> None:
    del event
    self._companion_session_locked = False
    self._companion_verified_name = ''
    self._companion_verified_t = -1e9
    self._send_face_telemetry()

  def _get_scene_obstacles(
      self, data: mujoco.MjData, include_ball: bool = True
  ) -> list[tuple[float, float, float]]:
    obs: list[tuple[float, float, float]] = [
        (float(x), float(y), 0.08)
        for x, _ in RUNWAY_PYLONS
        for y in (1.20, -1.20)
    ]
    if self._stranger_avatar_mocap_id >= 0:
      sp = data.mocap_pos[self._stranger_avatar_mocap_id]
      if float(sp[2]) > -1.0:
        obs.append((float(sp[0]), float(sp[1]), 0.24))
    if include_ball and self._ball_body_id >= 0:
      bp = data.xpos[self._ball_body_id]
      obs.append((float(bp[0]), float(bp[1]), 0.12))
    return obs

  @messages.handler
  def on_control(self, snapshot: user_messages.Go2Control) -> None:
    prev_mode = self.mode
    self.mode = snapshot.mode
    self.vx = snapshot.vx
    self.vy = snapshot.vy
    self.vyaw = snapshot.vyaw
    self.kp = snapshot.kp
    self.kd = snapshot.kd
    self.crouch_offset = snapshot.crouch_offset
    self.step_height = snapshot.step_height
    self.gait_freq = snapshot.gait_freq
    self.gravity = snapshot.gravity
    self.cam_source = (
        snapshot.cam_source
        if snapshot.cam_source in VALID_CAM_SOURCES
        else 'head_cam'
    )
    self.hud_overlay = snapshot.hud_overlay
    self.stream_camera = snapshot.stream_camera
    self.safe_mode = snapshot.safe_mode
    self.face_ai_enabled = snapshot.face_ai_enabled
    self.face_input_source = (
        snapshot.face_input_source
        if snapshot.face_input_source in ('head_cam', 'webcam')
        else 'head_cam'
    )
    self.face_auto_react = snapshot.face_auto_react
    self.face_threshold = snapshot.face_threshold
    self.face_cooldown_sec = snapshot.face_cooldown_sec
    self.gait_type = (
        snapshot.gait_type
        if snapshot.gait_type in ('dog_natural', 'trot', 'crawl', 'high_step')
        else 'dog_natural'
    )
    self.pose_roll_deg = snapshot.pose_roll_deg
    self.pose_pitch_deg = snapshot.pose_pitch_deg
    self.pose_yaw_deg = snapshot.pose_yaw_deg
    self.pose_height_off = snapshot.pose_height_off
    self.target_x = snapshot.target_x
    self.target_y = snapshot.target_y
    self.real_torque_cap = snapshot.real_torque_cap
    prev_owner_sel = self.follow_owner_name
    self.follow_owner_name = snapshot.follow_owner_name or '__any__'
    self.avoid_obstacles = snapshot.avoid_obstacles
    self.random_owner_walk = snapshot.random_owner_walk
    if self.follow_owner_name != prev_owner_sel:
      self._companion_session_locked = False
      self._companion_verified_name = ''
      self._companion_verified_t = -1e9
    self.follow_side = (
        snapshot.follow_side
        if snapshot.follow_side in ('center', 'right', 'left')
        else 'center'
    )
    self.follow_target_h = float(np.clip(snapshot.follow_target_h, 0.14, 0.38))
    if snapshot.board_walk_demo != self.board_walk_demo:
      self._board_walk_t0 = -1.0
    self.board_walk_demo = snapshot.board_walk_demo
    if self.mode != prev_mode and self.mode in ('follow_owner', 'companion_walk'):
      self._owner_locked = False
      self._follow_vx = 0.0
      self._follow_vy = 0.0
      self._follow_vyaw = 0.0
      self._last_owner_seen_t = -1e9
      self._companion_t0 = -1.0
      self._companion_session_locked = False
      self._companion_verified_t = -1e9
      self._companion_verified_name = ''
    if self._face_engine is not None:
      self._face_engine.set_thresholds(
          self.face_threshold, self.face_cooldown_sec
      )
    self._ensure_webcam_state()
    if self.mode != prev_mode:
      self._ws_start_time = None
      self._ws_cycle_idx = -1
      self._ws_flip_done = False
    if self._controller is not None:
      self._sync_controller(sim_time=self._controller._last_time or 0.0)

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    model = event.model
    data = event.data
    model.opt.gravity[2] = -float(np.clip(self.gravity, 1.0, 20.0))

    if self._reset_to_home and self._home_key_id >= 0:
      self._reset_to_home = False
      mujoco.mj_resetDataKeyframe(model, data, self._home_key_id)
      mujoco.mj_forward(model, data)
      self._total_distance_m = 0.0
      self._prev_xy = (float(data.qpos[0]), float(data.qpos[1]))
      self._reset_health_counters(data)
      self._ensure_controller(float(data.time)).reset(
          sim_time=float(data.time), q_init=HOME_Q
      )
      if self.mode == 'backflip':
        self._backflip_requested = True
      elif self.mode == 'jump':
        self._jump_requested = True

    if self._qpos_adr is None:
      return

    if self._pending_ball_action is not None and self._ball_qpos_adr >= 0:
      action = self._pending_ball_action
      self._pending_ball_action = None
      _, _, yaw = quat_to_rpy(data.qpos[3:7])
      bx, by = float(data.qpos[0]), float(data.qpos[1])
      cx, sy = math.cos(yaw), math.sin(yaw)
      qa = self._ball_qpos_adr
      da = self._ball_dof_adr
      if action == 'throw_at_robot':
        data.qpos[qa : qa + 7] = [bx + 1.8 * cx, by + 1.8 * sy, 0.38, 1, 0, 0, 0]
        data.qvel[da : da + 6] = [-3.2 * cx, -3.2 * sy, 1.1, 0, 0, 0]
      else:
        data.qpos[qa : qa + 7] = [bx + 0.70 * cx, by + 0.70 * sy, 0.12, 1, 0, 0, 0]
        data.qvel[da : da + 6] = 0.0
      mujoco.mj_forward(model, data)

    if self._base_body_id >= 0:
      if self._push_pending:
        self._push_pending = False
        self._push_end_time = float(data.time) + self._push_duration
      if float(data.time) < self._push_end_time:
        data.xfrc_applied[self._base_body_id, :3] = [
            self._push_force[0],
            self._push_force[1],
            0.0,
        ]
      else:
        data.xfrc_applied[self._base_body_id, :] = 0.0

    if self._beacon_mocap_id >= 0:
      bz = 0.015 if self.mode == 'goto_target' else -5.0
      data.mocap_pos[self._beacon_mocap_id] = [self.target_x, self.target_y, bz]

    if self._owner_board_mocap_id >= 0:
      if self.board_walk_demo:
        if self._board_walk_t0 < 0.0 or float(data.time) < self._board_walk_t0:
          self._board_walk_t0 = float(data.time)
        tw = float(data.time) - self._board_walk_t0
        bx = 1.25 + (0.14 * tw) % 3.6
        by = 0.55 * math.sin(0.40 * tw)
        rx, ry = float(data.qpos[0]), float(data.qpos[1])
        yaw_face = math.atan2(ry - by, rx - bx) + math.pi
        data.mocap_pos[self._owner_board_mocap_id] = [bx, by, 0.36]
        data.mocap_quat[self._owner_board_mocap_id] = [
            math.cos(0.5 * yaw_face), 0.0, 0.0, math.sin(0.5 * yaw_face)
        ]
      else:
        data.mocap_pos[self._owner_board_mocap_id] = [1.05, 0.0, 0.36]
        data.mocap_quat[self._owner_board_mocap_id] = [1.0, 0.0, 0.0, 0.0]

    owner_xy = (0.95, 0.38)
    owner_heading = 0.0
    owner_paused = False
    owner_vel = (0.0, 0.0)
    if self._owner_avatar_mocap_id >= 0:
      if self.mode == 'companion_walk':
        t_cur = float(data.time)
        dt_sim = float(model.opt.timestep)
        pylons_list = [
            (float(x), float(y), 0.08)
            for x, _ in RUNWAY_PYLONS
            for y in (1.20, -1.20)
        ]
        if self._companion_t0 < 0.0 or t_cur < self._companion_t0:
          self._companion_t0 = t_cur
          ang0 = math.pi - 0.35
          ox0 = 2.40 + 1.45 * math.cos(ang0)
          oy0 = 0.68 * math.sin(ang0)
          self._owner_walker = RandomHumanWalker(
              x_bounds=(-0.8, 4.8), y_bounds=(-0.90, 0.90), min_speed=0.22, max_speed=0.34
          )
          self._owner_walker.reset(ox0, oy0, 0.0, pylons_list)
          self._stranger_walker = RandomHumanWalker(
              x_bounds=(0.4, 4.6), y_bounds=(-1.65, -0.85), min_speed=0.20, max_speed=0.32
          )
          self._stranger_walker.reset(2.35, -1.35, math.pi, pylons_list)
        tc = t_cur - self._companion_t0
        rx, ry = float(data.qpos[0]), float(data.qpos[1])
        if self.random_owner_walk and self._owner_walker is not None:
          if tc < 2.2:
            owner_paused = True
            ox, oy = self._owner_walker.x, self._owner_walker.y
            owner_heading = self._owner_walker.heading
            owner_xy = (ox, oy)
            owner_vel = (0.0, 0.0)
            yaw_greet = math.atan2(ry - oy, rx - ox) + math.pi
            yaw_walk = owner_heading + math.pi
            if tc < 1.4:
              yaw_avatar = yaw_greet
            else:
              s = (tc - 1.4) / 0.8
              e = s * s * (3.0 - 2.0 * s)
              yaw_avatar = yaw_greet + e * wrap_angle(yaw_walk - yaw_greet)
            z_bob = 0.0
          else:
            ox, oy, owner_heading, vx_o, vy_o, owner_paused, wdist = self._owner_walker.step(
                tc, dt_sim, pylons_list
            )
            owner_xy = (ox, oy)
            owner_vel = (0.0, 0.0) if owner_paused else (vx_o, vy_o)
            yaw_avatar = owner_heading + math.pi
            z_bob = 0.0 if owner_paused else 0.025 * abs(math.sin(6.5 * wdist))
        else:
          omega = 0.17
          if tc < 2.2:
            walk_t = 0.0
            owner_paused = True
            ang = math.pi - 0.35
            ox = 2.40 + 1.45 * math.cos(ang)
            oy = 0.00 + 0.68 * math.sin(ang)
            vx_o = 1.45 * omega * math.sin(ang)
            vy_o = -0.68 * omega * math.cos(ang)
            owner_heading = math.atan2(vy_o, vx_o)
            owner_xy = (ox, oy)
            owner_vel = (0.0, 0.0)
            yaw_greet = math.atan2(ry - oy, rx - ox) + math.pi
            yaw_walk = owner_heading + math.pi
            if tc < 1.4:
              yaw_avatar = yaw_greet
            else:
              s = (tc - 1.4) / 0.8
              e = s * s * (3.0 - 2.0 * s)
              yaw_avatar = yaw_greet + e * wrap_angle(yaw_walk - yaw_greet)
            z_bob = 0.0
          else:
            t_move = tc - 2.2
            cycle = 10.5
            k = int(t_move // cycle)
            r = t_move % cycle
            walk_t = k * 8.0 + min(r, 8.0)
            owner_paused = r >= 8.0
            ang = (math.pi - 0.35) - omega * walk_t
            ox = 2.40 + 1.45 * math.cos(ang)
            oy = 0.00 + 0.68 * math.sin(ang)
            vx_o = 1.45 * omega * math.sin(ang)
            vy_o = -0.68 * omega * math.cos(ang)
            owner_heading = math.atan2(vy_o, vx_o)
            owner_xy = (ox, oy)
            owner_vel = (0.0, 0.0) if owner_paused else (vx_o, vy_o)
            yaw_avatar = owner_heading + math.pi
            z_bob = 0.0 if owner_paused else 0.025 * abs(math.sin(5.2 * walk_t))
        data.mocap_pos[self._owner_avatar_mocap_id] = [ox, oy, z_bob]
        data.mocap_quat[self._owner_avatar_mocap_id] = [
            math.cos(0.5 * yaw_avatar), 0.0, 0.0, math.sin(0.5 * yaw_avatar)
        ]
      else:
        data.mocap_pos[self._owner_avatar_mocap_id] = [0.95, 0.38, -10.0]

    if self._stranger_avatar_mocap_id >= 0:
      if self.mode == 'companion_walk':
        t_cur = float(data.time)
        if self.random_owner_walk and self._stranger_walker is not None:
          pylons_list = [
              (float(x), float(y), 0.08)
              for x, _ in RUNWAY_PYLONS
              for y in (1.20, -1.20)
          ]
          sx, sy, sh_s, _, _, sp_s, sdist = self._stranger_walker.step(
              t_cur, float(model.opt.timestep), pylons_list, avoid_xy=owner_xy
          )
          syaw = sh_s + math.pi
          sbob = 0.0 if sp_s else 0.02 * abs(math.sin(6.5 * sdist))
        else:
          sx = 2.15 + 1.25 * math.sin(0.22 * t_cur)
          sy = -1.45 + 0.20 * math.cos(0.30 * t_cur)
          svx = 1.25 * 0.22 * math.cos(0.22 * t_cur)
          svy = -0.20 * 0.30 * math.sin(0.30 * t_cur)
          syaw = math.atan2(svy, svx) + math.pi
          sbob = 0.02 * abs(math.sin(4.4 * t_cur))
        data.mocap_pos[self._stranger_avatar_mocap_id] = [sx, sy, sbob]
        data.mocap_quat[self._stranger_avatar_mocap_id] = [
            math.cos(0.5 * syaw), 0.0, 0.0, math.sin(0.5 * syaw)
        ]
      else:
        data.mocap_pos[self._stranger_avatar_mocap_id] = [2.35, -1.45, -10.0]

    ctrl = self._ensure_controller(float(data.time))
    if self._backflip_requested:
      self._backflip_requested = False
      self._reset_health_counters(data)
      ctrl.trigger_backflip(sim_time=float(data.time))
    if self._jump_requested:
      self._jump_requested = False
      self._reset_health_counters(data)
      ctrl.trigger_jump(sim_time=float(data.time))

    q_cur = data.qpos[self._qpos_adr]
    qd_cur = data.qvel[self._dof_adr]

    if self.mode == 'jump':
      tau_raw, active_trick = ctrl.compute_jump_torque(
          sim_time=float(data.time),
          q_cur=q_cur,
          qd_cur=qd_cur,
          ctrl_min=self._ctrl_min,
          ctrl_max=self._ctrl_max,
      )
      tau_safe, fall_prot = apply_safety_guardian(
          tau_raw,
          q_cur,
          qd_cur,
          data.qpos[3:7],
          self._ctrl_min,
          self._ctrl_max,
          allow_flip=False,
          safe_mode=False,
      )
      self._active_trick = active_trick
      self._fall_protected = fall_prot
      data.ctrl[:] = tau_safe
      return

    if self.mode == 'backflip':
      tau_raw, active_trick = ctrl.compute_backflip_torque(
          sim_time=float(data.time),
          dt=float(model.opt.timestep),
          q_cur=q_cur,
          qd_cur=qd_cur,
          base_angvel=data.qvel[3:6],
          ctrl_min=self._ctrl_min,
          ctrl_max=self._ctrl_max,
      )
      tau_safe, fall_prot = apply_safety_guardian(
          tau_raw,
          q_cur,
          qd_cur,
          data.qpos[3:7],
          self._ctrl_min,
          self._ctrl_max,
          allow_flip=True,
          safe_mode=self.safe_mode,
      )
      self._active_trick = active_trick
      self._fall_protected = fall_prot
      data.ctrl[:] = tau_safe
      return

    if self.mode == 'walk_salto':
      t_now = float(data.time)
      if self._ws_start_time is None:
        self._ws_start_time = t_now
        self._ws_cycle_idx = -1
        self._ws_flip_done = False
      elapsed = max(0.0, t_now - self._ws_start_time)
      cycle_idx = int(elapsed // 4.6)
      cycle_t = elapsed % 4.6
      if cycle_idx != self._ws_cycle_idx:
        self._ws_cycle_idx = cycle_idx
        self._ws_flip_done = False
        ctrl.yaw_ref = None
      if cycle_t >= 2.0:
        if not self._ws_flip_done:
          self._ws_flip_done = True
          ctrl.trigger_backflip(sim_time=t_now)
        tau_raw, active_trick = ctrl.compute_backflip_torque(
            sim_time=t_now,
            dt=float(model.opt.timestep),
            q_cur=q_cur,
            qd_cur=qd_cur,
            base_angvel=data.qvel[3:6],
            ctrl_min=self._ctrl_min,
            ctrl_max=self._ctrl_max,
        )
        tau_safe, fall_prot = apply_safety_guardian(
            tau_raw,
            q_cur,
            qd_cur,
            data.qpos[3:7],
            self._ctrl_min,
            self._ctrl_max,
            allow_flip=True,
            safe_mode=self.safe_mode,
        )
        self._active_trick = f'walk_salto:{active_trick}'
        self._fall_protected = fall_prot
        data.ctrl[:] = tau_safe
        return
      ctrl.step_height = self.step_height
      ctrl.gait_freq = self.gait_freq
      ctrl.set_drive(0.45, 0.0, 0.0, sim_time=t_now)
      q_des, _ = ctrl.step(
          sim_time=t_now,
          dt=float(model.opt.timestep),
          crouch_offset=self.crouch_offset,
          base_quat=data.qpos[3:7],
          base_angvel=data.qvel[3:6],
      )
      self._active_trick = 'walk_salto:walk'
      tau_raw = compute_pd_torque(
          q_des=q_des,
          q_cur=q_cur,
          qd_cur=qd_cur,
          kp=self.kp,
          kd=self.kd,
          ctrl_min=self._ctrl_min,
          ctrl_max=self._ctrl_max,
      )
      tau_safe, fall_prot = apply_safety_guardian(
          tau_raw,
          q_cur,
          qd_cur,
          data.qpos[3:7],
          self._ctrl_min,
          self._ctrl_max,
          allow_flip=False,
          safe_mode=self.safe_mode,
      )
      self._fall_protected = fall_prot
      data.ctrl[:] = tau_safe
      return

    if self.mode == 'companion_walk' and self._base_body_id >= 0:
      t_now = float(data.time)
      ctrl.step_height = self.step_height
      ctrl.gait_freq = self.gait_freq
      ctrl.gait_type = self.gait_type
      engine = self._ensure_face_engine()
      still_enrolled = bool(
          self._companion_verified_name
          and self._companion_verified_name in engine.embeddings
      )
      matches_sel = (
          self.follow_owner_name == '__any__'
          or self._companion_verified_name == self.follow_owner_name
      )
      rx, ry = float(data.qpos[0]), float(data.qpos[1])
      sep_now = math.hypot(owner_xy[0] - rx, owner_xy[1] - ry)
      if sep_now > 3.2:
        self._companion_session_locked = False
      session_ok = self._companion_session_locked and still_enrolled and matches_sel
      if session_ok:
        obs = self._get_scene_obstacles(data, include_ball=True)
        q_des, active_trick, _, near_m, avoiding = ctrl.step_companion_walk(
            sim_time=t_now,
            dt=float(model.opt.timestep),
            crouch_offset=self.crouch_offset,
            base_pos=data.xpos[self._base_body_id],
            base_quat=data.qpos[3:7],
            base_angvel=data.qvel[3:6],
            owner_xy=owner_xy,
            owner_heading=owner_heading,
            owner_paused=owner_paused,
            side=self.follow_side,
            obstacles=obs,
            avoid_obstacles=self.avoid_obstacles,
            owner_vel=owner_vel,
        )
        self._nearest_obstacle_m = near_m
        self._avoiding_obstacle = avoiding
        self._active_trick = f'{self._companion_verified_name}: {active_trick}'
      else:
        self._avoiding_obstacle = False
        ctrl.set_drive(0.0, 0.0, 0.0, sim_time=t_now)
        q_des, _ = ctrl.step(
            sim_time=t_now,
            dt=float(model.opt.timestep),
            crouch_offset=self.crouch_offset,
            base_quat=data.qpos[3:7],
            base_angvel=data.qvel[3:6],
        )
        self._active_trick = 'sahib tesdiqi gozlenir'
      tau_raw = compute_pd_torque(
          q_des=q_des,
          q_cur=q_cur,
          qd_cur=qd_cur,
          kp=self.kp,
          kd=self.kd,
          ctrl_min=self._ctrl_min,
          ctrl_max=self._ctrl_max,
      )
      tau_safe, fall_prot = apply_safety_guardian(
          tau_raw,
          q_cur,
          qd_cur,
          data.qpos[3:7],
          self._ctrl_min,
          self._ctrl_max,
          allow_flip=False,
          safe_mode=self.safe_mode,
      )
      if self.real_torque_cap:
        tau_safe = np.clip(
            tau_safe, -REAL_TORQUE_LIMIT_SAFE, REAL_TORQUE_LIMIT_SAFE
        )
      self._fall_protected = fall_prot
      data.ctrl[:] = tau_safe
      return

    if self.mode == 'follow_owner':
      t_now = float(data.time)
      ctrl.step_height = self.step_height
      ctrl.gait_freq = self.gait_freq
      ctrl.gait_type = self.gait_type
      owner_fresh = (
          self._owner_locked and (t_now - self._last_owner_seen_t) <= 0.60
      )
      if owner_fresh:
        vx_c, vy_c, vyaw_c = self._follow_vx, self._follow_vy, self._follow_vyaw
        self._avoiding_obstacle = False
        if self.avoid_obstacles:
          rx, ry = float(data.qpos[0]), float(data.qpos[1])
          _, _, ryaw = quat_to_rpy(data.qpos[3:7])
          cy, sy = math.cos(ryaw), math.sin(ryaw)
          vx_w = cy * vx_c - sy * vy_c
          vy_w = sy * vx_c + cy * vy_c
          vx_w, vy_w, near_m, avoiding = cbf_avoid_obstacles_world(
              rx, ry, vx_w, vy_w, self._get_scene_obstacles(data, include_ball=True)
          )
          self._nearest_obstacle_m = near_m
          self._avoiding_obstacle = avoiding
          vx_c = float(np.clip(cy * vx_w + sy * vy_w, -0.25, 0.46))
          vy_c = float(np.clip(-sy * vx_w + cy * vy_w, -0.26, 0.26))
        ctrl.set_drive(vx_c, vy_c, vyaw_c, sim_time=t_now)
        self._active_trick = (
            f'manie yan ({self._nearest_obstacle_m:.2f}m)'
            if self._avoiding_obstacle
            else f'izleyir: {self._owner_name}'
        )
      else:
        self._avoiding_obstacle = False
        ctrl.set_drive(0.0, 0.0, 0.0, sim_time=t_now)
        self._active_trick = (
            f'yad redd ({self._strangers_ignored})'
            if self._strangers_ignored > 0
            else 'sahib gozlenir'
        )
      q_des, _ = ctrl.step(
          sim_time=t_now,
          dt=float(model.opt.timestep),
          crouch_offset=self.crouch_offset,
          base_quat=data.qpos[3:7],
          base_angvel=data.qvel[3:6],
      )
      tau_raw = compute_pd_torque(
          q_des=q_des,
          q_cur=q_cur,
          qd_cur=qd_cur,
          kp=self.kp,
          kd=self.kd,
          ctrl_min=self._ctrl_min,
          ctrl_max=self._ctrl_max,
      )
      tau_safe, fall_prot = apply_safety_guardian(
          tau_raw,
          q_cur,
          qd_cur,
          data.qpos[3:7],
          self._ctrl_min,
          self._ctrl_max,
          allow_flip=False,
          safe_mode=self.safe_mode,
      )
      if self.real_torque_cap:
        tau_safe = np.clip(
            tau_safe, -REAL_TORQUE_LIMIT_SAFE, REAL_TORQUE_LIMIT_SAFE
        )
      self._fall_protected = fall_prot
      data.ctrl[:] = tau_safe
      return

    if self.mode == 'goto_target' and self._base_body_id >= 0:
      ctrl.step_height = self.step_height
      ctrl.gait_freq = self.gait_freq
      ctrl.gait_type = self.gait_type
      obs = self._get_scene_obstacles(data, include_ball=True)
      q_des, active_trick, dist_m, near_m, avoiding = ctrl.step_goto_target(
          sim_time=float(data.time),
          dt=float(model.opt.timestep),
          crouch_offset=self.crouch_offset,
          base_pos=data.xpos[self._base_body_id],
          base_quat=data.qpos[3:7],
          base_angvel=data.qvel[3:6],
          target_xy=(self.target_x, self.target_y),
          obstacles=obs,
          avoid_obstacles=self.avoid_obstacles,
      )
      self._nearest_obstacle_m = near_m
      self._avoiding_obstacle = avoiding
      self._target_dist_m = dist_m
      self._active_trick = active_trick
      tau_raw = compute_pd_torque(
          q_des=q_des,
          q_cur=q_cur,
          qd_cur=qd_cur,
          kp=self.kp,
          kd=self.kd,
          ctrl_min=self._ctrl_min,
          ctrl_max=self._ctrl_max,
      )
      tau_safe, fall_prot = apply_safety_guardian(
          tau_raw,
          q_cur,
          qd_cur,
          data.qpos[3:7],
          self._ctrl_min,
          self._ctrl_max,
          allow_flip=False,
          safe_mode=self.safe_mode,
      )
      if self.real_torque_cap:
        tau_safe = np.clip(
            tau_safe, -REAL_TORQUE_LIMIT_SAFE, REAL_TORQUE_LIMIT_SAFE
        )
      self._fall_protected = fall_prot
      data.ctrl[:] = tau_safe
      return

    if self.mode == 'chase_ball' and self._ball_body_id >= 0 and self._base_body_id >= 0:
      ctrl.step_height = self.step_height
      ctrl.gait_freq = self.gait_freq
      q_des, active_trick = ctrl.step_chase_ball(
          sim_time=float(data.time),
          dt=float(model.opt.timestep),
          crouch_offset=self.crouch_offset,
          base_pos=data.xpos[self._base_body_id],
          base_quat=data.qpos[3:7],
          base_angvel=data.qvel[3:6],
          ball_pos=data.xpos[self._ball_body_id],
      )
      self._active_trick = active_trick
      tau_raw = compute_pd_torque(
          q_des=q_des,
          q_cur=q_cur,
          qd_cur=qd_cur,
          kp=self.kp,
          kd=self.kd,
          ctrl_min=self._ctrl_min,
          ctrl_max=self._ctrl_max,
      )
      tau_safe, fall_prot = apply_safety_guardian(
          tau_raw,
          q_cur,
          qd_cur,
          data.qpos[3:7],
          self._ctrl_min,
          self._ctrl_max,
          allow_flip=False,
          safe_mode=self.safe_mode,
      )
      self._fall_protected = fall_prot
      data.ctrl[:] = tau_safe
      return

    self._sync_controller(sim_time=float(data.time))
    q_des, active_trick = ctrl.step(
        sim_time=float(data.time),
        dt=float(model.opt.timestep),
        crouch_offset=self.crouch_offset,
        base_quat=data.qpos[3:7],
        base_angvel=data.qvel[3:6],
    )
    self._active_trick = active_trick
    if q_des is None:
      self._fall_protected = False
      data.ctrl[:] = 0.0
      return

    tau_raw = compute_pd_torque(
        q_des=q_des,
        q_cur=q_cur,
        qd_cur=qd_cur,
        kp=self.kp,
        kd=self.kd,
        ctrl_min=self._ctrl_min,
        ctrl_max=self._ctrl_max,
    )
    tau_safe, fall_prot = apply_safety_guardian(
        tau_raw,
        q_cur,
        qd_cur,
        data.qpos[3:7],
        self._ctrl_min,
        self._ctrl_max,
        allow_flip=False,
        safe_mode=self.safe_mode,
    )
    if self.real_torque_cap:
      tau_safe = np.clip(
          tau_safe, -REAL_TORQUE_LIMIT_SAFE, REAL_TORQUE_LIMIT_SAFE
      )
    self._fall_protected = fall_prot
    data.ctrl[:] = tau_safe

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    model = event.model
    data = event.data
    max_torque = float(np.abs(data.ctrl).max()) if model.nu else 0.0
    roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
    vx_world, vy_world = float(data.qvel[0]), float(data.qvel[1])
    vel_fwd = vx_world * math.cos(yaw) + vy_world * math.sin(yaw)

    vz = float(data.qvel[2])
    dt = float(model.opt.timestep)
    if self._has_prev_vz and float(data.time) > dt and dt > 0.0:
      az_g = abs((vz - self._prev_vz) / dt) / 9.81
      self._peak_g_load = max(self._peak_g_load, az_g)
    self._prev_vz = vz
    self._has_prev_vz = True

    if self._joint_temps_c is None:
      self._joint_temps_c = [32.0] * 12
    tau_vec = (
        np.asarray(data.ctrl[:12], dtype=np.float64)
        if model.nu >= 12
        else np.zeros(12, dtype=np.float64)
    )
    qd_vec = (
        np.asarray(data.qvel[self._dof_adr], dtype=np.float64)
        if self._dof_adr is not None
        else np.zeros(12, dtype=np.float64)
    )
    # Electrical power: mechanical |tau*qd| + copper loss 0.06*tau^2
    power_w = float(np.sum(np.abs(tau_vec * qd_vec) + 0.06 * tau_vec * tau_vec))
    self._power_watts = power_w
    self._energy_wh += power_w * dt / 3600.0
    # Go2 230 Wh battery scaled by 10x for visible live demo drain.
    battery_pct = max(0.0, 100.0 - self._energy_wh / 23.0)
    for mi in range(12):
      t_cur = self._joint_temps_c[mi]
      heat = 0.0022 * float(tau_vec[mi] * tau_vec[mi]) * dt
      cool = 0.04 * (t_cur - 32.0) * dt
      self._joint_temps_c[mi] = max(28.0, min(95.0, t_cur + heat - cool))

    if (
        self._qpos_adr is not None
        and self._jnt_min is not None
        and self._jnt_max is not None
    ):
      q_cur = data.qpos[self._qpos_adr]
      margins = np.minimum(q_cur - self._jnt_min, self._jnt_max - q_cur)
      min_margin_rad = float(margins.min())
      self._min_joint_margin_deg = min(
          self._min_joint_margin_deg, math.degrees(min_margin_rad)
      )
      if min_margin_rad < 0.015:
        self._joint_stop_slams += 1

    head_z = (
        float(data.geom_xpos[self._head_geom_id][2])
        if self._head_geom_id >= 0
        else float(data.qpos[2])
    )
    self._min_head_z = min(self._min_head_z, head_z)

    cur_xy = (float(data.qpos[0]), float(data.qpos[1]))
    if self._prev_xy is not None:
      step_dist = math.hypot(
          cur_xy[0] - self._prev_xy[0], cur_xy[1] - self._prev_xy[1]
      )
      if step_dist < 0.25:
        self._total_distance_m += step_dist
    self._prev_xy = cur_xy

    foot_flags = [False, False, False, False]
    foot_forces = [0.0, 0.0, 0.0, 0.0]
    if self._floor_geom_id >= 0:
      f_buf = np.zeros(6, dtype=np.float64)
      for ci in range(int(data.ncon)):
        c = data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        if self._pylon_geom_ids and self._robot_body_ids:
          if g1 in self._pylon_geom_ids or g2 in self._pylon_geom_ids:
            b1 = int(model.geom_bodyid[g1])
            b2 = int(model.geom_bodyid[g2])
            if b1 in self._robot_body_ids or b2 in self._robot_body_ids:
              self._obstacle_hits += 1
        if g1 == self._floor_geom_id or g2 == self._floor_geom_id:
          other = g2 if g1 == self._floor_geom_id else g1
          if other in self._foot_geom_ids:
            fi = self._foot_geom_ids.index(other)
            foot_flags[fi] = True
            mujoco.mj_contactForce(model, data, ci, f_buf)
            fn = float(np.linalg.norm(f_buf[:3]))
            foot_forces[fi] += fn
            self._peak_foot_force_n = max(self._peak_foot_force_n, fn)
          elif (
              int(model.geom_bodyid[other]) != self._ball_body_id
              and self.mode != 'lie_down'
          ):
            self._body_floor_hits += 1
    self._foot_contacts = (
        foot_flags[0],
        foot_flags[1],
        foot_flags[2],
        foot_flags[3],
    )
    self._foot_forces_n = (
        foot_forces[0],
        foot_forces[1],
        foot_forces[2],
        foot_forces[3],
    )

    if self._recording:
      t_s = float(data.time)
      if self._last_record_t < 0.0 or t_s - self._last_record_t >= 0.05:
        self._last_record_t = t_s
        if self._record_rows is None:
          self._record_rows = []
        row: list[float | str] = [
            round(t_s, 3), self.mode, round(float(data.qpos[0]), 4),
            round(float(data.qpos[1]), 4), round(float(data.qpos[2]), 4),
            round(vel_fwd, 4), round(math.degrees(roll), 2),
            round(math.degrees(pitch), 2), round(math.degrees(yaw), 2),
            round(max_torque, 2), round(power_w, 2), round(battery_pct, 2),
            round(foot_forces[0], 1), round(foot_forces[1], 1),
            round(foot_forces[2], 1), round(foot_forces[3], 1),
        ] + [round(float(x), 3) for x in tau_vec] + [
            round(float(x), 2) for x in self._joint_temps_c
        ]
        self._record_rows.append(row)

    self.handle.send_to_viewer(
        user_messages.Go2Telemetry(
            sim_time=float(data.time),
            base_height=float(data.qpos[2]),
            pos_x=float(data.qpos[0]),
            pos_y=float(data.qpos[1]),
            vel_x=vel_fwd,
            yaw_deg=math.degrees(yaw),
            max_torque=max_torque,
            mode=self.mode,
            active_trick=self._active_trick,
            head_z=head_z,
            min_head_z=self._min_head_z,
            body_floor_hits=self._body_floor_hits,
            joint_stop_slams=self._joint_stop_slams,
            min_joint_margin_deg=(
                self._min_joint_margin_deg
                if self._min_joint_margin_deg < 900.0
                else 0.0
            ),
            peak_foot_force_n=self._peak_foot_force_n,
            peak_g_load=self._peak_g_load,
            fall_protected=self._fall_protected,
            foot_contacts=self._foot_contacts,
            total_distance_m=self._total_distance_m,
            gravity_mps2=float(-model.opt.gravity[2]),
            roll_deg=math.degrees(roll),
            pitch_deg=math.degrees(pitch),
            joint_torques=tuple(float(x) for x in tau_vec),
            joint_temps_c=tuple(float(x) for x in self._joint_temps_c),
            foot_forces_n=self._foot_forces_n,
            power_watts=power_w,
            energy_wh=self._energy_wh,
            battery_pct=battery_pct,
            target_x=self.target_x,
            target_y=self.target_y,
            target_dist_m=self._target_dist_m,
            recording=self._recording,
            recorded_samples=(len(self._record_rows) if self._record_rows else 0),
            last_log_path=self._last_log_path,
            nearest_obstacle_m=self._nearest_obstacle_m,
            avoiding_obstacle=self._avoiding_obstacle,
            obstacle_hits=self._obstacle_hits,
        )
    )

    t_now = float(data.time)
    if (
        (self.stream_camera or self.face_ai_enabled)
        and (
            self._last_cam_time < 0.0
            or t_now < self._last_cam_time
            or t_now - self._last_cam_time >= 0.12
        )
    ):
      self._last_cam_time = t_now
      rgb: np.ndarray | None = None
      if self.face_ai_enabled and self.face_input_source == 'webcam':
        self._ensure_webcam_state()
        raw_wc = (
            self._webcam.get_latest_rgb() if self._webcam is not None else None
        )
        if raw_wc is not None:
          rgb = np.array(
              Image.fromarray(raw_wc).resize((320, 200)), dtype=np.uint8
          )
      elif not self._cam_failed:
        try:
          if self._renderer is None:
            self._renderer = mujoco.Renderer(model, height=200, width=320)
          cam_name = (
              self.cam_source
              if self.cam_source in VALID_CAM_SOURCES
              else 'head_cam'
          )
          self._renderer.update_scene(data, camera=cam_name)
          rgb = self._renderer.render()
        except Exception:
          self._cam_failed = True
          self._close_renderer()

      if rgb is not None:
        self._last_raw_rgb = rgb
        display_rgb = rgb
        if self.face_ai_enabled:
          engine = self._ensure_face_engine()
          if engine.ready:
            target_cx = (
                0.38 if self.follow_side == 'right'
                else (0.62 if self.follow_side == 'left' else 0.50)
            )
            res = engine.process_rgb(
                rgb,
                now_sec=t_now,
                auto_react=(
                    self.face_auto_react
                    and self.mode not in ('follow_owner', 'companion_walk')
                ),
                follow_owner=(
                    self.follow_owner_name
                    if self.mode in ('follow_owner', 'companion_walk')
                    else ''
                ),
                target_cx=target_cx,
                target_h=self.follow_target_h,
            )
            display_rgb = res.annotated_rgb
            self._last_detected_count = res.detected_count
            self._last_recognized_name = res.recognized_name
            self._last_similarity = res.similarity
            self._owner_locked = res.owner_locked
            self._owner_name = res.owner_name
            self._strangers_ignored = res.strangers_ignored
            if res.owner_locked:
              was_locked = self._companion_session_locked
              self._follow_vx = res.follow_vx
              self._follow_vy = res.follow_vy
              self._follow_vyaw = res.follow_vyaw
              self._last_owner_seen_t = t_now
              self._companion_verified_t = t_now
              self._companion_verified_name = res.owner_name
              self._companion_session_locked = True
              if not was_locked and self.mode == 'companion_walk':
                self._ensure_controller(t_now).trigger_happy_greet(t_now, 1.35)
            else:
              self._follow_vx = 0.0
              self._follow_vy = 0.0
              self._follow_vyaw = 0.0
            if res.triggered_action:
              self._last_face_trigger = (
                  f'{res.triggered_person} -> {res.triggered_action}'
              )
              if res.triggered_action == 'backflip':
                self.mode = 'backflip'
                self._backflip_requested = True
              elif res.triggered_action == 'jump':
                self.mode = 'jump'
                self._jump_requested = True
              else:
                self.mode = res.triggered_action
                self._ws_start_time = None
                self._sync_controller(t_now)

        if self.stream_camera:
          rgba = np.empty(
              (display_rgb.shape[0], display_rgb.shape[1], 4), dtype=np.uint8
          )
          rgba[:, :, :3] = display_rgb
          rgba[:, :, 3] = 255
          if self.hud_overlay:
            _draw_hud(
                rgba,
                fall_protected=self._fall_protected,
                warning=(
                    self._body_floor_hits > 0 or self._joint_stop_slams > 0
                ),
            )
          self.handle.send_to_viewer(
              user_messages.CameraFrameSnapshot(
                  width=int(display_rgb.shape[1]),
                  height=int(display_rgb.shape[0]),
                  rgba=rgba.tobytes(),
              )
          )
      self._send_face_telemetry()
