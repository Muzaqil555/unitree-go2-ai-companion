"""Shared message definitions between sim_plugin.py and viewer_plugin.py for Unitree Go2."""

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class Go2Control(messages.Snapshot):
  """UI -> sim: locomotion teleop velocities, trick mode, and PD gains."""

  mode: str = 'stand'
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


@dataclasses.dataclass(frozen=True)
class BackflipEvent(messages.Event):
  """UI -> sim: trigger a fresh 360-degree backflip immediately."""


@dataclasses.dataclass(frozen=True)
class JumpEvent(messages.Event):
  """UI -> sim: trigger a clean vertical jump."""


@dataclasses.dataclass(frozen=True)
class PushEvent(messages.Event):
  """UI -> sim: apply a brief external push force to test balance."""

  fx: float = 0.0
  fy: float = 0.0
  duration: float = 0.16


@dataclasses.dataclass(frozen=True)
class BallActionEvent(messages.Event):
  """UI -> sim: spawn or throw the interactive red ball."""

  action: str = 'spawn_ahead'  # 'spawn_ahead' or 'throw_at_robot'


@dataclasses.dataclass(frozen=True)
class ResetHealthEvent(messages.Event):
  """UI -> sim: reset safety/peak counters without moving the robot."""


@dataclasses.dataclass(frozen=True)
class ResetCompanionLockEvent(messages.Event):
  """UI -> sim: clear companion Face-ID session lock to re-test verification."""


@dataclasses.dataclass(frozen=True)
class RecordingEvent(messages.Event):
  """UI -> sim: start, stop, or toggle CSV black-box flight recorder."""

  action: str = 'toggle'  # 'start', 'stop', 'toggle'


@dataclasses.dataclass(frozen=True)
class WaypointEvent(messages.Event):
  """UI -> sim: set autonomous navigation target XY and optionally start."""

  x: float = 2.0
  y: float = 0.0
  start_nav: bool = True


@dataclasses.dataclass(frozen=True)
class EnrollFaceEvent(messages.Event):
  """UI -> sim: capture current frame and enroll a named face."""

  name: str = ''


@dataclasses.dataclass(frozen=True)
class ReloadFacesEvent(messages.Event):
  """UI -> sim: rescan faces/ folder and rebuild embeddings."""


@dataclasses.dataclass(frozen=True)
class SetFaceRuleEvent(messages.Event):
  """UI -> sim: bind a recognized person (or __unknown__) to an action."""

  person: str = ''
  action: str = 'wave'


@dataclasses.dataclass(frozen=True)
class DeleteFaceEvent(messages.Event):
  """UI -> sim: remove an enrolled person's photos and rule."""

  person: str = ''


@dataclasses.dataclass(frozen=True)
class SetBoardPersonEvent(messages.Event):
  """UI -> sim: place (or hide if empty) a person's photo on the 3D board."""

  person: str = ''


@dataclasses.dataclass(frozen=True)
class FaceAiTelemetry(messages.Snapshot):
  """sim -> UI: live face detection/recognition status and enrolled rules."""

  ready: bool = False
  webcam_active: bool = False
  input_source: str = 'head_cam'
  detected_count: int = 0
  recognized_name: str = ''
  similarity: float = 0.0
  last_trigger: str = ''
  status_msg: str = ''
  enrolled_rules: tuple[tuple[str, str], ...] = ()
  unknown_action: str = 'none'
  board_person: str = ''
  owner_locked: bool = False
  owner_name: str = ''
  strangers_ignored: int = 0
  follow_vx: float = 0.0
  follow_vyaw: float = 0.0
  session_locked: bool = False
  session_owner: str = ''


@dataclasses.dataclass(frozen=True)
class Go2Telemetry(messages.Snapshot):
  """sim -> UI: live state summary for Unitree Go2."""

  sim_time: float = 0.0
  base_height: float = 0.0
  pos_x: float = 0.0
  pos_y: float = 0.0
  vel_x: float = 0.0
  yaw_deg: float = 0.0
  max_torque: float = 0.0
  mode: str = 'stand'
  active_trick: str = 'stand'
  head_z: float = 0.0
  min_head_z: float = 0.0
  body_floor_hits: int = 0
  joint_stop_slams: int = 0
  min_joint_margin_deg: float = 0.0
  peak_foot_force_n: float = 0.0
  peak_g_load: float = 0.0
  fall_protected: bool = False
  foot_contacts: tuple[bool, bool, bool, bool] = (False, False, False, False)
  total_distance_m: float = 0.0
  gravity_mps2: float = 9.81
  roll_deg: float = 0.0
  pitch_deg: float = 0.0
  joint_torques: tuple[float, ...] = (0.0,) * 12
  joint_temps_c: tuple[float, ...] = (32.0,) * 12
  foot_forces_n: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
  power_watts: float = 0.0
  energy_wh: float = 0.0
  battery_pct: float = 100.0
  target_x: float = 2.0
  target_y: float = 0.0
  target_dist_m: float = 0.0
  recording: bool = False
  recorded_samples: int = 0
  last_log_path: str = ''
  nearest_obstacle_m: float = 9.9
  avoiding_obstacle: bool = False
  obstacle_hits: int = 0


@dataclasses.dataclass(frozen=True)
class CameraFrameSnapshot(messages.Snapshot):
  """sim -> UI: latest-wins RGBA frame rendered from Go2's onboard head_cam."""

  width: int = 0
  height: int = 0
  rgba: bytes = b''
