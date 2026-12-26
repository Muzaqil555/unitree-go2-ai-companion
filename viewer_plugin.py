"""Viewer-side 7-tab Dear ImGui Studio Control Center for Unitree Go2 (Azerbaijani)."""

import collections
import math

from face_vision import FACE_ACTION_CHOICES
import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui

# Clean ASCII Azerbaijani labels prevent missing-glyph '?' in Studio's bundled font.
ACTION_LABELS_AZ: dict[str, str] = {
    'none': 'Hec ne etmesin',
    'follow_owner': 'Sahibi Izle (Yalniz Oyredilmis)',
    'companion_walk': 'Sahibi ile Yan-Yana Gezis',
    'dog_sit': 'It Kimi Otur',
    'happy_wag': 'Sevinc (Quyruq Bulama)',
    'wave': 'Salam Ver',
    'bow': 'Bas Ey',
    'dance': 'Reqs Et',
    'pushup': 'Jim',
    'backflip': 'Salto Vur (Riskli)',
    'jump': 'Tullan (Riskli)',
    'spin360': '360 Firlan',
    'look_around': 'Etrafa Bax',
    'stand': 'Ayaq Uste Dur',
}

GAIT_CHOICES: tuple[tuple[str, str], ...] = (
    ('Tebii It', 'dog_natural'),
    ('Trot (Suretli)', 'trot'),
    ('Crawl (4-Addim)', 'crawl'),
    ('Yuksek Addim', 'high_step'),
)

MISSION_BUTTONS: tuple[tuple[str, str], ...] = (
    ('Yan-Yana Gezis!', 'companion_walk'),
    ('Sahibi Izle!', 'follow_owner'),
    ('Yuru + Salto', 'walk_salto'),
    ('Kvadrat Patrull', 'patrol'),
    ('Topu Qov!', 'chase_ball'),
    ('Sekkizlik (8)', 'figure8'),
    ('360 Firlan', 'spin360'),
    ('Avto-Numayis', 'showtime'),
    ('360 Kamera Skani', 'inspect_360'),
)

TRICK_BUTTONS: tuple[tuple[str, str], ...] = (
    ('It Kimi Otur', 'dog_sit'),
    ('Sevinc (Quyruq)', 'happy_wag'),
    ('Salam Ver', 'wave'),
    ('Bas Ey', 'bow'),
    ('Reqs Et', 'dance'),
    ('Jim', 'pushup'),
    ('Etrafa Bax', 'look_around'),
    ('Yerinde Qac', 'trot'),
    ('Dur', 'stand'),
    ('Yumsaq Yat', 'lie_down'),
    ('Motorlari Sondur', 'off'),
)

CAM_PRESETS: tuple[tuple[str, str], ...] = (
    ('Robot (3/4)', 'track_34'),
    ('Yaxin Baxis', 'closeup'),
    ('Yan (Salto)', 'side'),
    ('Arxadan', 'chase'),
    ('Yuxaridan', 'top'),
    ('Robot Gozu', 'pov'),
)

PREVIEW_FEEDS: tuple[tuple[str, str], ...] = (
    ('Bas Kam.', 'head_cam'),
    ('On', 'front_cam'),
    ('Arxa', 'chase_cam'),
    ('Yuxari', 'top_cam'),
)

GRAVITY_PRESETS: tuple[tuple[str, float], ...] = (
    ('Yer (9.81)', 9.81),
    ('Mars (3.72)', 3.72),
    ('Ay (1.62)', 1.62),
    ('Agir (14.0)', 14.0),
)

WAYPOINT_STATIONS: tuple[tuple[str, float, float], ...] = (
    ('Baslangic (0,0)', 0.0, 0.0),
    ('Stansiya A (2.5,0)', 2.5, 0.0),
    ('Stansiya B (2.5,1.5)', 2.5, 1.5),
    ('Stansiya C (0,1.5)', 0.0, 1.5),
)

JOINT_LABELS_AZ: tuple[str, ...] = (
    'FL Omba', 'FL Bud', 'FL Baldir',
    'FR Omba', 'FR Bud', 'FR Baldir',
    'RL Omba', 'RL Bud', 'RL Baldir',
    'RR Omba', 'RR Bud', 'RR Baldir',
)
JOINT_PEAK_NM: tuple[float, ...] = (23.7, 23.7, 45.43) * 4

HIST_LEN = 180


class ViewerPlugin(plugin.ViewerPlugin):
  """7-tab professional Unitree Go2 Control Center in ASCII Azerbaijani."""

  mode: str = 'companion_walk'
  gait_type: str = 'dog_natural'
  walk_speed: float = 0.45
  vx: float = 0.45
  vy: float = 0.0
  vyaw: float = 0.0
  kp: float = 95.0
  kd: float = 1.2
  crouch_offset: float = 0.0
  step_height: float = 0.095
  gait_freq: float = 2.2
  gravity: float = 9.81
  push_force: float = 60.0
  cam_source: str = 'head_cam'
  hud_overlay: bool = True
  stream_camera: bool = True
  safe_mode: bool = True
  real_torque_cap: bool = False
  auto_focus_robot: bool = True

  pose_roll_deg: float = 0.0
  pose_pitch_deg: float = 0.0
  pose_yaw_deg: float = 0.0
  pose_height_off: float = 0.0

  target_x: float = 2.0
  target_y: float = 0.0

  face_ai_enabled: bool = True
  face_input_source: str = 'head_cam'
  face_auto_react: bool = True
  face_threshold: float = 0.49
  face_cooldown_sec: float = 5.0
  enroll_name: str = ''
  follow_owner_name: str = '__any__'
  follow_side: str = 'right'
  follow_target_h: float = 0.24
  board_walk_demo: bool = False
  avoid_obstacles: bool = True
  random_owner_walk: bool = True

  telemetry: user_messages.Go2Telemetry = user_messages.Go2Telemetry()
  face_telemetry: user_messages.FaceAiTelemetry = user_messages.FaceAiTelemetry()
  _pending_frame: user_messages.CameraFrameSnapshot | None = None
  _cam_tex_id: int = 0
  _base_body_id: int = -1
  _head_cam_id: int = -1
  _initial_focus_done: bool = False
  _pending_cam_preset: str | None = None
  _last_hist_t: float = -1.0
  window_open: bool = True

  def __post_init__(self) -> None:
    self._hist_z: collections.deque[float] = collections.deque(maxlen=HIST_LEN)
    self._hist_tau: collections.deque[float] = collections.deque(maxlen=HIST_LEN)
    self._hist_roll: collections.deque[float] = collections.deque(maxlen=HIST_LEN)
    self._hist_pitch: collections.deque[float] = collections.deque(maxlen=HIST_LEN)
    self._hist_power: collections.deque[float] = collections.deque(maxlen=HIST_LEN)

  def _ensure_histories(self) -> None:
    if not hasattr(self, '_hist_z'):
      self._hist_z = collections.deque(maxlen=HIST_LEN)
      self._hist_tau = collections.deque(maxlen=HIST_LEN)
      self._hist_roll = collections.deque(maxlen=HIST_LEN)
      self._hist_pitch = collections.deque(maxlen=HIST_LEN)
      self._hist_power = collections.deque(maxlen=HIST_LEN)

  @messages.handler
  def on_model(self, event: messages.ModelEvent) -> None:
    self._base_body_id = int(
        mujoco.mj_name2id(event.model, mujoco.mjtObj.mjOBJ_BODY, 'base')
    )
    self._head_cam_id = int(
        mujoco.mj_name2id(event.model, mujoco.mjtObj.mjOBJ_CAMERA, 'head_cam')
    )
    self._initial_focus_done = False

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.Go2Telemetry) -> None:
    self.telemetry = snapshot
    self._ensure_histories()
    if (
        self._last_hist_t < 0.0
        or snapshot.sim_time < self._last_hist_t
        or snapshot.sim_time - self._last_hist_t >= 0.05
    ):
      if snapshot.sim_time < self._last_hist_t:
        self._hist_z.clear()
        self._hist_tau.clear()
        self._hist_roll.clear()
        self._hist_pitch.clear()
        self._hist_power.clear()
      self._last_hist_t = snapshot.sim_time
      self._hist_z.append(snapshot.base_height)
      self._hist_tau.append(snapshot.max_torque)
      self._hist_roll.append(snapshot.roll_deg)
      self._hist_pitch.append(snapshot.pitch_deg)
      self._hist_power.append(snapshot.power_watts)

  @messages.handler
  def on_face_telemetry(self, snapshot: user_messages.FaceAiTelemetry) -> None:
    self.face_telemetry = snapshot

  @messages.handler
  def on_camera_frame(self, snapshot: user_messages.CameraFrameSnapshot) -> None:
    self._pending_frame = snapshot

  def _apply_cam_preset(self, preset: str) -> None:
    cam = self.viewer.camera
    if preset == 'pov':
      if self._head_cam_id >= 0:
        cam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        cam.fixedcamid = self._head_cam_id
      return
    if self._base_body_id < 0:
      return
    cam.type = int(mujoco.mjtCamera.mjCAMERA_TRACKING)
    cam.trackbodyid = self._base_body_id
    if preset == 'track_34':
      cam.distance = 1.65
      cam.azimuth = 135.0
      cam.elevation = -20.0
    elif preset == 'closeup':
      cam.distance = 1.05
      cam.azimuth = 145.0
      cam.elevation = -14.0
    elif preset == 'side':
      cam.distance = 1.65
      cam.azimuth = 90.0
      cam.elevation = -12.0
    elif preset == 'chase':
      cam.distance = 1.80
      cam.azimuth = 0.0
      cam.elevation = -22.0
    elif preset == 'top':
      cam.distance = 2.40
      cam.azimuth = 90.0
      cam.elevation = -85.0

  @messages.handler
  def on_update(self, event: messages.UpdateEvent) -> None:
    del event
    frame = self._pending_frame
    if frame is not None and frame.width > 0 and frame.height > 0 and frame.rgba:
      self._pending_frame = None
      self._cam_tex_id = self.viewer.upload_image(
          self._cam_tex_id, frame.rgba, frame.width, frame.height, 4
      )

    if self._base_body_id >= 0 and not self._initial_focus_done:
      self._apply_cam_preset('track_34')
      self._initial_focus_done = True

    if self._pending_cam_preset is not None:
      preset = self._pending_cam_preset
      self._pending_cam_preset = None
      self._apply_cam_preset(preset)

    if (
        self.auto_focus_robot
        and self._base_body_id >= 0
        and self.viewer.camera.type == int(mujoco.mjtCamera.mjCAMERA_FREE)
    ):
      self.viewer.camera.type = int(mujoco.mjtCamera.mjCAMERA_TRACKING)
      self.viewer.camera.trackbodyid = self._base_body_id
      if self.viewer.camera.distance > 2.2:
        self.viewer.camera.distance = 1.65

  def _send_control(self) -> None:
    self.viewer.send_to_sim(
        user_messages.Go2Control(
            mode=self.mode,
            vx=self.vx,
            vy=self.vy,
            vyaw=self.vyaw,
            kp=self.kp,
            kd=self.kd,
            crouch_offset=self.crouch_offset,
            step_height=self.step_height,
            gait_freq=self.gait_freq,
            gravity=self.gravity,
            cam_source=self.cam_source,
            hud_overlay=self.hud_overlay,
            stream_camera=self.stream_camera,
            safe_mode=self.safe_mode,
            face_ai_enabled=self.face_ai_enabled,
            face_input_source=self.face_input_source,
            face_auto_react=self.face_auto_react,
            face_threshold=self.face_threshold,
            face_cooldown_sec=self.face_cooldown_sec,
            gait_type=self.gait_type,
            pose_roll_deg=self.pose_roll_deg,
            pose_pitch_deg=self.pose_pitch_deg,
            pose_yaw_deg=self.pose_yaw_deg,
            pose_height_off=self.pose_height_off,
            target_x=self.target_x,
            target_y=self.target_y,
            real_torque_cap=self.real_torque_cap,
            follow_owner_name=self.follow_owner_name,
            follow_side=self.follow_side,
            follow_target_h=self.follow_target_h,
            board_walk_demo=self.board_walk_demo,
            avoid_obstacles=self.avoid_obstacles,
            random_owner_walk=self.random_owner_walk,
        )
    )

  def _set_drive(self, vx: float, vy: float, vyaw: float) -> bool:
    self.mode = 'drive'
    self.vx = vx
    self.vy = vy
    self.vyaw = vyaw
    return True

  def _draw_sparkline(
      self,
      title: str,
      values: list[float],
      y_min: float,
      y_max: float,
      color_rgba: tuple[float, float, float, float],
      width: float = 415.0,
      height: float = 48.0,
      values2: list[float] | None = None,
      color2_rgba: tuple[float, float, float, float] | None = None,
  ) -> None:
    dl = imgui.GetWindowDrawList()
    p0 = imgui.GetCursorScreenPos()
    p1 = imgui.Vec2(p0.x + width, p0.y + height)
    bg = imgui.ColorConvertFloat4ToU32(imgui.Vec4(0.08, 0.11, 0.15, 0.95))
    border = imgui.ColorConvertFloat4ToU32(imgui.Vec4(0.22, 0.30, 0.40, 0.9))
    grid = imgui.ColorConvertFloat4ToU32(imgui.Vec4(0.20, 0.26, 0.34, 0.5))
    dl.AddRectFilled(p0, p1, bg)
    mid_y = 0.5 * (p0.y + p1.y)
    dl.AddLine(imgui.Vec2(p0.x, mid_y), imgui.Vec2(p1.x, mid_y), grid, 1.0)
    dl.AddRect(p0, p1, border)

    span = max(1e-5, y_max - y_min)

    def _plot(series: list[float], col_t: tuple[float, float, float, float]) -> None:
      if len(series) < 2:
        return
      col_u32 = imgui.ColorConvertFloat4ToU32(imgui.Vec4(*col_t))
      n = len(series)
      dx = (width - 8.0) / max(1, HIST_LEN - 1)
      start_x = p0.x + 4.0 + (HIST_LEN - n) * dx
      prev = None
      for i, v in enumerate(series):
        vf = max(y_min, min(y_max, float(v)))
        yn = (vf - y_min) / span
        pt = imgui.Vec2(start_x + i * dx, p1.y - 4.0 - yn * (height - 8.0))
        if prev is not None:
          dl.AddLine(prev, pt, col_u32, 1.6)
        prev = pt

    _plot(values, color_rgba)
    if values2 is not None and color2_rgba is not None:
      _plot(values2, color2_rgba)

    txt_col = imgui.ColorConvertFloat4ToU32(imgui.Vec4(0.88, 0.93, 0.98, 1.0))
    dl.AddText(imgui.Vec2(p0.x + 6.0, p0.y + 3.0), txt_col, title)
    imgui.Dummy(imgui.Vec2(width, height + 3.0))

  def _draw_horizon(self, roll_deg: float, pitch_deg: float) -> None:
    dl = imgui.GetWindowDrawList()
    p0 = imgui.GetCursorScreenPos()
    sz = 92.0
    cx, cy = p0.x + 0.5 * sz, p0.y + 0.5 * sz
    r = 0.46 * sz
    bg = imgui.ColorConvertFloat4ToU32(imgui.Vec4(0.08, 0.14, 0.22, 0.96))
    ring = imgui.ColorConvertFloat4ToU32(imgui.Vec4(0.35, 0.72, 0.95, 0.95))
    hcol = imgui.ColorConvertFloat4ToU32(imgui.Vec4(0.25, 0.95, 0.50, 1.0))
    pcol = imgui.ColorConvertFloat4ToU32(imgui.Vec4(1.0, 0.78, 0.25, 1.0))

    dl.AddRectFilled(p0, imgui.Vec2(p0.x + sz, p0.y + sz), bg)
    dl.AddCircle(imgui.Vec2(cx, cy), r, ring)

    rr = math.radians(max(-45.0, min(45.0, roll_deg)))
    py = max(-r * 0.7, min(r * 0.7, pitch_deg * 0.9))
    dx, dy = math.cos(rr) * r * 0.85, math.sin(rr) * r * 0.85
    dl.AddLine(imgui.Vec2(cx - dx, cy + py - dy), imgui.Vec2(cx + dx, cy + py + dy), hcol, 2.2)
    dl.AddLine(imgui.Vec2(cx - 10.0, cy), imgui.Vec2(cx + 10.0, cy), pcol, 1.6)
    dl.AddLine(imgui.Vec2(cx, cy - 6.0), imgui.Vec2(cx, cy + 6.0), pcol, 1.6)
    txt_col = imgui.ColorConvertFloat4ToU32(imgui.Vec4(0.90, 0.94, 0.98, 1.0))
    dl.AddText(imgui.Vec2(p0.x + 4.0, p0.y + sz - 16.0), txt_col, f'R{roll_deg:+.0f} P{pitch_deg:+.0f}')
    imgui.Dummy(imgui.Vec2(sz, sz + 2.0))

  def _draw_face_ai_tab(self) -> bool:
    changed = False
    ft = self.face_telemetry
    en_ch, self.face_ai_enabled = imgui.Checkbox('Uz AI Aktiv', self.face_ai_enabled)
    imgui.SameLine()
    ar_ch, self.face_auto_react = imgui.Checkbox('Avto-Reaksiya', self.face_auto_react)
    if en_ch or ar_ch:
      changed = True

    src_btn = imgui.Vec2(148.0, 26.0)
    if imgui.Button('Robot Kamerasi', src_btn):
      self.face_input_source = 'head_cam'
      self.cam_source = 'head_cam'
      changed = True
    imgui.SameLine()
    if imgui.Button('Noutbuk Kamerasi', src_btn):
      self.face_input_source = 'webcam'
      changed = True
    imgui.SameLine()
    wc_tag = 'CANLI' if ft.webcam_active else 'SONULU'
    imgui.TextUnformatted(f'[{wc_tag}]')

    if self.stream_camera and self._cam_tex_id:
      imgui.Image(self._cam_tex_id, imgui.Vec2(320.0, 200.0))

    if not ft.ready:
      imgui.TextColored(
          imgui.Vec4(1.0, 0.35, 0.30, 1.0),
          ft.status_msg or 'Uz tanima modelleri hazir deyil',
      )
    elif ft.detected_count > 0:
      col = (
          imgui.Vec4(0.25, 0.92, 0.40, 1.0)
          if ft.recognized_name and ft.recognized_name != 'Unknown'
          else imgui.Vec4(1.0, 0.75, 0.15, 1.0)
      )
      name_disp = 'Namalum' if ft.recognized_name == 'Unknown' else ft.recognized_name
      imgui.TextColored(
          col,
          f'Uz: {name_disp} ({ft.similarity:.2f}) | say={ft.detected_count}',
      )
    else:
      imgui.TextUnformatted('Kadrda uz askarlanmayib')

    if ft.last_trigger:
      imgui.TextUnformatted(f'Son reaksiya: {ft.last_trigger}')
    if ft.status_msg:
      imgui.TextUnformatted(ft.status_msg)

    imgui.SeparatorText('Sahibi Izle (Yalniz Oyredilmis Insan)')
    is_comp = self.mode == 'companion_walk'
    if is_comp:
      imgui.PushStyleColor(imgui.Col.Button, imgui.Vec4(0.14, 0.58, 0.34, 1.0))
    if imgui.Button(
        '3D Yan-Yana Gezisi Dayandir' if is_comp else '3D Sahib ile Yan-Yana Simulyasiya',
        imgui.Vec2(-1.0, 32.0),
    ):
      if is_comp:
        self.mode = 'stand'
      else:
        self.mode = 'companion_walk'
        self.face_ai_enabled = True
        self.face_input_source = 'head_cam'
        self.cam_source = 'head_cam'
      changed = True
    if is_comp:
      imgui.PopStyleColor()

    if is_comp:
      if ft.session_locked:
        imgui.TextColored(
            imgui.Vec4(0.25, 0.95, 0.45, 1.0),
            f'[SAHIB TESDIQLENDI: {ft.session_owner}] Yaninda kilidli',
        )
        imgui.SameLine()
        if imgui.Button('Kilidi Yenile'):
          self.viewer.send_to_sim(user_messages.ResetCompanionLockEvent())
      elif ft.strangers_ignored > 0:
        imgui.TextColored(
            imgui.Vec4(1.0, 0.65, 0.15, 1.0),
            f'[YAD INSAN REDD EDILDI: {ft.strangers_ignored}] - DAYANIB',
        )
      else:
        imgui.TextColored(
            imgui.Vec4(0.75, 0.85, 0.95, 1.0),
            '[SAHIB UZ TESDIQI GOZLENIR]',
        )

    is_following = self.mode == 'follow_owner'
    if is_following:
      imgui.PushStyleColor(imgui.Col.Button, imgui.Vec4(0.14, 0.58, 0.32, 1.0))
    if imgui.Button(
        'Izlemeni Dayandir' if is_following else 'Sahibi Izlemeye Basla',
        imgui.Vec2(-1.0, 30.0),
    ):
      self.mode = 'stand' if is_following else 'follow_owner'
      if not is_following:
        self.face_ai_enabled = True
      changed = True
    if is_following:
      imgui.PopStyleColor()

    if is_following:
      if ft.owner_locked:
        imgui.TextColored(
            imgui.Vec4(0.25, 0.95, 0.45, 1.0),
            f'[SAHIB KILIDI: {ft.owner_name}] vx={ft.follow_vx:.2f} vyaw={ft.follow_vyaw:.2f}',
        )
      elif ft.strangers_ignored > 0:
        imgui.TextColored(
            imgui.Vec4(1.0, 0.65, 0.15, 1.0),
            f'[YAD INSAN REDD EDILDI: {ft.strangers_ignored}] - DAYANIB',
        )
      else:
        imgui.TextColored(
            imgui.Vec4(0.75, 0.85, 0.95, 1.0),
            '[SAHIB GOZLENIR - DAYANIB]',
        )

    owner_keys = ['__any__'] + [p for p, _ in ft.enrolled_rules]
    owner_labels = tuple(
        'Her hansi oyredilmis' if k == '__any__' else k for k in owner_keys
    )
    o_idx = (
        owner_keys.index(self.follow_owner_name)
        if self.follow_owner_name in owner_keys
        else 0
    )
    o_ch, new_o = imgui.Combo('Kimi Izlesin?', o_idx, owner_labels)
    if o_ch and 0 <= new_o < len(owner_keys):
      self.follow_owner_name = owner_keys[new_o]
      changed = True

    s_btn = imgui.Vec2(134.0, 26.0)
    for idx, (s_lbl, s_key) in enumerate(
        (('Sag Yaninda', 'right'), ('Sol Yaninda', 'left'), ('Arxasinda', 'center'))
    ):
      if idx > 0:
        imgui.SameLine()
      if self.follow_side == s_key:
        imgui.PushStyleColor(imgui.Col.Button, imgui.Vec4(0.16, 0.48, 0.72, 1.0))
      if imgui.Button(s_lbl, s_btn):
        self.follow_side = s_key
        changed = True
      if self.follow_side == s_key:
        imgui.PopStyleColor()

    fh_ch, self.follow_target_h = imgui.SliderFloat(
        'Yaxinliq Heddi', self.follow_target_h, 0.14, 0.36
    )
    if fh_ch:
      changed = True
    bw_ch, self.board_walk_demo = imgui.Checkbox(
        '3D Sahib Gezisi Testi (Lovhe hereket etsin)', self.board_walk_demo
    )
    av_ch, self.avoid_obstacles = imgui.Checkbox(
        'Manielerden Yayinma (LiDAR/CBF Qoruma)', self.avoid_obstacles
    )
    rw_ch, self.random_owner_walk = imgui.Checkbox(
        'Tesadufi Insan Hereketi (Real Gezis)', self.random_owner_walk
    )
    if bw_ch or av_ch or rw_ch:
      changed = True

    imgui.SeparatorText('Yeni Uz Oyret')
    _, self.enroll_name = imgui.InputText('Sexsin Adi', self.enroll_name)
    if imgui.Button('Cek ve Oyret', imgui.Vec2(195.0, 28.0)):
      self.viewer.send_to_sim(user_messages.EnrollFaceEvent(name=self.enroll_name))
    imgui.SameLine()
    if imgui.Button('faces/ Qovlugunu Yenile', imgui.Vec2(195.0, 28.0)):
      self.viewer.send_to_sim(user_messages.ReloadFacesEvent())

    imgui.SeparatorText('Uz -> Hereket Qaydalari')
    az_choices = tuple(ACTION_LABELS_AZ.get(k, k) for k in FACE_ACTION_CHOICES)
    for person, act in ft.enrolled_rules:
      imgui.TextUnformatted(f'{person}')
      imgui.SameLine()
      cur_idx = (
          FACE_ACTION_CHOICES.index(act) if act in FACE_ACTION_CHOICES else 0
      )
      act_ch, new_idx = imgui.Combo(f'##act_{person}', cur_idx, az_choices)
      if act_ch and 0 <= new_idx < len(FACE_ACTION_CHOICES):
        self.viewer.send_to_sim(
            user_messages.SetFaceRuleEvent(
                person=person, action=FACE_ACTION_CHOICES[new_idx]
            )
        )
      imgui.SameLine()
      if imgui.Button(f'Lovhe##b_{person}'):
        self.viewer.send_to_sim(user_messages.SetBoardPersonEvent(person=person))
      imgui.SameLine()
      if imgui.Button(f'Sil##d_{person}'):
        self.viewer.send_to_sim(user_messages.DeleteFaceEvent(person=person))

    if imgui.Button('3D Lovheni Gizlet'):
      self.viewer.send_to_sim(user_messages.SetBoardPersonEvent(person=''))

    unk_idx = (
        FACE_ACTION_CHOICES.index(ft.unknown_action)
        if ft.unknown_action in FACE_ACTION_CHOICES
        else 0
    )
    unk_ch, new_unk = imgui.Combo('Namalum Uz Hereketi', unk_idx, az_choices)
    if unk_ch and 0 <= new_unk < len(FACE_ACTION_CHOICES):
      self.viewer.send_to_sim(
          user_messages.SetFaceRuleEvent(
              person='__unknown__', action=FACE_ACTION_CHOICES[new_unk]
          )
      )

    th_ch, self.face_threshold = imgui.SliderFloat(
        'Oxsharliq Heddi', self.face_threshold, 0.25, 0.65
    )
    cd_ch, self.face_cooldown_sec = imgui.SliderFloat(
        'Gozleme (san)', self.face_cooldown_sec, 1.5, 15.0
    )
    return changed or th_ch or cd_ch

  def _draw_drive_tab(self) -> bool:
    changed = False
    btn_sz = imgui.Vec2(134.0, 28.0)

    imgui.SeparatorText('Yuruyus Nuvu (Gait)')
    g_btn = imgui.Vec2(204.0, 26.0)
    for idx, (g_label, g_key) in enumerate(GAIT_CHOICES):
      if idx % 2 != 0:
        imgui.SameLine()
      if self.gait_type == g_key:
        imgui.PushStyleColor(imgui.Col.Button, imgui.Vec4(0.14, 0.56, 0.34, 1.0))
      if imgui.Button(g_label, g_btn):
        self.gait_type = g_key
        changed = True
      if self.gait_type == g_key:
        imgui.PopStyleColor()

    imgui.SeparatorText('Idareetme Pultu (Teleop)')
    if imgui.Button('Ireli + Sol', btn_sz):
      changed = self._set_drive(self.walk_speed, 0.0, 0.55)
    imgui.SameLine()
    if imgui.Button('IRELI', btn_sz):
      changed = self._set_drive(self.walk_speed, 0.0, 0.0)
    imgui.SameLine()
    if imgui.Button('Ireli + Sag', btn_sz):
      changed = self._set_drive(self.walk_speed, 0.0, -0.55)

    if imgui.Button('Sola Don', btn_sz):
      changed = self._set_drive(0.0, 0.0, 0.75)
    imgui.SameLine()
    if imgui.Button('DAYAN', btn_sz):
      changed = self._set_drive(0.0, 0.0, 0.0)
    imgui.SameLine()
    if imgui.Button('Saga Don', btn_sz):
      changed = self._set_drive(0.0, 0.0, -0.75)

    if imgui.Button('Sol Yan', btn_sz):
      changed = self._set_drive(0.0, 0.25, 0.0)
    imgui.SameLine()
    if imgui.Button('GERI', btn_sz):
      changed = self._set_drive(-min(self.walk_speed, 0.45), 0.0, 0.0)
    imgui.SameLine()
    if imgui.Button('Sag Yan', btn_sz):
      changed = self._set_drive(0.0, -0.25, 0.0)

    imgui.Spacing()
    for idx, (label, spd) in enumerate(
        (('Yavas 0.25', 0.25), ('Normal 0.45', 0.45), ('Suretli 0.65', 0.65))
    ):
      if idx > 0:
        imgui.SameLine()
      if imgui.Button(label, btn_sz):
        self.walk_speed = spd
        if self.mode == 'drive' and abs(self.vx) > 0.05:
          self.vx = spd if self.vx > 0 else -min(spd, 0.45)
        changed = True

    sp_ch, self.walk_speed = imgui.SliderFloat(
        'Yuruyus Sureti (m/s)', self.walk_speed, 0.15, 0.70
    )
    if sp_ch and self.mode == 'drive' and abs(self.vx) > 0.05:
      self.vx = self.walk_speed if self.vx > 0 else -min(self.walk_speed, 0.45)
      changed = True
    vx_ch, self.vx = imgui.SliderFloat('Ireli/Geri vx (m/s)', self.vx, -0.45, 0.70)
    vy_ch, self.vy = imgui.SliderFloat('Yan vy (m/s)', self.vy, -0.30, 0.30)
    vyaw_ch, self.vyaw = imgui.SliderFloat('Donme vyaw (rad/s)', self.vyaw, -1.0, 1.0)
    if vx_ch or vy_ch or vyaw_ch:
      self.mode = 'drive'
      changed = True

    imgui.SeparatorText('Avto-Missiyalar')
    for idx, (label, mode_key) in enumerate(MISSION_BUTTONS):
      if idx % 3 != 0:
        imgui.SameLine()
      if imgui.Button(label, btn_sz):
        self.mode = mode_key
        changed = True

    imgui.SeparatorText('Hereketler ve Pozalar')
    for idx, (label, mode_key) in enumerate(TRICK_BUTTONS):
      if idx % 3 != 0:
        imgui.SameLine()
      if imgui.Button(label, btn_sz):
        self.mode = mode_key
        changed = True

    return changed

  def _draw_navigation_tab(self) -> bool:
    changed = False
    t = self.telemetry
    imgui.SeparatorText('Avtonom Noqteye Get (Waypoint)')
    tx_ch, self.target_x = imgui.SliderFloat('Hedef X (m)', self.target_x, -2.0, 6.0)
    ty_ch, self.target_y = imgui.SliderFloat('Hedef Y (m)', self.target_y, -3.0, 3.0)
    if tx_ch or ty_ch:
      changed = True

    st_btn = imgui.Vec2(204.0, 26.0)
    for idx, (label, sx, sy) in enumerate(WAYPOINT_STATIONS):
      if idx % 2 != 0:
        imgui.SameLine()
      if imgui.Button(label, st_btn):
        self.target_x = sx
        self.target_y = sy
        self.mode = 'goto_target'
        self.viewer.send_to_sim(
            user_messages.WaypointEvent(x=sx, y=sy, start_nav=True)
        )
        changed = True

    if imgui.Button('Hedefe Get!', imgui.Vec2(204.0, 32.0)):
      self.mode = 'goto_target'
      self.viewer.send_to_sim(
          user_messages.WaypointEvent(
              x=self.target_x, y=self.target_y, start_nav=True
          )
      )
      changed = True
    imgui.SameLine()
    if imgui.Button('Dayandir (Dur)', imgui.Vec2(204.0, 32.0)):
      self.mode = 'stand'
      changed = True

    dist_frac = 1.0 - min(1.0, max(0.0, t.target_dist_m / 4.0))
    imgui.ProgressBar(
        dist_frac,
        imgui.Vec2(-1.0, 0.0),
        f'Hedefe mesafe: {t.target_dist_m:.2f} m (X={self.target_x:.1f}, Y={self.target_y:.1f})',
    )

    imgui.SeparatorText('6-DOF Beden Pozasi (Kamera Hedepleme)')
    if imgui.Button('Beden Pozasi Rejimini Aktiv Et', imgui.Vec2(-1.0, 28.0)):
      self.mode = 'pose_hold'
      changed = True

    r_ch, self.pose_roll_deg = imgui.SliderFloat(
        'Roll / Yana Eyilme (deg)', self.pose_roll_deg, -16.0, 16.0
    )
    p_ch, self.pose_pitch_deg = imgui.SliderFloat(
        'Pitch / On-Arxa Eyilme (deg)', self.pose_pitch_deg, -16.0, 16.0
    )
    y_ch, self.pose_yaw_deg = imgui.SliderFloat(
        'Yaw / Burulma (deg)', self.pose_yaw_deg, -14.0, 14.0
    )
    h_ch, self.pose_height_off = imgui.SliderFloat(
        'Hundurluk Deyisimi (m)', self.pose_height_off, -0.08, 0.05
    )
    if r_ch or p_ch or y_ch or h_ch:
      self.mode = 'pose_hold'
      changed = True

    if imgui.Button('Pozani Sifirla', imgui.Vec2(180.0, 26.0)):
      self.pose_roll_deg = 0.0
      self.pose_pitch_deg = 0.0
      self.pose_yaw_deg = 0.0
      self.pose_height_off = 0.0
      self.mode = 'pose_hold'
      changed = True
    return changed

  def _draw_playground_tab(self) -> bool:
    changed = False
    imgui.SeparatorText('Qravitasiya Laboratoriyasi')
    g_btn = imgui.Vec2(99.0, 28.0)
    for idx, (label, g_val) in enumerate(GRAVITY_PRESETS):
      if idx > 0:
        imgui.SameLine()
      if imgui.Button(label, g_btn):
        self.gravity = g_val
        changed = True
    g_ch, self.gravity = imgui.SliderFloat(
        'Qravitasiya (m/s^2)', self.gravity, 1.5, 16.0
    )
    if g_ch:
      changed = True

    imgui.SeparatorText('Balans Iteleme Testi')
    _, self.push_force = imgui.SliderFloat(
        'Iteleme Quvvesi (N)', self.push_force, 20.0, 120.0
    )
    p_btn = imgui.Vec2(99.0, 28.0)
    for idx, (label, fx, fy) in enumerate((
        ('Sola Itele', 0.0, 1.0),
        ('Saga Itele', 0.0, -1.0),
        ('Ireli Itele', 1.0, 0.0),
        ('Geri Itele', -1.0, 0.0),
    )):
      if idx > 0:
        imgui.SameLine()
      if imgui.Button(label, p_btn):
        self.viewer.send_to_sim(
            user_messages.PushEvent(
                fx=fx * self.push_force,
                fy=fy * self.push_force,
                duration=0.16,
            )
        )

    imgui.SeparatorText('Interaktiv Top')
    b_btn = imgui.Vec2(134.0, 28.0)
    if imgui.Button('Qarsisina Qoy', b_btn):
      self.viewer.send_to_sim(user_messages.BallActionEvent(action='spawn_ahead'))
    imgui.SameLine()
    if imgui.Button('Robota At!', b_btn):
      self.viewer.send_to_sim(user_messages.BallActionEvent(action='throw_at_robot'))
    imgui.SameLine()
    if imgui.Button('Topu Qov!', b_btn):
      self.mode = 'chase_ball'
      changed = True
    return changed

  def _draw_camera_tab(self) -> bool:
    changed = False
    _, self.auto_focus_robot = imgui.Checkbox(
        'Avto-Fokus (Robotu Izle)', self.auto_focus_robot
    )
    imgui.SeparatorText('Esas Kamera Bucaqleri')
    cam_btn = imgui.Vec2(204.0, 28.0)
    for idx, (label, preset) in enumerate(CAM_PRESETS):
      if idx % 2 != 0:
        imgui.SameLine()
      if imgui.Button(label, cam_btn):
        self._pending_cam_preset = preset

    imgui.SeparatorText('Canli Goruntu Menbeyi')
    feed_btn = imgui.Vec2(99.0, 26.0)
    for idx, (label, cam_name) in enumerate(PREVIEW_FEEDS):
      if idx > 0:
        imgui.SameLine()
      if imgui.Button(label, feed_btn):
        self.cam_source = cam_name
        changed = True
    cam_ch, self.stream_camera = imgui.Checkbox('Canli Goruntu', self.stream_camera)
    imgui.SameLine()
    hud_ch, self.hud_overlay = imgui.Checkbox('Operator HUD', self.hud_overlay)
    if cam_ch or hud_ch:
      changed = True
    if self.stream_camera and self._cam_tex_id:
      imgui.Image(self._cam_tex_id, imgui.Vec2(320.0, 200.0))
    return changed

  def _draw_diagnostics_tab(self) -> None:
    self._ensure_histories()
    t = self.telemetry

    imgui.SeparatorText('IMU Suni Ufuq ve 4 Ayaq Yuk Balansi')
    self._draw_horizon(t.roll_deg, t.pitch_deg)
    imgui.SameLine()
    imgui.BeginGroup()
    gnd_col = imgui.Vec4(0.25, 0.92, 0.40, 1.0)
    air_col = imgui.Vec4(0.35, 0.80, 1.0, 1.0)
    contacts = t.foot_contacts if len(t.foot_contacts) == 4 else (False,) * 4
    forces = t.foot_forces_n if len(t.foot_forces_n) == 4 else (0.0,) * 4
    for foot_name, on_gnd, fn in zip(('FL', 'FR', 'RL', 'RR'), contacts, forces):
      imgui.TextColored(
          gnd_col if on_gnd else air_col,
          f'{foot_name}: {"YERDE" if on_gnd else "HAVADA"}',
      )
      imgui.SameLine()
      imgui.ProgressBar(
          min(1.0, max(0.0, fn / 120.0)),
          imgui.Vec2(205.0, 16.0),
          f'{fn:.0f} N',
      )
    imgui.EndGroup()

    imgui.SeparatorText('Canli Telemetriya Qrafikleri')
    self._draw_sparkline(
        f'Beden Hundurluyu: {t.base_height:.3f} m',
        list(self._hist_z),
        0.0,
        0.9,
        (0.25, 0.92, 0.55, 1.0),
    )
    self._draw_sparkline(
        f'Maks. Tork: {t.max_torque:.1f} Nm',
        list(self._hist_tau),
        0.0,
        46.0,
        (1.0, 0.65, 0.20, 1.0),
    )
    self._draw_sparkline(
        f'IMU Roll (mavi) / Pitch (sari): {t.roll_deg:+.1f} / {t.pitch_deg:+.1f} deg',
        list(self._hist_roll),
        -45.0,
        45.0,
        (0.30, 0.78, 1.0, 1.0),
        values2=list(self._hist_pitch),
        color2_rgba=(1.0, 0.85, 0.25, 1.0),
    )
    self._draw_sparkline(
        f'Elektrik Gucu: {t.power_watts:.0f} W  |  Batareya: {t.battery_pct:.1f}%',
        list(self._hist_power),
        0.0,
        450.0,
        (0.85, 0.45, 1.0, 1.0),
    )

    imgui.SeparatorText('Qara Qutu (CSV Qeydiyyat)')
    rec_label = (
        f'Dayandir ve Saxla (CSV) [{t.recorded_samples}]'
        if t.recording
        else 'Qeydiyyati Baslat (20 Hz CSV)'
    )
    if t.recording:
      imgui.PushStyleColor(imgui.Col.Button, imgui.Vec4(0.78, 0.18, 0.16, 1.0))
    if imgui.Button(rec_label, imgui.Vec2(-1.0, 28.0)):
      self.viewer.send_to_sim(user_messages.RecordingEvent(action='toggle'))
    if t.recording:
      imgui.PopStyleColor()
    if t.last_log_path:
      imgui.TextWrapped(f'Son fayl: {t.last_log_path}')

    imgui.SeparatorText('12 Motor Canli Cedveli')
    tflags = int(imgui.TableFlags.Borders) | int(imgui.TableFlags.RowBg)
    if imgui.BeginTable('MotorsTable', 4, tflags):
      try:
        imgui.TableSetupColumn('Motor')
        imgui.TableSetupColumn('Tork (Nm)')
        imgui.TableSetupColumn('Yuk %')
        imgui.TableSetupColumn('Temp (C)')
        imgui.TableHeadersRow()
        torques = t.joint_torques if len(t.joint_torques) == 12 else (0.0,) * 12
        temps = t.joint_temps_c if len(t.joint_temps_c) == 12 else (32.0,) * 12
        for i in range(12):
          imgui.TableNextRow()
          imgui.TableNextColumn()
          imgui.TextUnformatted(JOINT_LABELS_AZ[i])
          imgui.TableNextColumn()
          imgui.TextUnformatted(f'{torques[i]:+.1f}')
          load_pct = min(100.0, abs(torques[i]) / JOINT_PEAK_NM[i] * 100.0)
          lcol = (
              imgui.Vec4(1.0, 0.30, 0.25, 1.0)
              if load_pct >= 80.0
              else (
                  imgui.Vec4(1.0, 0.78, 0.20, 1.0)
                  if load_pct >= 55.0
                  else imgui.Vec4(0.30, 0.92, 0.45, 1.0)
              )
          )
          imgui.TableNextColumn()
          imgui.TextColored(lcol, f'{load_pct:.0f}%')
          imgui.TableNextColumn()
          tcol = (
              imgui.Vec4(1.0, 0.30, 0.25, 1.0)
              if temps[i] >= 65.0
              else imgui.Vec4(0.85, 0.92, 0.98, 1.0)
          )
          imgui.TextColored(tcol, f'{temps[i]:.1f} C')
      finally:
        imgui.EndTable()

    imgui.SeparatorText('Tehlukesizlik Saygaclari')
    imgui.TextUnformatted(
        f'Govde/Bas zerbesi: {t.body_floor_hits}  |  Oynaq cirpilmasi: {t.joint_stop_slams}'
    )
    imgui.TextUnformatted(
        f'Manie toqqusmasi: {t.obstacle_hits}  |  En yaxin manie: {t.nearest_obstacle_m:.2f} m'
    )
    imgui.TextUnformatted(
        f'Min. bas mesafesi: {t.min_head_z:.3f} m  |  Min. oynaq ehtiyati: {t.min_joint_margin_deg:+.1f} deg'
    )
    imgui.TextUnformatted(
        f'Pik ayaq quvvesi: {t.peak_foot_force_n:.0f} N  |  Pik G yuku: {t.peak_g_load:.1f} g'
    )
    imgui.TextUnformatted(
        f'Mesafe: {t.total_distance_m:.2f} m  |  Vaxt: {t.sim_time:.2f} san'
    )
    if imgui.Button('Saygaclari Sifirla', imgui.Vec2(190.0, 26.0)):
      self.viewer.send_to_sim(user_messages.ResetHealthEvent())

  def _draw_real_robot_tab(self) -> bool:
    changed = False
    t = self.telemetry
    ft = self.face_telemetry

    imgui.SeparatorText('Sim-to-Real Hazirliq Yoxlamasi')
    ok_col = imgui.Vec4(0.25, 0.92, 0.40, 1.0)
    bad_col = imgui.Vec4(1.0, 0.35, 0.30, 1.0)
    warn_col = imgui.Vec4(1.0, 0.78, 0.20, 1.0)
    checks = (
        ('Govde/Bas zerbesi = 0', t.body_floor_hits == 0, ok_col if t.body_floor_hits == 0 else bad_col),
        ('Manie toqqusmasi = 0', t.obstacle_hits == 0, ok_col if t.obstacle_hits == 0 else bad_col),
        ('Oynaq cirpilmasi = 0', t.joint_stop_slams == 0, ok_col if t.joint_stop_slams == 0 else bad_col),
        ('Oynaq ehtiyati >= 5 deg', t.min_joint_margin_deg >= 5.0, ok_col if t.min_joint_margin_deg >= 5.0 else warn_col),
        ('Uz AI modelleri hazir', ft.ready, ok_col if ft.ready else bad_col),
        ('Real tork limiti (16/30 Nm)', self.real_torque_cap, ok_col if self.real_torque_cap else warn_col),
    )
    for label, passed, col in checks:
      imgui.TextColored(col, f'[{"OK" if passed else "DIQQET"}] {label}')

    imgui.SeparatorText('Real Avadanliq Sazlamalari')
    cap_ch, self.real_torque_cap = imgui.Checkbox(
        'Real Tork Limiti (16/30 Nm - Real Go2 Profili)', self.real_torque_cap
    )
    safe_ch, self.safe_mode = imgui.Checkbox(
        'Tehlukesizlik Rejimi (Yixilma ve 75% Tork Qorumasi)', self.safe_mode
    )
    crouch_ch, self.crouch_offset = imgui.SliderFloat(
        'Beden Hundurluyu (rad)', self.crouch_offset, -0.20, 0.25
    )
    sh_ch, self.step_height = imgui.SliderFloat(
        'Addim Hundurluyu (m)', self.step_height, 0.04, 0.12
    )
    gf_ch, self.gait_freq = imgui.SliderFloat(
        'Addim Tezliyi (Hz)', self.gait_freq, 1.5, 3.0
    )
    kp_ch, self.kp = imgui.SliderFloat('PD Kp', self.kp, 20.0, 120.0)
    kd_ch, self.kd = imgui.SliderFloat('PD Kd', self.kd, 0.4, 4.0)
    if imgui.Button('Standartlara Qaytar', imgui.Vec2(190.0, 26.0)):
      self.crouch_offset = 0.0
      self.step_height = 0.095
      self.gait_freq = 2.2
      self.kp = 95.0
      self.kd = 1.2
      self.gravity = 9.81
      self.real_torque_cap = False
      changed = True

    imgui.SeparatorText('Real Go2 Qosulma Komandalari')
    imgui.TextWrapped('1) En tehlukesiz (Unitree SportClient zavod qorumasi):')
    imgui.InputText(
        '##cmd_sport',
        'python real_go2_adapter.py --backend sport --mode wave --iface eth0 --no-dry-run',
        imgui.InputTextFlags.ReadOnly,
    )
    imgui.TextWrapped('2) EDU xususi 500 Hz (9 qatli RealSafetyMonitor):')
    imgui.InputText(
        '##cmd_low',
        'python real_go2_adapter.py --backend lowlevel --mode wave --iface eth0 --no-dry-run',
        imgui.InputTextFlags.ReadOnly,
    )
    imgui.TextWrapped('3) Real kamera ile uz tanima ve salam:')
    imgui.InputText(
        '##cmd_face',
        'python real_go2_face_runner.py --source go2 --iface eth0 --no-dry-run',
        imgui.InputTextFlags.ReadOnly,
    )
    imgui.TextWrapped('4) Real Go2 4D LiDAR L1 yan-yana izleme + manie qorumasi:')
    imgui.InputText(
        '##cmd_follow',
        'python real_go2_face_runner.py --source go2 --iface eth0 --lidar-companion --follow-owner __any__ --follow-side right --no-dry-run',
        imgui.InputTextFlags.ReadOnly,
    )

    return changed or cap_ch or safe_ch or crouch_ch or sh_ch or gf_ch or kp_ch or kd_ch

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    if not self.window_open:
      return
    imgui.SetNextWindowSize(imgui.Vec2(465.0, 720.0), imgui.Cond.FirstUseEver)
    expanded, self.window_open = imgui.Begin(
        'Unitree Go2 - Pesekar Idareetme Merkezi###UnitreeGo2Window',
        self.window_open,
    )
    try:
      if not expanded:
        return

      t = self.telemetry
      if t.fall_protected:
        status_txt = 'YIXILMA QORUMASI'
        col = imgui.Vec4(1.0, 0.75, 0.15, 1.0)
      elif t.body_floor_hits > 0 or t.joint_stop_slams > 0:
        status_txt = 'XEBERDARLIQ'
        col = imgui.Vec4(1.0, 0.30, 0.25, 1.0)
      else:
        status_txt = 'TEHLUKESIZ'
        col = imgui.Vec4(0.20, 0.90, 0.30, 1.0)

      imgui.TextColored(col, f'[{status_txt}]')
      imgui.SameLine()
      imgui.TextUnformatted(f'{t.mode} ({t.active_trick})')
      imgui.SameLine()
      imgui.TextUnformatted(f'| Bat: {t.battery_pct:.0f}% ({t.power_watts:.0f}W)')
      if t.avoiding_obstacle:
        imgui.TextColored(
            imgui.Vec4(1.0, 0.78, 0.20, 1.0),
            f'[MANIE YAN KECIR: {t.nearest_obstacle_m:.2f} m]',
        )

      top_btn = imgui.Vec2(82.0, 28.0)
      if imgui.Button('Salto!', top_btn):
        self.mode = 'backflip'
        self.viewer.send_to_sim(user_messages.BackflipEvent())
      imgui.SameLine()
      if imgui.Button('Tullan!', top_btn):
        self.mode = 'jump'
        self.viewer.send_to_sim(user_messages.JumpEvent())
      imgui.SameLine()
      changed = False
      if imgui.Button('DAYAN', top_btn):
        changed = self._set_drive(0.0, 0.0, 0.0)
      imgui.SameLine()
      if imgui.Button('Sifirla', top_btn):
        self.viewer.send_to_sim(messages.ResetEvent(key=0))
      imgui.SameLine()
      if imgui.Button('Fokus', top_btn):
        self._pending_cam_preset = 'track_34'

      imgui.Separator()
      if imgui.BeginTabBar('Go2Tabs'):
        try:
          if imgui.BeginTabItem('Uz AI'):
            try:
              if self._draw_face_ai_tab():
                changed = True
            finally:
              imgui.EndTabItem()
          if imgui.BeginTabItem('Idareetme'):
            try:
              if self._draw_drive_tab():
                changed = True
            finally:
              imgui.EndTabItem()
          if imgui.BeginTabItem('Naviqasiya'):
            try:
              if self._draw_navigation_tab():
                changed = True
            finally:
              imgui.EndTabItem()
          if imgui.BeginTabItem('Sinaq'):
            try:
              if self._draw_playground_tab():
                changed = True
            finally:
              imgui.EndTabItem()
          if imgui.BeginTabItem('Kamera'):
            try:
              if self._draw_camera_tab():
                changed = True
            finally:
              imgui.EndTabItem()
          if imgui.BeginTabItem('Diaqnostika'):
            try:
              self._draw_diagnostics_tab()
            finally:
              imgui.EndTabItem()
          if imgui.BeginTabItem('Real Robot'):
            try:
              if self._draw_real_robot_tab():
                changed = True
            finally:
              imgui.EndTabItem()
        finally:
          imgui.EndTabBar()

      if changed:
        self._send_control()
    finally:
      imgui.End()
