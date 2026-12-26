"""Sim-to-Real face detection, recognition, and action trigger engine.

Uses OpenCV Zoo's YuNet (face detector) and SFace (face recognizer) ONNX models.
Zero MuJoCo imports so the exact same module runs inside MuJoCo Studio and on a
real Unitree Go2 companion computer.
"""

import dataclasses
import json
import os
import pathlib
import re
import threading
import time
from typing import Any

import cv2
import numpy as np

FACE_ACTION_CHOICES: tuple[str, ...] = (
    'none',
    'follow_owner',
    'dog_sit',
    'happy_wag',
    'wave',
    'bow',
    'dance',
    'pushup',
    'backflip',
    'jump',
    'spin360',
    'look_around',
    'stand',
)

DEFAULT_THRESHOLD = 0.49
DEFAULT_COOLDOWN_SEC = 5.0
YUNET_FILENAME = 'face_detection_yunet_2023mar.onnx'
SFACE_FILENAME = 'face_recognition_sface_2021dec.onnx'
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


@dataclasses.dataclass
class FaceVisionResult:
  """Output of processing a single RGB frame."""

  annotated_rgb: np.ndarray
  detected_count: int = 0
  recognized_name: str = ''
  similarity: float = 0.0
  triggered_action: str | None = None
  triggered_person: str | None = None
  owner_locked: bool = False
  owner_name: str = ''
  owner_similarity: float = 0.0
  owner_cx_norm: float = 0.5
  owner_h_norm: float = 0.0
  follow_vx: float = 0.0
  follow_vy: float = 0.0
  follow_vyaw: float = 0.0
  strangers_ignored: int = 0


def compute_follow_velocity(
    cx_norm: float,
    h_norm: float,
    target_cx: float = 0.50,
    target_h: float = 0.24,
) -> tuple[float, float, float]:
  """Maps normalized owner face position/size to safe (vx, vy, vyaw) velocity."""
  err_x = float(cx_norm) - float(target_cx)
  if abs(err_x) < 0.06:
    vyaw = 0.0
  else:
    vyaw = float(np.clip(-1.65 * err_x, -0.65, 0.65))

  err_h = float(target_h) - float(h_norm)
  if err_h > 0.035:
    vx = float(np.clip(2.8 * (err_h - 0.035), 0.12, 0.45))
  elif err_h < -0.055:
    vx = float(np.clip(2.2 * (err_h + 0.055), -0.22, -0.08))
  else:
    vx = 0.0

  if abs(err_x) > 0.24:
    vx *= 0.35
  return vx, 0.0, vyaw


def sanitize_person_name(raw_name: str) -> str:
  cleaned = re.sub(r'[^a-zA-Z0-9_-]', '', raw_name.strip()).lower()
  return cleaned


def _imread_unicode(path: pathlib.Path) -> np.ndarray | None:
  try:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
      return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
  except Exception:
    return None


def _imwrite_unicode(path: pathlib.Path, bgr: np.ndarray) -> bool:
  try:
    ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
      return False
    buf.tofile(str(path))
    return True
  except Exception:
    return False


def _person_from_stem(stem: str) -> str:
  base = re.sub(r'_\d+$', '', stem.strip())
  return sanitize_person_name(base)


class FaceVisionEngine:
  """Manages face embeddings, reaction rules JSON, and live frame matching."""

  def __init__(self, workspace_dir: str) -> None:
    self.workspace_dir = pathlib.Path(workspace_dir)
    self.models_dir = self.workspace_dir / 'models'
    self.faces_dir = self.workspace_dir / 'faces'
    self.rules_path = self.workspace_dir / 'face_rules.json'

    self.faces_dir.mkdir(parents=True, exist_ok=True)
    self.models_dir.mkdir(parents=True, exist_ok=True)

    self.threshold: float = DEFAULT_THRESHOLD
    self.cooldown_sec: float = DEFAULT_COOLDOWN_SEC
    self.unknown_action: str = 'none'
    self.actions: dict[str, str] = {}
    self.embeddings: dict[str, list[np.ndarray]] = {}
    self.sample_paths: dict[str, pathlib.Path] = {}

    self._detector: Any = None
    self._recognizer: Any = None
    self.ready: bool = False
    self.init_error: str = ''

    self._last_primary: str = ''
    self._streak_count: int = 0
    self._last_trigger_time: float = -1e9

    self._load_rules()
    self._init_models()
    if self.ready:
      self.reload_database()

  def _init_models(self) -> None:
    yunet_path = self.models_dir / YUNET_FILENAME
    sface_path = self.models_dir / SFACE_FILENAME
    if not yunet_path.exists() or not sface_path.exists():
      self.ready = False
      self.init_error = 'Missing YuNet/SFace ONNX model files in models/'
      return
    try:
      self._detector = cv2.FaceDetectorYN.create(
          str(yunet_path), '', (320, 200), 0.65, 0.3, 5000
      )
      self._recognizer = cv2.FaceRecognizerSF.create(str(sface_path), '')
      self.ready = True
      self.init_error = ''
    except Exception as exc:
      self.ready = False
      self.init_error = f'Failed to load face models: {exc}'

  def _load_rules(self) -> None:
    if not self.rules_path.exists():
      return
    try:
      raw = json.loads(self.rules_path.read_text(encoding='utf-8'))
      if isinstance(raw, dict):
        self.threshold = float(raw.get('threshold', DEFAULT_THRESHOLD))
        self.cooldown_sec = float(raw.get('cooldown_sec', DEFAULT_COOLDOWN_SEC))
        unk = str(raw.get('unknown_action', 'none'))
        self.unknown_action = unk if unk in FACE_ACTION_CHOICES else 'none'
        acts = raw.get('actions', {})
        if isinstance(acts, dict):
          self.actions = {
              str(k): (str(v) if str(v) in FACE_ACTION_CHOICES else 'none')
              for k, v in acts.items()
          }
    except Exception:
      pass

  def _save_rules(self) -> None:
    payload = {
        'threshold': round(float(self.threshold), 4),
        'cooldown_sec': round(float(self.cooldown_sec), 2),
        'unknown_action': self.unknown_action,
        'actions': dict(sorted(self.actions.items())),
    }
    try:
      self.rules_path.write_text(
          json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8'
      )
    except Exception:
      pass

  def _detect_faces(self, bgr: np.ndarray) -> np.ndarray | None:
    if not self.ready or self._detector is None:
      return None
    h, w = bgr.shape[:2]
    if h < 16 or w < 16:
      return None
    self._detector.setInputSize((w, h))
    _, faces = self._detector.detect(bgr)
    if faces is None or len(faces) == 0:
      return None
    return faces

  def _extract_feature(self, bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray:
    aligned = self._recognizer.alignCrop(bgr, face_row)
    return self._recognizer.feature(aligned)

  def _pick_largest_face(self, faces: np.ndarray) -> np.ndarray:
    areas = faces[:, 2] * faces[:, 3]
    return faces[int(np.argmax(areas))]

  def reload_database(self) -> tuple[int, int]:
    """Scans faces/ folder, rebuilds SFace embeddings, and updates rules."""
    if not self.ready:
      return 0, 0
    new_embs: dict[str, list[np.ndarray]] = {}
    new_samples: dict[str, pathlib.Path] = {}
    img_count = 0

    for entry in sorted(self.faces_dir.iterdir()):
      if not entry.is_file() or entry.suffix.lower() not in IMAGE_EXTS:
        continue
      person = _person_from_stem(entry.stem)
      if not person:
        continue
      bgr = _imread_unicode(entry)
      if bgr is None:
        continue
      faces = self._detect_faces(bgr)
      if faces is None:
        continue
      face = self._pick_largest_face(faces)
      feat = self._extract_feature(bgr, face)
      new_embs.setdefault(person, []).append(feat)
      new_samples.setdefault(person, entry)
      if person not in self.actions:
        self.actions[person] = 'wave'
      img_count += 1

    self.embeddings = new_embs
    self.sample_paths = new_samples
    # Keep action mappings for enrolled people cleanly synced.
    for person in list(self.actions.keys()):
      if person not in self.embeddings:
        self.actions.pop(person, None)
    self._save_rules()
    return len(self.embeddings), img_count

  def enroll_from_rgb(self, person_name: str, rgb: np.ndarray) -> tuple[bool, str]:
    """Saves the current RGB frame under faces/<name>.jpg if a face is found."""
    if not self.ready:
      return False, self.init_error or 'Face models not ready'
    clean_name = sanitize_person_name(person_name)
    if not clean_name:
      return False, 'Enter a valid name (letters/numbers)'
    if rgb is None or rgb.size == 0:
      return False, 'No camera frame available yet'

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    faces = self._detect_faces(bgr)
    if faces is None:
      return False, 'No face detected in frame'

    candidate = self.faces_dir / f'{clean_name}.jpg'
    idx = 2
    while candidate.exists():
      candidate = self.faces_dir / f'{clean_name}_{idx}.jpg'
      idx += 1

    if not _imwrite_unicode(candidate, bgr):
      return False, 'Failed to save image to faces/'

    if clean_name not in self.actions:
      self.actions[clean_name] = 'wave'
    self.reload_database()
    return True, f'Enrolled {clean_name} ({candidate.name})!'

  def set_person_action(self, person: str, action: str) -> None:
    if action not in FACE_ACTION_CHOICES:
      return
    if person == '__unknown__':
      self.unknown_action = action
    else:
      self.actions[person] = action
    self._save_rules()

  def set_thresholds(self, threshold: float, cooldown_sec: float) -> None:
    self.threshold = float(np.clip(threshold, 0.20, 0.80))
    self.cooldown_sec = float(np.clip(cooldown_sec, 0.5, 30.0))
    self._save_rules()

  def delete_person(self, person: str) -> tuple[bool, str]:
    removed = 0
    for entry in list(self.faces_dir.iterdir()):
      if not entry.is_file() or entry.suffix.lower() not in IMAGE_EXTS:
        continue
      if _person_from_stem(entry.stem) == person:
        try:
          entry.unlink()
          removed += 1
        except Exception:
          pass
    self.actions.pop(person, None)
    self.reload_database()
    return removed > 0, f'Removed {person} ({removed} photos)'

  def get_rules_snapshot(self) -> tuple[tuple[str, str], ...]:
    items = [(p, self.actions.get(p, 'wave')) for p in sorted(self.embeddings.keys())]
    return tuple(items)

  def _match_feature(self, feat: np.ndarray) -> tuple[str, float]:
    best_name = 'Unknown'
    best_score = -1.0
    for person, feat_list in self.embeddings.items():
      for ref_feat in feat_list:
        score = float(
            self._recognizer.match(
                feat, ref_feat, cv2.FaceRecognizerSF_FR_COSINE
            )
        )
        if score > best_score:
          best_score = score
          best_name = person
    if best_score >= self.threshold:
      return best_name, best_score
    return 'Unknown', max(0.0, best_score)

  def process_rgb(
      self,
      rgb: np.ndarray,
      now_sec: float,
      auto_react: bool = True,
      follow_owner: str = '',
      target_cx: float = 0.50,
      target_h: float = 0.24,
  ) -> FaceVisionResult:
    """Detects & recognizes faces, triggers actions, and tracks enrolled owner only."""
    if not self.ready or rgb is None or rgb.size == 0:
      return FaceVisionResult(annotated_rgb=rgb)

    frame_h, frame_w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    annotated = bgr.copy()
    faces = self._detect_faces(bgr)

    if faces is None:
      self._last_primary = ''
      self._streak_count = 0
      return FaceVisionResult(annotated_rgb=rgb.copy(), detected_count=0)

    primary_area = -1.0
    primary_name = ''
    primary_score = 0.0
    owner_locked = False
    owner_name = ''
    owner_score = -1.0
    owner_cx_norm = 0.5
    owner_h_norm = 0.0
    strangers_ignored = 0
    follow_active = bool(follow_owner)

    for row in faces:
      x, y, w, h = int(row[0]), int(row[1]), int(row[2]), int(row[3])
      feat = self._extract_feature(bgr, row)
      label, score = self._match_feature(feat)

      area = float(max(0, w) * max(0, h))
      if area > primary_area:
        primary_area = area
        primary_name = label
        primary_score = score

      is_owner_match = (
          follow_active
          and label != 'Unknown'
          and (follow_owner == '__any__' or label == follow_owner)
      )
      if is_owner_match:
        if score > owner_score:
          owner_locked = True
          owner_name = label
          owner_score = score
          owner_cx_norm = (x + 0.5 * w) / max(1.0, float(frame_w))
          owner_h_norm = h / max(1.0, float(frame_h))
        color = (50, 255, 90)
        thickness = 3
        text = f'SAHIB: {label} ({score:.2f})'
        cx_i, cy_i = int(x + 0.5 * w), int(y + 0.5 * h)
        cv2.line(annotated, (cx_i - 8, cy_i), (cx_i + 8, cy_i), color, 1)
        cv2.line(annotated, (cx_i, cy_i - 8), (cx_i, cy_i + 8), color, 1)
      elif follow_active:
        strangers_ignored += 1
        color = (0, 140, 255)
        thickness = 2
        text = f'YAD/IGNORE ({score:.2f})'
      else:
        color = (60, 230, 110) if label != 'Unknown' else (0, 190, 255)
        thickness = 2
        text = f'{label} ({score:.2f})'

      cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
      for lm_i in range(5):
        lx = int(row[4 + 2 * lm_i])
        ly = int(row[5 + 2 * lm_i])
        cv2.circle(annotated, (lx, ly), 2, color, -1)

      cv2.putText(
          annotated,
          text,
          (max(2, x), max(14, y - 6)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.44,
          color,
          1,
          cv2.LINE_AA,
      )

    follow_vx = follow_vy = follow_vyaw = 0.0
    if owner_locked:
      follow_vx, follow_vy, follow_vyaw = compute_follow_velocity(
          owner_cx_norm, owner_h_norm, target_cx=target_cx, target_h=target_h
      )

    if primary_name == self._last_primary:
      self._streak_count += 1
    else:
      self._last_primary = primary_name
      self._streak_count = 1

    triggered_action: str | None = None
    triggered_person: str | None = None
    if auto_react and self._streak_count >= 2:
      if now_sec < self._last_trigger_time:
        self._last_trigger_time = -1e9
      if now_sec - self._last_trigger_time >= self.cooldown_sec:
        action = (
            self.unknown_action
            if primary_name == 'Unknown'
            else self.actions.get(primary_name, 'none')
        )
        if action and action != 'none':
          triggered_action = action
          triggered_person = primary_name
          self._last_trigger_time = now_sec

    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return FaceVisionResult(
        annotated_rgb=annotated_rgb,
        detected_count=int(len(faces)),
        recognized_name=primary_name,
        similarity=primary_score,
        triggered_action=triggered_action,
        triggered_person=triggered_person,
        owner_locked=owner_locked,
        owner_name=owner_name,
        owner_similarity=(owner_score if owner_locked else 0.0),
        owner_cx_norm=owner_cx_norm,
        owner_h_norm=owner_h_norm,
        follow_vx=follow_vx,
        follow_vy=follow_vy,
        follow_vyaw=follow_vyaw,
        strangers_ignored=strangers_ignored,
    )


class WebcamGrabber:
  """Non-blocking background thread grabbing RGB frames from laptop webcam."""

  def __init__(self, device_index: int = 0) -> None:
    self.device_index = device_index
    self._lock = threading.Lock()
    self._frame_rgb: np.ndarray | None = None
    self._running = False
    self._thread: threading.Thread | None = None
    self.active = False

  def start(self) -> bool:
    if self._running:
      return self.active
    self._running = True
    self._thread = threading.Thread(target=self._loop, daemon=True)
    self._thread.start()
    return True

  def _loop(self) -> None:
    cap = None
    try:
      if os.name == 'nt':
        cap = cv2.VideoCapture(self.device_index, cv2.CAP_DSHOW)
      if cap is None or not cap.isOpened():
        if cap is not None:
          cap.release()
        cap = cv2.VideoCapture(self.device_index)
      if not cap.isOpened():
        self.active = False
        return
      self.active = True
      while self._running:
        ok, bgr = cap.read()
        if not ok or bgr is None:
          time.sleep(0.03)
          continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with self._lock:
          self._frame_rgb = rgb
        time.sleep(0.02)
    except Exception:
      self.active = False
    finally:
      self.active = False
      if cap is not None:
        try:
          cap.release()
        except Exception:
          pass

  def get_latest_rgb(self) -> np.ndarray | None:
    with self._lock:
      return None if self._frame_rgb is None else self._frame_rgb.copy()

  def stop(self) -> None:
    self._running = False
    if self._thread is not None:
      self._thread.join(timeout=1.0)
      self._thread = None
    self.active = False
    with self._lock:
      self._frame_rgb = None
