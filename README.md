# Unitree Go2 AI Companion — Sim-to-Real Platforma

**MuJoCo 4.1.0 / MuJoCo Studio** üzərində qurulmuş **Unitree Go2** üçün tam **Sim-to-Real** platforma: təbii it biomexanikası, sahibə kilidlənən üz tanıma (**YuNet + SFace ONNX**), **360° 4D LiDAR L1** (`rt/utlidar/cloud`) yan-yana izləmə, **CBF maneədən yayınma**, **7 bölməli Azərbaycan dilində** idarəetmə mərkəzi və real **Unitree Go2 EDU** üçün **9 qatlı təhlükəsizlik qoruması**.

> **Əsas prinsip:** Simulyasiyada işləyən əsas modullar (`go2_controller.py`, `face_vision.py`, `go2_lidar_tracker.py`, `real_safety.py`) **MuJoCo-dan tamamilə müstəqildir** — eyni kod bazası birbaşa real Unitree Go2 EDU-nun Linux/Jetson Orin kompüterinə köçürülüb işlədilə bilir.

---

## Arxitektura (Sim-to-Real)

```mermaid
flowchart LR
    subgraph SIM["MuJoCo Studio Simulyasiyasi"]
        SP["sim_plugin.py<br/>(Fizika, 3D Sahib/Yad, HUD, CSV)"]
        VP["viewer_plugin.py<br/>(7-Tab Azerbaycan Paneli)"]
        MSG["messages.py<br/>(Snapshot / Event)"]
        SP <--> MSG <--> VP
    end

    subgraph CORE["Paylasilan Sim-to-Real Nuve (0 MuJoCo asililigi)"]
        CTRL["go2_controller.py<br/>(IK, dog_natural, CBF, hiyleler)"]
        VIS["face_vision.py<br/>(YuNet + SFace ONNX)"]
        LID["go2_lidar_tracker.py<br/>(4D LiDAR L1 + Ego-Motion)"]
        SAFE["real_safety.py<br/>(9 Qatli Qoruma)"]
    end

    subgraph REAL["Real Unitree Go2 EDU (SDK2)"]
        ADP["real_go2_adapter.py<br/>(SportClient / 500 Hz LowCmd)"]
        RUN["real_go2_face_runner.py<br/>(VideoClient + rt/utlidar/cloud + ObstaclesAvoidClient)"]
    end

    SP --> CTRL
    SP --> VIS
    SP --> SAFE
    ADP --> CTRL
    ADP --> SAFE
    RUN --> VIS
    RUN --> LID
    RUN --> SAFE
    LID --> CTRL
```

---

## Əsas İmkanlar

### 1. Təbii İt Biomexanikası (`go2_controller.py`)
- **`dog_natural` (`Tebii It` — standart yeriş):**
  - Fasiləsiz fazalı, sürətə uyğunlaşan addım ritmi (`1.80–2.55 Hz`) və addım hündürlüyü (`0.055–0.105 m`).
  - Dönərkən yüngül gövdə əyilməsi (*banking*), ön sinənin dik duruşu, yumşaq pəncə qaldırma əyrisi (`sin^1.35`).
- **Canlı duruş (`stand`):**
  - Heykəl kimi donmaq əvəzinə incə nəfəs alma (`0.38 Hz`) və yumşaq çəki dəyişməsi (`0.18 Hz`).
- **Canlı it davranış dövrü (`companion_walk`):**
  1. **`sevinir!` (`happy_wag`, `1.35 s`):** `head_cam` sahibi ilk dəfə təsdiqləyən kimi sürətli quyruq bulayır və ön pəncələrini ritmik döyür (*tippy-taps*).
  2. **`yaninda gedir` / `manie yan kecir`:** çiyin-çiyinə / 1 addım geridə (`~0.54–0.69 m`), sahibin sürətinə feedforward uyğunlaşma ilə eyni istiqamətdə gedir.
  3. **`sahibe baxir` (`1.65 s`):** sahib dayananda yanında dayanıb başını sahib tərəfə əyir, yumşaq quyruq bulayır.
  4. **`yaninda oturdu` (`dog_sit`):** sahib dayanmağa davam etsə, yanında ön sinəsi dik, arxası aşağı, nəfəs alıb quyruq bulayaraq oturur; sahib yeriyən kimi dərhal qalxır.
- **Hiylələr və akrobatika (hamısı `0` bədən/baş zərbəsi, `0` oynaq limitinə çırpılma):**
  - `wave` (3 mərhələli balanslı salam vermə, pəncə `0.20–0.46 m` qalxır), `bow` (oynaq baş əymə), `dance` (rəqs), `pushup` (jim), `look_around` (ətrafa baxma), `inspect_360` (360° kamera skanı), `pose_hold` (6-DOF bədən pozası), `trot`, `crawl` (4-addımlı sabit yürüş), `high_step`, `lie_down` (yumşaq yatma), `jump` və IMU-izləməli `backflip` (360° salto).
- **Avtonom missiyalar:** `companion_walk`, `follow_owner`, `goto_target` (waypoint), `chase_ball`, `patrol`, `figure8`, `spin360`, `walk_salto`, `showtime` (`5.0 s` mərhələ + `0.75 s` ayağa düzəlmə fasiləsi).

### 2. Sahibə Kilidlənən Üz Tanıma (`face_vision.py`)
- **OpenCV Zoo `YuNet` (`face_detection_yunet_2023mar.onnx`)** + **`SFace` (`face_recognition_sface_2021dec.onnx`)** ONNX modelləri (GPU təlimi lazım deyil, **1 saniyəyə** yeni üz öyrənir).
- Sərtləşdirilmiş kosinus oxşarlığı həddi: **`0.49`** (yad insanlara **0 yalançı kilid**).
- `faces/` qovluğu və `face_rules.json` ilə daimi yaddaş; eyni adam üçün bir neçə şəkil (`ilhami_1.jpg`, `ilhami_2.jpg`) avtomatik birləşir.
- `follow_owner` rejimində yalnız seçilmiş/öyrədilmiş sahib **`SAHIB: <ad>`** kimi yaşıl qalın çərçivə ilə kilidlənir; yad insanlar **`YAD/IGNORE`** kimi işarələnib ignor edilir.

### 3. Təsadüfi İnsan Simulyasiyası və 360° 4D LiDAR L1 İzləmə
- **`RandomHumanWalker` (`sim_plugin.py`):** 3D sahib (`demo_sahib`, mavi gödəkcə / yaşıl halqa) və yad insan (`demo_yad`, qırmızı gödəkcə / narıncı halqa) təsadüfi istiqamətlərə dönür, sürətini dəyişir (`0.22–0.34 m/s`), dönərkən yavaşıyır və `1.8–3.4 s` fasilələr verir.
- **360° 4D LiDAR L1 (`go2_lidar_tracker.py`):**
  - `rt/utlidar/cloud` `PointCloud2_` paketlərini sürətli NumPy `(N, 3)` massivə çevirir (`NaN`/sonsuz nöqtələr süzülür).
  - Döşəməni (`z < 0.18 m`), tavanı (`z > 1.55 m`) və Go2-nin öz gövdəsini **düzbucaqlı maska (`±0.34 m × ±0.18 m`)** ilə çıxarır (yanında dayanan sahibin ayağı kor zonada itmir!).
  - 8-qonşuluqlu BFS 2D klasterləmə ilə ön kameranın təsdiqlədiyi **LiDAR klasterini kilidləyir**.
  - **Ego-motion kompensasiyası (`robot_twist`)** + qısa örtülmələr üçün *coasting* sayəsində robot dönərkən və ya irəli gedərkən klaster itmir.
  - LiDAR watchdog (`0.40 s`) və itirilmiş sahib avtomatik kilid açılması (`1.50 s`).

### 4. Maneələrdən Yayınma (`CBF` + Unitree `ObstaclesAvoidClient`)
- **`cbf_avoid_obstacles_world(...)`:** bütün sütun, divar, top və yad insanların ətrafında qoruma halqası qurur (`clearance = 0.68–0.76 m`), maneəyə gedən sürət komponentini kəsib hamar tangensial trayektoriya ilə yanından ötür.
- Real Go2 EDU-da əlavə olaraq Unitree-nin daxili **`ObstaclesAvoidClient`** modulu dəstəklənir (`--use-unitree-avoid`).

### 5. 7 Bölməli Azərbaycan Dilində MuJoCo Studio Paneli (`viewer_plugin.py`)
MuJoCo Studio-nun daxili şriftində `ə/Ə` hərfləri olmadığı üçün bütün düymə və başlıqlar qırıq `?` simvolu olmadan təmiz **ASCII Azərbaycan** latınında yazılıb:

| Bölmə (Tab) | Funksiyalar |
| --- | --- |
| **`Uz AI`** | Üz AI aktivləşdirmə, `Robot Kamerasi` / `Noutbuk Kamerasi`, canlı `320×200` görüntü, yeni üz öyrətmə (`Cek ve Oyret`), `faces/` yeniləmə, `Uz -> Hereket Qaydalari`, 3D lövhə, `3D Sahib ile Yan-Yana Simulyasiya`, `Sahibi Izlemeye Basla`, `Sag / Sol / Arxasinda`, `Manielerden Yayinma`, `Tesadufi Insan Hereketi`. |
| **`Idareetme`** | 4 yeriş növü (`Tebii It`, `Trot`, `Crawl`, `Yuksek Addim`), teleop pultu, sürət seçimləri, avto-missiyalar və bütün hiylələr (`It Kimi Otur`, `Sevinc`, `Salam Ver`, `Bas Ey`, `Reqs Et`, `Jim`, `Yumsaq Yat` və s.). |
| **`Naviqasiya`** | Avtonom `Waypoint` nöqtəyə getmə (3D yaşıl hədəf halqası + 4 stansiya + canlı məsafə) və 6-DOF bədən pozası (`Roll`, `Pitch`, `Yaw`, `Hundurluk`). |
| **`Sinaq`** | Qravitasiya laboratoriyası (`Yer`, `Mars`, `Ay`, `Agir`), balans itələmə testi (`20–120 N`), interaktiv top (`Qarsisina Qoy`, `Robota At!`, `Topu Qov!`). |
| **`Kamera`** | Avto-fokus, 6 izləmə kamera bucağı, 4 canlı görüntü mənbəyi, operator HUD overlay. |
| **`Diaqnostika`** | IMU süni üfüq, 4 ayaq yük balansı (Nyuton), 4 canlı ossilloqraf qrafiki (`Hundurluk`, `Maks. Tork`, `Roll/Pitch`, `Guc/Batareya`), 12 motor cədvəli (`Tork`, `Yuk %`, `Temp °C`), **20 Hz CSV Qara Qutu qeydiyyatı** (`go2_logs/`), təhlükəsizlik sayğacları. |
| **`Real Robot`** | Canlı Sim-to-Real hazırlıq yoxlaması, **`Real Tork Limiti (16/30 Nm)`** rejimi, PD sazlamaları və kopyalamağa hazır real Go2 komandaları. |

### 6. Real Avadanlıq üçün 9 Qatlı Təhlükəsizlik (`real_safety.py`)
1. **Default `--dry-run`:** təsadüfi işə salma zamanı fiziki motorlar hərəkət etmir.
2. **Default `--backend sport`:** Unitree-nin öz zavod balansı, IMU və termal qoruması 100% aktiv qalır.
3. **Riskli tryuk bloklanması:** `backflip`, `jump`, `walk_salto` real robotda və üz qaydalarında bloklanıb (`--allow-high-risk-stunts` tələb olunur; üz qaydasında təhlükəsiz `wave`-ə qaytarılır).
4. **Watchdog (`120 ms`):** `rt/lowstate` siqnalı kəsilsə dərhal yumşaq damping (`ESTOP_DAMP`).
5. **Yıxılma / əyilmə kəsicisi (`42°` / `up_z < 0.55`):** aşma riskində avtomatik `ESTOP_DAMP`.
6. **Termal və batareya qoruması:** `65°C` xəbərdarlıq, `75°C` və ya batareya `< 15%` olduqda avtomatik yerə yatıb dayanma (`PARK_AND_STOP`).
7. **Oynaq və maneə qoruması:** fiziki limitlərdən **`4.6°` (`0.08 rad`)** içəridə yumşaq stop, `NaN`/sensor xətası yoxlaması, **`0.55 rad`** izləmə xətasında (ayaq ilişməsi) avtomatik dayanma.
8. **Sürət və tork limitləri:** `SportClient` daxili limitləri (`vx ≤ 0.50`, `vy ≤ 0.30`, `vyaw ≤ 0.60`); `lowlevel` rejimdə `kp ≤ 75` (default `60.0`), `kd ∈ [1.8, 8.0]` (default `2.5`), təhlükəsiz tork limiti **`16 / 30 Nm`** (~65% pik).
9. **`SingleInstanceLock` + yerə düşmədən park:** eyni anda iki skriptin motor şininə qoşulması bloklanır; `Ctrl+C` / `SIGTERM` zamanı kosinus interpolasiya ilə **`q_cur → HOME_Q → LIE_DOWN_Q → damp`** icra edilir.

---

## Layihə Strukturu

| Fayl / Qovluq | Təyinat |
| --- | --- |
| `go2_controller.py` | 12-DOF analitik IK, `dog_natural` / `trot` / `crawl` / `high_step`, CBF maneədən yayınma, canlı it pozaları və akrobatika (MuJoCo-dan asılı deyil). |
| `face_vision.py` | `YuNet` + `SFace` üz tanıma mühərriki, `face_rules.json` idarəetməsi, `compute_follow_velocity` və `WebcamGrabber`. |
| `go2_lidar_tracker.py` | Real Go2 **4D LiDAR L1 (`rt/utlidar/cloud`)** `PointCloud2_` oxuma, 2D BFS klasterləmə, düzbucaqlı gövdə maskası, ego-motion izləyici və `ObstaclesAvoidClient` inteqrasiyası. |
| `real_safety.py` | Real robot üçün 9 qatlı təhlükəsizlik monitoru (`RealSafetyMonitor`, `SingleInstanceLock`, `LIE_DOWN_Q`, `cosine_interpolate`). |
| `real_go2_adapter.py` | Real Unitree Go2 qoşulma adapteri (`--backend sport` və EDU `--backend lowlevel`). |
| `real_go2_face_runner.py` | Real Go2 / webcam üçün üz tanıma reaksiyaları, `--follow-owner` və `--lidar-companion` icraçısı. |
| `sim_plugin.py` | MuJoCo Studio simulyasiya plagini (səhnə, 5 kamera, `RandomHumanWalker`, 3D sahib/yad avatarları, termal/batareya modeli, HUD, 20 Hz CSV qeydiyyat). |
| `viewer_plugin.py` | 7 bölməli Azərbaycan dilində Dear ImGui idarəetmə mərkəzi. |
| `messages.py` | `sim_plugin.py` və `viewer_plugin.py` arasında `Snapshot` / `Event` mesaj sxemləri. |
| `run_desktop_window.py` | Layihəni ayrıca masaüstü MuJoCo pəncərəsində açmaq üçün sadə skript. |
| `face_rules.json` | Üz → hərəkət qaydaları və oxşarlıq/gözləmə ayarları. |
| `faces/` | Öyrədilən üz şəkilləri (demo üçün `demo_sahib.jpg` daxildir). |
| `models/` | `YuNet` + `SFace` ONNX modelləri və demo yad portreti (`demo_yad.jpg`). |
| `unitree_go2/` | Rəsmi `mujoco_menagerie/unitree_go2` 3D modeli (`go2.xml`, `scene.xml`, `assets/`). |
| `requirements.txt` | Python asılılıqları. |

---

## Quraşdırma və İşə Salma

### 1. Repozitoriyanı klonlayın
```bash
git clone https://github.com/Muzaqil555/unitree-go2-ai-companion.git
cd unitree-go2-ai-companion
```

### 2. Virtual mühit yaradın və paketləri quraşdırın
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Simulyasiyanı işə salın
**Ayrıca masaüstü pəncərədə (`run_desktop_window.py`):**
```powershell
# Windows-da OpenBLAS yaddaş xətasının qarşısını almaq üçün:
$env:OPENBLAS_NUM_THREADS = '1'
python run_desktop_window.py
```

**MuJoCo Studio Web Viewer ilə:**
```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python -m mujoco.studio --workspace_dir=.
```
*(və ya Antigravity MuJoCo Studio sidecar-ı vasitəsilə `studiod.py` ilə birbaşa yan paneldə açılır.)*

---

## Yeni Üz Öyrətmək

### Üsul A — Kamera (Webcam) ilə paneldən
1. **`Uz AI`** bölməsini açın və **`Noutbuk Kamerasi`** düyməsini basın.
2. **`Sexsin Adi`** xanasına ad yazın (məsələn: `ilhami`).
3. Kameraya baxıb **`Cek ve Oyret`** düyməsini basın (daha yüksək dəqiqlik üçün fərqli bucaqlardan 2–3 dəfə çəkin).
4. **`Uz -> Hereket Qaydalari`** siyahısından həmin şəxs üçün reaksiya seçin (`Salam Ver`, `It Kimi Otur`, `Sevinc (Quyruq Bulama)` və s.).
5. Demo şəkli istəmirsinizsə `demo_sahib` yanındakı **`Sil`** düyməsini basın.

### Üsul B — Hazır foto ilə (`faces/` qovluğu)
1. Aydın üz şəklini `faces/` qovluğuna `ilhami_1.jpg`, `ilhami_2.jpg` kimi əlavə edin (sondakı `_1`, `_2` avtomatik silinir).
2. Paneldə **`faces/ Qovlugunu Yenile`** düyməsini basın.

> **Məxfilik qeydi:** Öz şəxsi şəkillərinizi `faces/` qovluğuna əlavə edərkən Public GitHub-a push etməzdən əvvəl onları `.gitignore`-a əlavə etməyiniz tövsiyə olunur.

---

## Real Unitree Go2 EDU-da İstifadə

> **Qeyd:** Rəsmi `unitree_sdk2py` (kamera + 4D LiDAR L1 + `SportClient` + `LowCmd`) **Unitree Go2 EDU** modelində tam açıqdır. Paketləri robotun Linux (Jetson Orin) kompüterində və ya Ethernet ilə qoşulmuş Ubuntu noutbukda quraşdırın (`https://github.com/unitreerobotics/unitree_sdk2_python`).

### 1. Motorları tərpətmədən offline LiDAR + Face-ID sınağı
```bash
python real_go2_face_runner.py --lidar-companion --dry-run --dry-run-lidar-sim --follow-side right --max-frames 12
```

### 2. Real kameradan və LiDAR-dan `--dry-run` oxuma testi
```bash
python real_go2_face_runner.py --source go2 --iface eth0 --lidar-companion --follow-owner ilhami --dry-run
```

### 3. Zavod qorumalı salam testi (`SportClient` — ən təhlükəsiz)
```bash
python real_go2_adapter.py --backend sport --mode wave --iface eth0 --no-dry-run
```

### 4. Real 4D LiDAR L1 ilə yan-yana gəziş + maneədən yayınma
```bash
python real_go2_face_runner.py --source go2 --iface eth0 --lidar-companion --follow-owner ilhami --follow-side right --no-dry-run
```

### 5. EDU xüsusi 500 Hz `lowlevel` nəzarət (9 qatlı `RealSafetyMonitor`)
```bash
python real_go2_adapter.py --backend lowlevel --mode wave --iface eth0 --no-dry-run
```

*(İstənilən an **`Ctrl+C`** basdıqda robot `StopMove() → StandDown()` və ya `lowlevel` rejimdə kosinus interpolasiya ilə yumşaq yerə yatıb dayanır.)*

---

## Təsdiqlənmiş Test Nəticələri

### MuJoCo Fizika və Təbii İt Biomexanikası (`bad` = pəncədən kənar yerə dəymə, `slams` = oynaq limitinə çırpılma)
| Rejim / Ssenari | `bad` | `slams` | `fp` | Min. limit ehtiyatı | Qeyd |
| --- | ---: | ---: | ---: | ---: | --- |
| `wave` (salam vermə) | 0 | 0 | 0 | `14.3°` | Ön sağ pəncə `0.200–0.462 m` |
| `bow` / `dance` / `pushup` / `look_around` | 0 | 0 | 0 | `16.9°–25.0°` | Hamısı tam IK əsaslı |
| `dog_sit` (it kimi oturma) | 0 | 0 | 0 | `8.8°` | Nəfəs + quyruq bulama + baş əymə |
| `happy_wag` (sevincli qarşılama) | 0 | 0 | 0 | `27.4°` | Ön pəncə *tippy-taps* + quyruq |
| `stand` (canlı duruş) | 0 | 0 | 0 | `40.8°` | Nəfəs alma + çəki dəyişməsi |
| `dog_natural` (düz / dönmə) | 0 | 0 | 0 | `29.0°–30.3°` | Sürətə uyğun ritm + *banking* |
| `showtime` (25 s ardıcıllıq) | 0 | 0 | 0 | `14.3°` | `5.0 s` + `0.75 s` bərpa fasiləsi |
| `backflip` / `jump` | 0 | 0 | — | `5.2°` / `24.1°` | `max_z = 0.816 m` / `0.434 m` |
| `companion_walk` (45 s, `seed=42`) | 0 | 0 | 0 | `23.0°` | `pylon=0, ball=0`, orta məsafə `0.69 m`, bütün 4 canlı it mərhələsi keçdi |
| `companion_walk` (45 s, `seed=777`) | 0 | 0 | 0 | — | `4` təsadüfi nöqtə, `9.2 m`, `pylon=0, ball=0` |

### Real 4D LiDAR L1 və Təhlükəsizlik Testləri
| Test | Nəticə |
| --- | --- |
| `go2_lidar_tracker.py` unit testləri | **6/6 KEÇDİ** (`PointCloud2`, 2D klasterləmə, Face-ID→LiDAR, 360° izləmə, CBF yayınma, watchdog) |
| 4D LiDAR + `RandomHumanWalker` (3 × 20 s) | `seed=99 / 42 / 777` → **`unlocked = 0 / 200`**, orta məsafə `0.56–0.60 m` |
| `real_safety.py` unit testləri | **9/9 təhlükəsizlik qatı KEÇDİ** (`LIE_DOWN_Q → HOME_Q → wave → LIE_DOWN_Q → damp`: `slams=0, aborts=0`) |
| `face_vision.py` sahib / yad ayırd etmə (`th=0.49`) | Sahib: `sim = 1.000` (Kilid) · Yad (birbaşa): `sim = 0.474` (Rədd) · Yad (3D `head_cam`): `sim = 0.321` (Rədd) |

---

## Mənbələr və Lisenziya

- **Unitree Go2 3D modeli (`unitree_go2/`):** [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`BSD-3-Clause`, bax: `unitree_go2/LICENSE`).
- **Üz tanıma ONNX modelləri (`models/`):** [OpenCV Zoo — YuNet & SFace](https://github.com/opencv/opencv_zoo).
- **Fizika mühərriki:** [MuJoCo & MuJoCo Studio](https://github.com/google-deepmind/mujoco).
