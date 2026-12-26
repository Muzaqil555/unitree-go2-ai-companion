<div align="center">

# 🐕 Unitree Go2 AI Companion — Sim-to-Real Platforma

**MuJoCo 4.1.0 / MuJoCo Studio** üzərində qurulmuş **Unitree Go2** üçün tam **Sim-to-Real** platforma:  
təbii it biomexanikası · sahibə kilidlənən üz tanıma (**YuNet + SFace ONNX**) · **360° 4D LiDAR L1** yan-yana izləmə · **CBF maneədən yayınma** · **7 bölməli Azərbaycan dilində** idarəetmə mərkəzi · real **Unitree Go2 EDU** üçün **9 qatlı təhlükəsizlik qoruması**

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/MuJoCo-4.1.0-00A67E?style=for-the-badge" alt="MuJoCo 4.1.0" />
  <img src="https://img.shields.io/badge/ONNX-YuNet%20%2B%20SFace-005CED?style=for-the-badge" alt="YuNet + SFace ONNX" />
  <img src="https://img.shields.io/badge/Unitree-Go2%20EDU%20SDK2-1F2937?style=for-the-badge" alt="Unitree Go2 EDU SDK2" />
  <img src="https://img.shields.io/badge/LiDAR-4D%20L1%20360%C2%B0-F59E0B?style=for-the-badge" alt="4D LiDAR L1" />
  <img src="https://img.shields.io/badge/Safety-9--Layer%20Guard-DC2626?style=for-the-badge" alt="9-Layer Safety" />
  <img src="https://img.shields.io/badge/Assets-BSD--3--Clause-64748B?style=for-the-badge" alt="BSD-3-Clause" />
</p>

<p>
  <a href="#niyə-bu-layihə-fərqlidir">Niyə Fərqlidir?</a> •
  <a href="#vizual-qalereya">Qalereya</a> •
  <a href="#arxitektura-və-axın-diaqramları">Arxitektura</a> •
  <a href="#texniki-dərinlik">Texniki Dərinlik</a> •
  <a href="#real-avadanlıq-üçün-9-qatlı-təhlükəsizlik">Təhlükəsizlik</a> •
  <a href="#quraşdırma-və-işə-salma">Quraşdırma</a> •
  <a href="#tam-cli-istinadı">CLI İstinadı</a> •
  <a href="#təsdiqlənmiş-test-və-benchmark-nəticələri">Benchmark</a> •
  <a href="#tez-tez-verilən-suallar-faq">FAQ</a>
</p>

<br/>

<img src="docs/images/hero_companion_walk.png" alt="Unitree Go2 AI Companion MuJoCo simulyasiyasında sahibinin yanında gedir" width="100%" />

<sub><i>Unitree Go2 <code>dog_natural</code> rejimində mavi gödəkcəli sahibinin (<code>demo_sahib</code>, yaşıl halqa) yanında gedir, 360° LiDAR və CBF ilə maneələrdən yayınır.</i></sub>

</div>

---

## Niyə bu layihə fərqlidir?

1. **Sıfır MuJoCo asılılıqlı Sim-to-Real nüvə:** Əsas alqoritmlər (`go2_controller.py`, `face_vision.py`, `go2_lidar_tracker.py`, `real_safety.py`) **tamamilə MuJoCo-dan müstəqildir**. Simulyasiyada sınaqdan keçən **eyni kod** birbaşa real **Unitree Go2 EDU** robotunun Linux / Jetson Orin kompüterinə köçürülüb işləyir.
2. **Robot kimi yox, canlı it kimi davranır:** Fasiləsiz fazalı, sürətə uyğunlaşan `dog_natural` yerişi, nəfəs alan canlı `stand`, sevincli *tippy-taps* (`happy_wag`), sahib dayananda baş əyib baxma (`sahibe baxir`), ardınca təbii `dog_sit` və `0` zərbəli balanslı `wave`.
3. **Əvvəlcə üzü təsdiqləyir, sonra 360° LiDAR-a ötürür:** Ön kamera **YuNet + SFace ONNX** (`th = 0.49`) ilə **yalnız öyrədilmiş sahibi** kilidləyir (yadlar `YAD/IGNORE` kimi rədd edilir). Sahib robotun yanına keçib kamera bucağından çıxdıqda **4D LiDAR L1 (`rt/utlidar/cloud`)** + **ego-motion kompensasiyası** onu itirmədən çiyin-çiyinə izləyir.
4. **Hər şeydən əvvəl avadanlıq təhlükəsizliyi:** Real robot üçün **9 qatlı qoruma** — standart `--dry-run`, standart `--backend sport` (zavod balansı 100% aktiv), riskli tryuk bloklanması, `120 ms` watchdog, `42°` yıxılma kəsicisi, termal/batareya monitoru, oynaq soft-stop-ları, `SingleInstanceLock` və yerə düşmədən park (`q_cur → HOME_Q → LIE_DOWN_Q → damp`).

---

## Vizual Qalereya

### Təbii it pozaları və `0` zərbəli balanslı salam vermə
<p align="center">
  <img src="docs/images/poses_showcase.png" alt="Unitree Go2 salam vermə (wave) və it kimi oturma (dog_sit) pozaları" width="100%" />
</p>

> Solda **`wave`**: 3 mərhələli analitik IK balansı ilə ön sağ pəncə **`0.46 m`** hündürlüyə qalxır (`0` gövdə/baş zərbəsi, `0` oynaq çırpılması).  
> Sağda **`dog_sit`**: ön sinə dik, arxa ayaqlar rahat bükülmüş, incə nəfəs alma və yumşaq quyruq bulama.

### Sahibə kilidlənən üz tanıma (`head_cam` + xarici 3/4 baxış)
<p align="center">
  <img src="docs/images/face_ai_headcam.png" alt="head_cam üz tanıma: demo_sahib yaşıl çərçivə ilə kilidlənir, demo_yad narıncı çərçivə ilə rədd edilir" width="100%" />
</p>

> Eyni kadrın iki baxışı: solda robotun öz **`head_cam`** (`fovy = 80°`, `+12°` yuxarı meylli) görüntüsü üzərində **YuNet + SFace ONNX** (`th = 0.49`) — **`demo_sahib`** **`0.85`** oxşarlıqla yaşıl kilidə alınır, **`demo_yad`** **`0.46`** ilə rədd edilir (`YAD/IGNORE`). Sağda eyni anın xarici 3/4 görünüşü.

---

## Arxitektura və Axın Diaqramları

### 1. Sim-to-Real 3 Qatlı Arxitektura

```mermaid
flowchart LR
    subgraph SIM["MuJoCo Studio Simulyasiyası"]
        SP["sim_plugin.py<br/>(Fizika, 3D Sahib/Yad, HUD, CSV)"]
        VP["viewer_plugin.py<br/>(7 Bölməli Azərbaycan Paneli)"]
        MSG["messages.py<br/>(Snapshot / Event Mesajları)"]
        SP <--> MSG <--> VP
    end

    subgraph CORE["Paylaşılan Sim-to-Real Nüvə (0 MuJoCo Asılılığı)"]
        CTRL["go2_controller.py<br/>(IK, dog_natural, CBF, Hiylələr)"]
        VIS["face_vision.py<br/>(YuNet + SFace ONNX)"]
        LID["go2_lidar_tracker.py<br/>(4D LiDAR L1 + Ego-Motion)"]
        SAFE["real_safety.py<br/>(9 Qatlı Qoruma)"]
    end

    subgraph REAL["Real Unitree Go2 EDU (SDK2)"]
        ADP["real_go2_adapter.py<br/>(SportClient / 500 Hz LowCmd)"]
        RUN["real_go2_face_runner.py<br/>(VideoClient + rt/utlidar/cloud + Avoid)"]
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

### 2. Canlı İt Yoldaşlıq Davranış Dövrü (`companion_walk`)

```mermaid
stateDiagram-v2
    [*] --> WaitOwner: "companion_walk aktiv"
    WaitOwner: "sahib təsdiqi gözlənir"
    HappyWag: "sevinir! (happy_wag, 1.35 s)"
    WalkSide: "yaninda gedir (dog_natural)"
    AvoidObs: "manie yan kecir (CBF)"
    LookUp: "sahibe baxir (1.65 s)"
    DogSit: "yaninda oturdu (dog_sit)"

    WaitOwner --> HappyWag: "head_cam sahib təsdiqi (sim >= 0.49)"
    HappyWag --> WalkSide: "1.35 s tamamlandı"
    WalkSide --> AvoidObs: "maneə < 0.76 m"
    AvoidObs --> WalkSide: "yol təmizləndi"
    WalkSide --> LookUp: "sahib dayandı"
    LookUp --> DogSit: "sahib dayanmağa davam edir"
    LookUp --> WalkSide: "sahib yenidən yeridi"
    DogSit --> WalkSide: "sahib yeriməyə başladı"
    WalkSide --> WaitOwner: "məsafə > 3.2 m və ya reset"
    DogSit --> WaitOwner: "məsafə > 3.2 m və ya reset"
```

### 3. Ön Kamera → 360° 4D LiDAR L1 Təhvil (Handoff) Axını

```mermaid
sequenceDiagram
    participant Cam as "Ön Kamera (head_cam / VideoClient)"
    participant Face as "FaceVisionEngine (YuNet + SFace)"
    participant LiDAR as "4D LiDAR L1 (rt/utlidar/cloud)"
    participant Track as "LidarOwnerAndObstacleTracker"
    participant CBF as "CBF + ObstaclesAvoidClient"
    participant Go2 as "SportClient.Move"

    Cam->>Face: "RGB kadr"
    Face-->>Face: "Sahib vs Yad (threshold = 0.49)"
    Face->>Track: "lock_owner_from_camera(name, cx_norm, h_norm)"
    Note over Track: "Sahib robotun yanına keçir (kamera FOV-dan kənar)"
    loop "Hər LiDAR paketi (360°)"
        LiDAR->>Track: "PointCloud2 (N x 3)"
        Track-->>Track: "Düzbucaqlı maska ±0.34x±0.18 m + 8-qonşu BFS"
        Track-->>Track: "Ego-motion kompensasiyası (robot_twist)"
        Track->>CBF: "Sahib (x, y) + maneə klasterləri"
        CBF->>Go2: "Təhlükəsiz (vx, vy, vyaw) <= (0.50, 0.30, 0.60)"
    end
```

---

## Texniki Dərinlik

### 1. Təbii İt Biomexanikası və Analitik IK (`go2_controller.py`)
- **Həndəsə:** rəsmi Unitree Go2 ölçüləri ilə **12-DOF analitik tərs kinematika** (`L1 = L2 = 0.213 m`, bud və baldır uzunluqları).
- **`dog_natural` (standart yeriş):**
  - Fasiləsiz fazalı, sürətə uyğunlaşan addım ritmi **`1.80–2.55 Hz`** və addım hündürlüyü **`0.055–0.105 m`**.
  - Yumşaq pəncə qaldırma əyrisi (`sin^1.35`), ön sinənin dik duruşu, dönərkən yüngül gövdə əyilməsi (*banking*).
- **Canlı davranışlar:**
  - `stand`: donuq duruş əvəzinə incə nəfəs alma (`0.38 Hz`) və yumşaq çəki dəyişməsi (`0.18 Hz`).
  - `happy_wag`: ön pəncələrlə ritmik *tippy-taps* + sürətli quyruq bulama.
  - `_pose_attentive_lookup`: sahib dayananda başını sahibə tərəf əyib yumşaq quyruq bulayaraq gözləyir.
  - `dog_sit`: arxa hissə aşağı, ön sinə dik, nəfəs alma və quyruq bulama.
  - `wave`: 3 mərhələli balanslı salam vermə (`fr_z = 0.200–0.462 m`, `0` bədən/baş zərbəsi).
  - `showtime`: ardıcıl şou rejimi (`SHOWTIME_STAGE_SEC = 5.0 s`, `SHOWTIME_SETTLE_SEC = 0.75 s` ayağa düzəlmə fasiləsi).

<details>
<summary><b>Bütün dəstəklənən rejim və hiylələr siyahısını aç</b></summary>

| Kateqoriya | Rejimlər |
| --- | --- |
| **Yerişlər (`gait_type`)** | `dog_natural` (standart), `trot`, `crawl`, `high_step` |
| **İt pozaları və hiylələr** | `stand`, `dog_sit`, `happy_wag`, `wave`, `bow`, `dance`, `pushup`, `look_around`, `inspect_360`, `pose_hold`, `lie_down` |
| **Akrobatika (sim / gated real)** | `jump`, `backflip` (IMU-izləməli 360° salto), `walk_salto` |
| **Avtonom missiyalar** | `companion_walk`, `follow_owner`, `goto_target`, `chase_ball`, `patrol`, `figure8`, `spin360`, `showtime` |

</details>

### 2. Sahibə Kilidlənən Üz Tanıma (`face_vision.py`)
- **Modellər:** OpenCV Zoo **`YuNet`** (`face_detection_yunet_2023mar.onnx`) + **`SFace`** (`face_recognition_sface_2021dec.onnx`) — GPU və ya uzun təlim tələb etmir, **1 saniyəyə** yeni üz öyrənir.
- **Sərtləşdirilmiş hədd:** `DEFAULT_THRESHOLD = 0.49` (yad insanlarda **0 yalançı kilid**), `DEFAULT_COOLDOWN_SEC = 5.0 s`.
- **Sahib kilidi:** `follow_owner` və `companion_walk` rejimlərində yalnız təsdiqlənmiş sahib **`SAHIB: <ad>`** kimi yaşıl çərçivəyə alınır; digər insanlar **`YAD/IGNORE`** kimi işarələnib ignor edilir.
- **Dəstəklənən reaksiyalar (`FACE_ACTION_CHOICES`):** `none`, `follow_owner`, `dog_sit`, `happy_wag`, `wave`, `bow`, `dance`, `pushup`, `backflip` *(realda bloklanır)*, `jump` *(realda bloklanır)*, `spin360`, `look_around`, `stand`.

<details>
<summary><b><code>face_rules.json</code> nümunə konfiqurasiyasını aç</b></summary>

```json
{
  "threshold": 0.49,
  "cooldown_sec": 5.0,
  "unknown_action": "none",
  "actions": {
    "demo_sahib": "wave"
  }
}
```

</details>

### 3. 360° 4D LiDAR L1 + Ego-Motion + CBF Maneədən Yayınma (`go2_lidar_tracker.py`)
- **Sürətli `PointCloud2_` oxuma:** `rt/utlidar/cloud` axınından NumPy `(N, 3)` massivə çevirir (`NaN` və sonsuz nöqtələr təmizlənir).
- **Ağıllı filtrləmə:**
  - Döşəmə (`z < 0.18 m`) və tavan (`z > 1.55 m`) nöqtələrini atır.
  - Go2-nin öz gövdəsini **düzbucaqlı maska (`±0.34 m × ±0.18 m`)** ilə çıxarır — bu, dairəvi maskadan fərqli olaraq **düz yanında dayanan sahibin ayağını kor zonada itirmir!**
- **8-qonşuluqlu BFS 2D klasterləmə:** ön kameranın təsdiqlədiyi **sahib klasterini** kilidləyir, qalan bütün klasterləri maneə kimi qəbul edir.
- **Ego-motion kompensasiyası (`robot_twist`) + coasting:** robot dönərkən və ya irəli gedərkən sahibin koordinatları dinamik yenilənir, qısa örtülmələr zamanı izləmə qırılmır.
- **Təhlükəsizlik taymerləri:** `0.40 s` LiDAR watchdog və `1.50 s` itirilmiş sahib avtomatik kilid açılması.
- **Maneədən yayınma:** `cbf_avoid_obstacles_world(...)` maneəyə gedən sürət komponentini kəsib hamar tangensial trayektoriya yaradır (`clearance = 0.68–0.76 m`). Real Go2 EDU-da əlavə olaraq daxili **`ObstaclesAvoidClient`** aktiv edilir (`--use-unitree-avoid`).

---

## Real Avadanlıq üçün 9 Qatlı Təhlükəsizlik

`real_safety.py` modulu real Unitree Go2 EDU-nu həm proqram, həm mexaniki zədədən qorumaq üçün **9 müstəqil təhlükəsizlik qatı** tətbiq edir:

| # | Qoruma Qatı | Parametr / Hədd | Aktivləşəndə Nə Baş Verir? |
| :-: | --- | --- | --- |
| **1** | **Default `--dry-run`** | Standart `True` | Təsadüfi işə salma zamanı fiziki motorlar hərəkət etmir. |
| **2** | **Default `--backend sport`** | `SportClient` (zavod balansı) | Unitree-nin öz IMU, yıxılma və termal qoruması **100%** aktiv qalır. |
| **3** | **Riskli tryuk qapısı** | `HIGH_RISK_MODES = ('backflip', 'jump', 'walk_salto')` | `--allow-high-risk-stunts` olmadan bloklanır; üz qaydasında təhlükəsiz `wave`-ə qaytarılır. |
| **4** | **İtki Watchdog** | `120 ms` | `rt/lowstate` siqnalı kəsilsə dərhal yumşaq damping (`ESTOP_DAMP`). |
| **5** | **Yıxılma / Əyilmə kəsicisi** | `42°` meyl / `up_z < 0.55` | Aşma riskində avtomatik `ESTOP_DAMP` (`kp = 0, kd = 3.5`). |
| **6** | **Termal və Batareya monitoru** | `65°C` xəbərdarlıq · `75°C` və ya `< 15%` batareya | Hədd aşılarsa avtomatik yumşaq yatıb dayanma (`PARK_AND_STOP`). |
| **7** | **Oynaq və Maneə qoruması** | Limitlərdən `0.08 rad (4.6°)` içəridə · `0.55 rad` izləmə xətası | `NaN` / sensor xətası və ya ayaq ilişməsi zamanı dərhal kəsir. |
| **8** | **Sürət və Tork limitləri** | `Sport`: `vx ≤ 0.50, vy ≤ 0.30, vyaw ≤ 0.60` · `LowLevel`: `[16, 16, 30]*4 Nm` | `kp ≤ 75` (default `60.0`), `kd ∈ [1.8, 8.0]` (default `2.5`). |
| **9** | **`SingleInstanceLock` + Drop-proof Park** | Tək proses kilidi + `SIGINT`/`SIGTERM`/`finally:` | Kosinus interpolasiya ilə **`q_cur → HOME_Q → LIE_DOWN_Q → damp`** icra edilir. |

---

## 7 Bölməli Azərbaycan Dilində MuJoCo Studio İdarəetmə Mərkəzi

`viewer_plugin.py` MuJoCo Studio daxilində **7 bölməli** tam idarəetmə paneli təqdim edir. *(Daxili şriftdə `ə/Ə` qlifləri olmadığı üçün qırıq `?` simvollarının qarşısını almaq məqsədilə UI yazıları təmiz ASCII Azərbaycan latınındadır.)*

| Bölmə (Tab) | İmkanlar |
| --- | --- |
| **`Uz AI`** | Üz AI aç/bağla, `Robot Kamerasi` / `Noutbuk Kamerasi`, canlı `320×200` görüntü, `Cek ve Oyret` ilə yeni üz qeydiyyatı, `faces/` yeniləmə, `Uz -> Hereket Qaydalari`, 3D lövhə, `3D Sahib ile Yan-Yana Simulyasiya`, `Sahibi Izlemeye Basla`, `Sag / Sol / Arxasinda`, `Manielerden Yayinma`, `Tesadufi Insan Hereketi`. |
| **`Idareetme`** | 4 yeriş növü (`Tebii It`, `Trot`, `Crawl`, `Yuksek Addim`), teleop pultu, sürət ayarları, avto-missiyalar və bütün hiylələr (`It Kimi Otur`, `Sevinc`, `Salam Ver`, `Bas Ey`, `Reqs Et`, `Jim`, `Yumsaq Yat` və s.). |
| **`Naviqasiya`** | Avtonom `Waypoint` nöqtəyə getmə (3D yaşıl hədəf halqası + 4 stansiya + canlı məsafə) və 6-DOF bədən pozası (`Roll`, `Pitch`, `Yaw`, `Hundurluk`). |
| **`Sinaq`** | Qravitasiya laboratoriyası (`Yer`, `Mars`, `Ay`, `Agir`), balans itələmə testi (`20–120 N`), interaktiv top (`Qarsisina Qoy`, `Robota At!`, `Topu Qov!`). |
| **`Kamera`** | Avto-fokus, 6 izləmə bucağı, 4 canlı kamera mənbəyi, operator HUD overlay. |
| **`Diaqnostika`** | IMU süni üfüq, 4 ayaq yük balansı (Nyuton), 4 canlı ossilloqraf qrafiki (`Hundurluk`, `Maks. Tork`, `Roll/Pitch`, `Guc/Batareya`), 12 motor cədvəli (`Tork`, `Yuk %`, `Temp °C`), **20 Hz CSV Qara Qutu qeydiyyatı** (`go2_logs/`), təhlükəsizlik sayğacları. |
| **`Real Robot`** | Canlı Sim-to-Real hazırlıq yoxlaması, **`Real Tork Limiti (16/30 Nm)`** rejimi, PD sazlamaları və kopyalamağa hazır real Go2 komandaları. |

<details>
<summary><b>20 Hz Qara Qutu CSV telemetriya sxemini aç (40 sütun)</b></summary>

`Diaqnostika` bölməsindən qeydiyyatı başladıb dayandırdıqda fayl `go2_logs/go2_log_YYYYMMDD_HHMMSS.csv` olaraq saxlanılır:

- **Əsas telemetriya (16 sütun):** `sim_time`, `mode`, `pos_x`, `pos_y`, `base_z`, `vel_fwd`, `roll_deg`, `pitch_deg`, `yaw_deg`, `max_torque`, `power_w`, `battery_pct`, `fl_n`, `fr_n`, `rl_n`, `rr_n`
- **12 motor torku (12 sütun):** `tau_FL_hip`, `tau_FL_thigh`, `tau_FL_calf`, `tau_FR_hip`, `tau_FR_thigh`, `tau_FR_calf`, `tau_RL_hip`, `tau_RL_thigh`, `tau_RL_calf`, `tau_RR_hip`, `tau_RR_thigh`, `tau_RR_calf`
- **12 motor temperaturu (12 sütun):** `temp_FL_hip` ... `temp_RR_calf`

</details>

---

## Layihə Strukturu

```text
unitree-go2-ai-companion/
├── go2_controller.py          # 12-DOF analitik IK, dog_natural, CBF, canlı it pozaları & akrobatika
├── face_vision.py             # YuNet + SFace ONNX üz tanıma, sahib kilidi, face_rules.json, WebcamGrabber
├── go2_lidar_tracker.py       # 4D LiDAR L1 (rt/utlidar/cloud) oxuma, 2D BFS klaster, ego-motion, AvoidClient
├── real_safety.py             # Real robot üçün 9 qatlı təhlükəsizlik monitoru & SingleInstanceLock
├── real_go2_adapter.py        # Real Unitree Go2 adapteri (--backend sport / 500 Hz --backend lowlevel)
├── real_go2_face_runner.py    # Real Go2 / webcam üz tanıma, --follow-owner və --lidar-companion icraçısı
├── sim_plugin.py              # MuJoCo Studio simulyasiya plagini (5 kamera, RandomHumanWalker, HUD, CSV)
├── viewer_plugin.py           # 7 bölməli Azərbaycan dilində Dear ImGui idarəetmə mərkəzi
├── messages.py                # sim_plugin <-> viewer_plugin mesaj sxemləri
├── run_desktop_window.py      # Ayrıca masaüstü MuJoCo pəncərəsi üçün başlanğıc skripti
├── face_rules.json            # Üz -> hərəkət qaydaları (threshold=0.49, cooldown=5.0s)
├── requirements.txt           # Python asılılıqları
├── faces/                     # Öyrədilən üz şəkilləri (demo üçün demo_sahib.jpg daxildir)
├── models/                    # YuNet + SFace ONNX modelləri və demo_yad.jpg
├── unitree_go2/               # Rəsmi mujoco_menagerie/unitree_go2 modeli (go2.xml, scene.xml, assets/)
└── docs/images/               # README üçün 3D showcase ekran görüntüləri
```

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

---

## Yeni Üz Öyrətmək

### Üsul A — Kamera (Webcam) ilə paneldən
1. **`Uz AI`** bölməsini açın və **`Noutbuk Kamerasi`** düyməsini basın.
2. **`Sexsin Adi`** xanasına ad yazın (məsələn: `ilhami`).
3. Kameraya baxıb **`Cek ve Oyret`** düyməsini basın (daha yüksək dəqiqlik üçün fərqli bucaqlardan 2–3 dəfə çəkin).
4. **`Uz -> Hereket Qaydalari`** siyahısından reaksiya seçin (`Salam Ver`, `It Kimi Otur`, `Sevinc (Quyruq Bulama)` və s.).
5. Demo şəkli silmək üçün `demo_sahib` yanındakı **`Sil`** düyməsini basın.

### Üsul B — Hazır foto ilə (`faces/` qovluğu)
1. Aydın üz şəklini `faces/` qovluğuna `ilhami_1.jpg`, `ilhami_2.jpg` kimi qoyun (sondakı `_1`, `_2` avtomatik birləşdirilir).
2. Paneldə **`faces/ Qovlugunu Yenile`** düyməsini basın.

> **Məxfilik qeydi:** Şəxsi şəkillərinizi `faces/` qovluğuna əlavə edərkən Public GitHub-a push etməzdən əvvəl onları `.gitignore`-a əlavə etməyiniz tövsiyə olunur.

---

## Tam CLI İstinadı

> **Qeyd:** Rəsmi `unitree_sdk2py` (kamera + 4D LiDAR L1 + `SportClient` + `LowCmd`) **Unitree Go2 EDU** modelində tam açıqdır. Paketləri robotun Linux / Jetson Orin kompüterində və ya Ethernet (`eth0`) ilə qoşulmuş Ubuntu noutbukda quraşdırın: [unitreerobotics/unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python).

### Hazır Sürətli Komandalar
```bash
# 1. Motorları tərpətmədən offline Face-ID + 4D LiDAR sınağı
python real_go2_face_runner.py --lidar-companion --dry-run --dry-run-lidar-sim --follow-side right --max-frames 12

# 2. Real kameradan və LiDAR-dan --dry-run oxuma testi
python real_go2_face_runner.py --source go2 --iface eth0 --lidar-companion --follow-owner ilhami --dry-run

# 3. Zavod qorumalı salam testi (SportClient — ən təhlükəsiz)
python real_go2_adapter.py --backend sport --mode wave --iface eth0 --no-dry-run

# 4. Real 4D LiDAR L1 ilə yan-yana gəziş + maneədən yayınma
python real_go2_face_runner.py --source go2 --iface eth0 --lidar-companion --follow-owner ilhami --follow-side right --no-dry-run

# 5. EDU 500 Hz lowlevel nəzarət (9 qatlı RealSafetyMonitor)
python real_go2_adapter.py --backend lowlevel --mode wave --iface eth0 --no-dry-run
```

*(İstənilən an **`Ctrl+C`** basdıqda robot `StopMove() → StandDown()` və ya `lowlevel` rejimdə kosinus interpolasiya ilə yumşaq yerə yatıb dayanır.)*

<details>
<summary><b><code>real_go2_adapter.py</code> bütün bayraqları</b></summary>

| Bayraq | Standart | İzah |
| --- | --- | --- |
| `--backend` | `sport` | `sport` (zavod balansı) və ya `lowlevel` (500 Hz EDU) |
| `--mode` | `wave` | `VALID_MODES` içindən istənilən rejim |
| `--vx` / `--vy` / `--vyaw` | `0.35` / `0.0` / `0.0` | Sürət komandaları (avtomatik `SPORT_SAFE_*` ilə kəsilir) |
| `--iface` | `eth0` | Go2 şəbəkə interfeysi |
| `--kp` / `--kd` | `60.0` / `2.5` | `lowlevel` PD qazanc əmsalları (`RealSafetyMonitor` tərəfindən yoxlanır) |
| `--max-joint-vel` | `REAL_TRICK_VEL` | Maksimum oynaq sürəti (rad/s) |
| `--allow-high-risk-stunts` | `False` | `backflip`/`jump`/`walk_salto` blokunu yalnız açıq razılıqla açır |
| `--dry-run` / `--no-dry-run` | `True` | Təhlükəsiz simulyasiya və ya real avadanlıq icrası |
| `--steps` | `5` | `--dry-run` addım sayı |

</details>

<details>
<summary><b><code>real_go2_face_runner.py</code> bütün bayraqları</b></summary>

| Bayraq | Standart | İzah |
| --- | --- | --- |
| `--source` | `webcam` | `webcam` və ya `go2` (`VideoClient`) |
| `--iface` | `eth0` | Go2 şəbəkə interfeysi |
| `--cam-index` | `0` | Noutbuk/USB webcam indeksi |
| `--dry-run` / `--no-dry-run` | `True` | Motorları hərəkət etdirmədən test / real icra |
| `--allow-high-risk-stunts` | `False` | Riskli üz qaydası tryuklarını açır (yoxsa `wave`-ə qaytarır) |
| `--follow-owner` | `""` | İzləniləcək sahib adı (və ya `faces/`-dakı hamısı üçün `'__any__'`) |
| `--follow-side` | `right` | Yan-yana mövqe: `center`, `right`, `left` |
| `--follow-target-h` | `0.24` | Kamera izləməsində hədəf üz hündürlüyü (normalizə edilmiş) |
| `--lidar-companion` | `False` | Ön kamera Face-ID → 360° 4D LiDAR L1 yan-yana izləmə rejimi |
| `--lidar-topic` | `rt/utlidar/cloud` | Unitree Go2 4D LiDAR L1 mövzusu |
| `--use-unitree-avoid` / `--no-use-unitree-avoid` | `True` | Unitree-nin daxili `ObstaclesAvoidClient` modulundan istifadə |
| `--dry-run-lidar-sim` | `False` | Offline sintetik 3D LiDAR + Face-ID handoff sınağı |
| `--max-frames` | `0` | `0` = `Ctrl+C`-ə qədər davamlı işləyir |

</details>

---

## Təsdiqlənmiş Test və Benchmark Nəticələri

### MuJoCo Fizika və Təbii İt Biomexanikası
*(`bad` = pəncədən kənar yerə dəymə, `slams` = oynaq limitinə çırpılma, `fp` = yalançı müdaxilə)*

| Rejim / Ssenari | `bad` | `slams` | `fp` | Min. limit ehtiyatı | Qeyd |
| --- | ---: | ---: | ---: | ---: | --- |
| `wave` (salam vermə) | 0 | 0 | 0 | `14.3°` | Ön sağ pəncə `0.200–0.462 m` |
| `bow` / `dance` / `pushup` / `look_around` | 0 | 0 | 0 | `16.9°–25.0°` | Hamısı tam analitik IK əsaslı |
| `dog_sit` (it kimi oturma) | 0 | 0 | 0 | `8.8°` | Nəfəs + quyruq bulama + baş əymə |
| `happy_wag` (sevincli qarşılama) | 0 | 0 | 0 | `27.4°` | Ön pəncə *tippy-taps* + quyruq |
| `stand` (canlı duruş) | 0 | 0 | 0 | `40.8°` | Nəfəs alma + çəki dəyişməsi |
| `dog_natural` (düz / dönmə) | 0 | 0 | 0 | `29.0°–30.3°` | Sürətə uyğun ritm + *banking* |
| `inspect_360` / `pose_hold` | 0 | 0 | 0 | `29.7°` / `13.2°` | Sabit 360° skan və 6-DOF poza |
| `crawl` / `high_step` / `goto_target` | 0 | 0 | 0 | `30.4°–41.2°` | Stabil addımlama və waypoint |
| `lie_down` (yumşaq yatma) | 0 | 0 | 0 | `11.1°` | Niyyətli yerə yatma (`LIE_DOWN_Q`) |
| `showtime` (25 s ardıcıllıq) | 0 | 0 | 0 | `14.3°` | `5.0 s` + `0.75 s` bərpa fasiləsi |
| `backflip` / `jump` | 0 | 0 | — | `5.2°` / `24.1°` | `max_z = 0.816 m` / `0.434 m` |
| `companion_walk` (45 s, `seed=42`) | 0 | 0 | 0 | `23.0°` | `pylon=0, ball=0`, orta məsafə `0.69 m`, bütün canlı it mərhələləri keçdi |
| `companion_walk` (45 s, `seed=777`) | 0 | 0 | 0 | — | `4` təsadüfi nöqtə, `9.2 m`, `pylon=0, ball=0` |

### Real 4D LiDAR L1, Üz Tanıma və Təhlükəsizlik Testləri

| Test | Nəticə |
| --- | --- |
| **`go2_lidar_tracker.py` unit testləri** | **6/6 KEÇDİ** (`PointCloud2`, 2D klasterləmə, Face-ID→LiDAR, 360° izləmə, CBF yayınma, watchdog) |
| **4D LiDAR + `RandomHumanWalker` (3 × 20 s)** | `seed=99 / 42 / 777` → **`unlocked = 0 / 200`**, orta məsafə `0.56–0.60 m` |
| **`real_safety.py` unit testləri** | **9/9 təhlükəsizlik qatı KEÇDİ** (`LIE_DOWN_Q → HOME_Q → wave → LIE_DOWN_Q → damp`: `slams=0, aborts=0`) |
| **`face_vision.py` sahib / yad (`th = 0.49`)** | Birbaşa sahib: `1.000` (Kilid) · Birbaşa yad: `0.474` (Rədd) · 3D `head_cam`: sahib `0.65–0.85` (Kilid), yad `0.32–0.46` (Rədd) |

---

## Tez-tez Verilən Suallar (FAQ)

<details>
<summary><b>1. Windows-da niyə <code>$env:OPENBLAS_NUM_THREADS = '1'</code> lazımdır?</b></summary>
Windows mühitində OpenBLAS çoxişçili (multi-threaded) matris əməliyyatları zamanı bəzən MuJoCo / NumPy ilə yaddaş konflikti yarada bilir. <code>OPENBLAS_NUM_THREADS=1</code> problemi tam aradan qaldırır və performansa mənfi təsir etmir.
</details>

<details>
<summary><b>2. Unitree Go2 Air / Pro modelində işləyir, yoxsa EDU lazımdır?</b></summary>
Rəsmi açıq <code>unitree_sdk2py</code> (<code>LowCmd</code>, tam <code>rt/utlidar/cloud</code> və <code>VideoClient</code>) <b>Unitree Go2 EDU</b> modelində tam dəstəklənir. Air/Pro versiyalarında aşağı səviyyəli (500 Hz) motor nəzarəti istehsalçı tərəfindən məhdudlaşdırılıb.
</details>

<details>
<summary><b>3. Niyə MuJoCo Studio panelindəki yazılar <code>Uz AI</code>, <code>Idareetme</code> kimi ASCII yazılıb?</b></summary>
MuJoCo Studio-nun daxili <code>AtkinsonHyperlegibleNext</code> şriftində Azərbaycanın <code>ə/Ə</code> qlifləri mövcud deyil. Ekranda qırıq <code>?</code> simvolları görünməsin deyə UI etiketləri təmiz ASCII latınında saxlanılıb; <code>README.md</code> və sənədləşmə isə tam Azərbaycan əlifbasındadır.
</details>

<details>
<summary><b>4. Robot sahibini 360° kamera ilə izləyir?</b></summary>
Xeyr — Go2-nin ön kamerası geniş bucaqlıdır (simulyasiyada <code>fovy = 80°</code>), lakin 360° deyil. Məhz buna görə arxitektura hibriddir: <b>ön kamera</b> əvvəlcə sahibi üz tanıma ilə təsdiqləyir, sonra <b>360° 4D LiDAR L1</b> sahib robotun yanına keçəndə belə onu itirmədən izləyir.
</details>

<details>
<summary><b>5. Real robotda <code>backflip</code> və ya <code>jump</code> niyə bloklanır?</b></summary>
Bu tryuklar pik tork və yüksək düşmə riski daşıyır. <code>real_safety.py</code> onları standart olaraq bloklayır (üz qaydası tələb edərsə təhlükəsiz <code>wave</code>-ə qaytarır). Yalnız EDU robotda, yumşaq döşəmə və boş sahə olduqda açıq <code>--allow-high-risk-stunts</code> bayrağı ilə icazə verilə bilər.
</details>

---

## Yol Xəritəsi (Roadmap)

- [x] 12-DOF analitik IK və təbii it biomexanikası (`dog_natural`, `dog_sit`, `happy_wag`, `wave`)
- [x] Sahibə kilidlənən `YuNet + SFace ONNX` üz tanıma (`th = 0.49`)
- [x] 360° 4D LiDAR L1 (`rt/utlidar/cloud`) + ego-motion + CBF maneədən yayınma
- [x] Real Unitree Go2 EDU üçün 9 qatlı `RealSafetyMonitor` və `SingleInstanceLock`
- [x] 7 bölməli Azərbaycan dilində MuJoCo Studio idarəetmə mərkəzi + 20 Hz CSV Qara Qutu
- [ ] Real Unitree Go2 EDU (Jetson Orin) üzərində sahə test videoları və loqları
- [ ] Səs əmrləri (`"otur"`, `"gəl"`, `"salam ver"`) inteqrasiyası (Whisper / offline keyword spotting)
- [ ] ROS 2 körpüsü (`unitree_go2_ros2`)

---

## Töhfə Vermə, Mənbələr və Lisenziya

Layihəni faydalı hesab edirsinizsə, **⭐ ulduz verməyi** unutmayın! Təklif və düzəlişlər üçün Issue / Pull Request aça bilərsiniz.

- **Unitree Go2 3D modeli (`unitree_go2/`):** [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) (`BSD-3-Clause`, bax: `unitree_go2/LICENSE`).
- **Üz tanıma ONNX modelləri (`models/`):** [OpenCV Zoo — YuNet & SFace](https://github.com/opencv/opencv_zoo).
- **Fizika mühərriki və UI:** [MuJoCo & MuJoCo Studio](https://github.com/google-deepmind/mujoco).
