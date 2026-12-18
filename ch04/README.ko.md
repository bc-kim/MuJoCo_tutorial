# 4강: 액추에이터, 센서와 제어

[English](README.md)

4강 예제 코드입니다. 각 스크립트는 하나 이상의 슬라이드에 대응하며, 모든 스크립트는 이 폴더(`ch04`)에서 실행합니다.

## 설치와 실행

MuJoCo 4.1.0과 Python 3.12에서 테스트했습니다. [uv](https://docs.astral.sh/uv/)를 사용하는 경우 저장소 루트에서:

```bash
uv sync --all-extras
cd ch04
uv run 01_actuator_formula.py
```

- 모든 스크립트를 같은 방식으로 실행합니다: `uv run 02_motor_realism.py`, `uv run 10_compare_controllers.py`, ...
- `.venv`를 먼저 활성화했다면(`uv sync`가 생성) `python 01_actuator_formula.py`로도 실행됩니다.
- macOS: 뷰어를 여는 모든 스크립트(`--no-window` 없이 실행하는 번호 스크립트 01–12)는 `mjpython`으로 실행하십시오.
  예: `uv run mjpython 01_actuator_formula.py`.
- 디스플레이가 없는 Linux 서버: `MUJOCO_GL=egl uv run 06_cameras.py --no-window`
  (`17_depth_points.py`도 동일).

uv 대신 pip를 사용하는 경우:

```bash
pip install mujoco robot_descriptions mediapy matplotlib numpy imageio-ffmpeg
```

Panda는 `robot_descriptions`를 통해 MuJoCo Menagerie에서 가져옵니다(처음 사용할 때 다운로드되므로 Panda 스크립트의 첫 실행은 더 오래 걸립니다).

번호 스크립트의 공통 옵션:

- 번호가 붙은 모든 스크립트는 먼저 결과를 터미널에 출력한 뒤 창을 엽니다.
- `--no-window`는 모든 창을 건너뜁니다(터미널 출력과 저장 파일만 생성하며, 헤드리스 머신에서도 사용).
- `--speed`는 해당되는 경우 뷰어의 재생 속도를 늦추거나 빠르게 합니다(01–05, 07–12; 06은 항상 30 Hz로 재생).
- 이전 플래그도 여전히 동작합니다: `--show`(이제는 창 표시가 기본값; 02, 03, 04, 08, 09, 10, 11에서 사용 가능)와
  `--headless`(07, 11; `--no-window`와 동일).

`--no-window`로 실행하면 모든 스크립트가 몇 초 안에 끝납니다. 단, 04, 06, 10, 11은 영상도 렌더링하므로 예외입니다(GPU가 없는 머신에서는 몇 분). 아래에 인용한 시간은 다른 작업이 같은 머신을 함께 사용하는 동안 측정한 것이므로 대략적인 값으로 보십시오.

출력은 `outputs/`에 저장됩니다: 플롯, 그리고 슬라이드에 사용된 영상인 `wrist_cam.mp4`(06, 슬라이드 20),
`compare_controllers.mp4`(10, 슬라이드 35), `osc_circle.mp4`(11, 슬라이드 36), 그리고 `tendons.mp4`(04, 슬라이드 15)입니다.

## 뷰어 키

스크립트 01–12는 `live_view.py`를 통해 MuJoCo 뷰어를 엽니다. 뷰어는 일시정지가 아닌 **실행 중** 상태로 시작합니다.

| 키 / 동작 | 효과 |
|---|---|
| **Space** | 일시정지 / 재개 |
| **Right arrow** | 일시정지 중 한 스텝 진행(대부분의 스크립트에서 2 ms, 06에서는 카메라 한 프레임) |
| **Backspace** | 실험을 처음부터 다시 시작; 실행이 끝난 뒤(패널에 `finished: Backspace to replay` 표시)에는 다시 재생 |
| 추가 키 | 아래 스크립트별 설명과 키 패널(왼쪽 아래)에 나열 |
| Tab / Shift+Tab | 사이드 패널 다시 표시(오버레이를 위한 공간을 확보하려고 숨겨져 있음) |
| 바디 더블클릭 후 Ctrl + 오른쪽 드래그 | 바디를 밉니다. 여러 월드를 나란히 표시하는 경우 첫 번째(가장 왼쪽) 월드만 밀 수 있습니다: 나머지는 스크립트가 직접 스텝을 진행하고 장면에 그려 넣는 추가 `mjData`이기 때문입니다 |
| 창 닫기 | 스크립트가 계속 진행: matplotlib 창으로 넘어가거나 종료 |

대부분의 뷰어는 실행 시간이 끝나면 스텝 진행을 멈춥니다(예: 01은 8 s, 04는 12 s). 07과 11은 창을 닫을 때까지 계속 실행됩니다.

## 스크립트

### `01_actuator_formula.py` · 슬라이드 7, 8, 9
**해 보기:** `uv run 01_actuator_formula.py`를 실행해 터미널 출력을 읽은 뒤 뷰어를 봅니다(8 s 실행; Backspace로 다시 재생).
- gain·ctrl + bias를 손으로 계산한 값과 MuJoCo 비교.
- `<position>` = `<general>`; gear.
- 경고 없는 ctrlrange 클램핑(clamping).

**창:** 미리 정한 명령을 따르는 세 액추에이터를 보여 주는 뷰어(금색 고스트 = 목표). 패널에서 공식을 실시간으로
재계산합니다. 플롯: ctrl 대 actuator_force(클램핑), 목표 대 q, 목표 대 qdot.

### `02_motor_realism.py` · 슬라이드 10, 11
**해 보기:** 기본값은 0.2× 슬로 모션이며, 더 느리게 보려면 `--speed 0.05`. 뷰어를 닫으면 matplotlib 플롯이 열립니다.
- 데이터시트로부터 구한 armature.
- 같은 고이득 PD를 armature 유무로 비교.
- forcerange, damping, frictionloss.

**창:** 뷰어(0.2× 슬로 모션): 다섯 링크를 나란히 배치, armature가 없는 링크는 발산한 뒤 멈춤; 계단 응답,
공식과 비교한 감속(spin-down), 마찰 stick-slip 플롯. 이어서 matplotlib 플롯(`outputs/motor_realism.png`).

### `03_actuator_dynamics.py` · 슬라이드 14
**해 보기:** 기본값은 0.25×이며, 더 느린 슬로 모션은 `--speed 0.1`. 뷰어를 닫으면 플롯이 열립니다.
- `dyntype="filter"` 계단 응답과 `d.act`.
- PD 루프에서 20 ms 지연 필터(lag)와 20 ms 시간 지연(delay) 비교.

**창:** 뷰어(0.25×): 이상적 / lag / delay PD 루프를 나란히 배치; 패널에 ctrl → `d.act`와 지연된 명령 표시;
q 및 명령 대 실제 인가 토크 플롯. 이어서 matplotlib 플롯(`outputs/actuator_dynamics.png`).

### `04_tendons.py` · 슬라이드 15
**해 보기:** `outputs/tendons.mp4`를 저장하는 동안 기다립니다(뷰어는 영상 저장 후에 열림). 뷰어에서 **Enter**를
누르면 추를 다시 들어 올립니다. 뷰어를 닫으면 플롯이 열립니다.
- 모터 하나로 두 관절 굽히기(고정 텐던, fixed tendon).
- 느슨해졌다가 다시 팽팽해지는 케이블(도르래에 걸친 공간 텐던, spatial tendon).
- Panda 그리퍼의 텐던.

**창:** 손가락, 케이블(한계가 활성일 때 빨간색, Enter로 추를 들어 올림), 부착된 Menagerie Panda 그리퍼를
12 s 스크립트로 한 장면에 표시하는 뷰어; 케이블 길이, 손가락 각도 대 ctrl/k, 그리퍼 손가락 플롯. 이어서
matplotlib 플롯(`outputs/tendon_cable.png`). `outputs/tendons.mp4`(슬라이드 15 영상, 카메라 세 대)도 저장.

### `05_sensors.py` · 슬라이드 16, 17
**해 보기:** **Enter**를 눌러 IMU 베이스를 다시 (회전과 함께) 떨어뜨리고, 자유 낙하 중 가속도계가 0을 읽는 것을 확인합니다.
- 모든 센서를 물리량과 대조.
- 이름 기반 접근 대 슬라이싱.
- `noise`는 적용되지 않음; 직접 노이즈 추가하기.

**창:** 모든 센서 값을 해당 물리량 옆에 실시간 표시하는 뷰어; 가속도계 및 손목 힘 화살표, rangefinder 광선;
Enter로 IMU 베이스를 떨어뜨림(자유 낙하 중 가속도계는 0); q1 정확값 대 직접 추가한 노이즈, touch/force,
acc/gyro 플롯.

### `06_cameras.py` · 슬라이드 20
**해 보기:** 이미지와 30 Hz 영상을 렌더링하는 동안 기다리면, 뷰어가 3 s 실행을 재생합니다. 일시정지 중
**Right arrow**는 카메라 한 프레임씩 진행합니다. 뷰어를 닫으면 RGB/깊이 그림이 열립니다.
- Panda의 손목 카메라: RGB, 미터 단위 깊이(`mj_ray`로 검증).
- 30 Hz 영상(`outputs/wrist_cam.mp4`)과 렌더링 비용.

**창:** 3 s 실행을 재생하며 창 안에 손목 RGB 및 깊이 이미지를 표시하는 뷰어, 광축을 빨간 선으로 표시,
프레임별 중앙 깊이 대 `mj_ray`. 이어서 RGB/깊이 그림(`outputs/wrist_cam_rgb_depth.png`).

### `07_where_control_runs.py` · 슬라이드 23
**해 보기:** **B**를 눌러 PD / PD + `qfrc_bias`를 전환합니다(다시 시작됨). Ctrl + 오른쪽 드래그로 빨간(자체 루프) 팔을 밀 수 있습니다.
- 자체 루프 대 `mj_step1/mj_step2` 대 제어 콜백.
- 인터랙티브 뷰어에서의 콜백.

**창:** 움직이는 목표에 대해 세 방식을 나란히 배치한 뷰어; B로 PD / PD + `qfrc_bias` 전환(차이가 정확히 0 대
~1e-6 rad); 차이의 log10 플롯.

### `08_control_rate.py` · 슬라이드 24
**해 보기:** 뷰어를 닫으면 matplotlib 플롯이 열립니다.
- 하나의 제어기를 500, 250, 100, 50, 20 Hz에서 영차 유지(zero-order hold)로 실행.

**창:** 제어 주기별로 하나씩 다섯 팔과 흰색 기준 고스트를 보여 주는 뷰어; 실시간 오차와 RMS 오차 패널;
log10 오차 플롯. 이어서 matplotlib 플롯(`outputs/control_rate.png`).

### `09_joint_controllers.py` · 슬라이드 26, 28, 30
**해 보기:** 기본값은 0.5×입니다(`--speed`). 뷰어를 닫으면 플롯이 열립니다.
- PD 처짐(sag) ≈ g(q)/Kp.
- 중력 보상과 `gravcomp`.
- `mj_fullM`, computed-torque 오차 동역학.

**창:** 뷰어(0.5×): PD, PD + bias, `gravcomp`, computed torque가 q*(흰색 고스트)를 유지; 관절 2 처짐 대
g/Kp, 7개 CT 오차 대 이상 곡선 플롯. 이어서 matplotlib 플롯(`outputs/computed_torque_error.png`).

### `10_compare_controllers.py` · 슬라이드 25, 30, 35, 39
**해 보기:** 슬라이드 영상을 저장하는 동안 기다립니다(뷰어는 그 후에 열림). 뷰어에서 **F**로 느림 / 빠름,
**M**으로 +10 % 질량 모델을 전환합니다(둘 다 다시 시작됨).
- 데모 1: PD, PD + 중력, computed torque를 느린/빠른 궤적에서 비교.
- 이어서 10 % 더 무거운 제어기 모델.

**창:** 네 제어기를 나란히 배치한 뷰어; F 느림/빠름, M +10 % 질량 모델; RMS 및 최대 토크 패널; log10 오차
플롯. 이어서 matplotlib 플롯(`outputs/compare_controllers.png`). 슬라이드 영상(`outputs/compare_controllers.mp4`)도 저장.

### `11_osc_circle.py` · 슬라이드 25, 31, 32, 36
**해 보기:** 슬라이드 영상을 저장하는 동안 기다립니다. 뷰어에서 **Enter**로 Kp 400 / 50(타원)을 전환하고,
**P**로 밀기 테스트를 실행합니다. `--mode jt` 또는 `--mode osc`로 제어기 하나만 표시합니다(기본값: 둘 다).
- 데모 2: 원 궤적에서 자코비안 전치(Jacobian transpose)와 완전한 OSC 비교.
- 뷰어의 궤적 자취, 밀기 테스트.

**창:** JT와 OSC를 자취 및 목표 원과 함께 나란히 배치한 뷰어; Enter로 Kp 400/50(타원), P로 측정 대 예측
변위를 보여 주는 밀기 테스트; 손 경로와 추종 오차 플롯. 이어서 matplotlib 플롯(`outputs/osc_circle.png`).
슬라이드 영상(`outputs/osc_circle.mp4`)도 저장.

### `12_common_mistakes.py` · 슬라이드 39
**해 보기:** 터미널 출력(1, 2, 5번 항목)을 읽은 뒤 뷰어에서 2번 항목을 봅니다.
- ctrlrange.
- position 액추에이터 위에 자체 PD 추가.
- nq ≠ nv 인덱싱.

**창:** 2번 항목을 실시간으로 보여 주는 뷰어, Menagerie Panda 세 대(서보만, 토크 제어 법칙, 서보 + 자체 PD);
관절 속도 플롯.

### `13_dc_motor.py` · 슬라이드 12
터미널 출력 후 matplotlib 창이 열립니다(13–22 모두 같은 방식; 플롯은 `outputs/13_dc_motor.png`로 저장).
- 속도 바이어스를 가진 `<general>` 액추에이터로 구현한 DC 모터.
- 토크-속도 직선, 무부하 속도 시간 상수.
- 포화된 이동 대 이상적 모터.

**창:** Matplotlib: 직선 위에 표시한 부하 토크별 정상 속도; 1 rad 이동, DC 모터 대 forcerange만 적용.

### `14_gear_ratio.py` · 슬라이드 13
- 기어비 10-400에서 최대 전압으로 0.01-3 rad 회전하는 데 걸리는 시간.
- 관성 매칭 N* = sqrt(J_load / J_rotor) 대 속도 한계.

**창:** Matplotlib: 네 가지 거리에 대한 시간 대 기어비(`outputs/14_gear_ratio.png`).

### `15_encoder_velocity.py` · 슬라이드 18
- 12비트 및 17비트 엔코더: 차분으로 구한 속도.
- 200-10 Hz 저역 통과 필터(노이즈 대 지연).
- 정지 상태를 유지하는 강성 높은 PD의 토크 채터링(chatter).

**창:** Matplotlib: 노이즈 대 지연; 속도 추정 방식별 채터링(`outputs/15_encoder_velocity.png`).

### `16_imu_tilt.py` · 슬라이드 19
- 흔들리는 진자의 기울기를 가속도계, 자이로(바이어스 포함), 상보 필터(complementary filter)로 추정.
- 필터 시간 상수 스윕.

**창:** Matplotlib: 20 s 동안의 기울기 추정값과 오차(`outputs/16_imu_tilt.png`).

### `17_depth_points.py` · 슬라이드 21
**해 보기:** 디스플레이가 없는 Linux 서버에서는 `MUJOCO_GL=egl uv run 17_depth_points.py --no-window`.
- fovy와 카메라 자세를 이용한 깊이 이미지 → 3D 점 변환.
- 광축 방향 깊이 대 광선 길이로 읽은 깊이.
- 분할(segmentation).

**창:** Matplotlib: RGB, 깊이, 역투영된 점(`outputs/17_depth_points.png`).

### `18_pd_gains.py` · 슬라이드 27
- wn과 zeta로부터 Kp, Kd 결정.
- 오버슈트와 정착 시간을 2차계 공식과 비교.
- `<position dampratio>`.

**창:** Matplotlib: 네 가지 감쇠비에 대한 계단 응답(`outputs/18_pd_gains.png`).

### `19_pid_windup.py` · 슬라이드 29
- PD 처짐 대 PID.
- 12 N·m 모터에서의 와인드업(windup)과 안티 와인드업(anti-windup) 해결책.

**창:** Matplotlib: 수평 유지, 매달린 상태에서 들어 올리기(`outputs/19_pid_windup.png`).

### `20_force_estimate.py` · 슬라이드 33
- 테이블을 누르는 Panda의 접촉력을 관절 토크로부터 추정.
- 정확한 모델과 10 % 더 무거운 모델로 비교.

**창:** Matplotlib: 시간에 따른 실제 힘과 추정 힘(`outputs/20_force_estimate.png`).

### `21_error_budget.py` · 슬라이드 37
- 데모 3: 1 Hz 사인파에 대한 computed torque에 불완전 요소(주기, 엔코더, 지연, 모델, 마찰)를 하나씩 넣은 뒤, 모두 넣기.

**창:** Matplotlib: 불완전 요소별 RMS 오차(`outputs/21_error_budget.png`).

### `22_friction_comp.py` · 슬라이드 38
- 양방향으로 천천히 움직여 관절 마찰을 식별한 뒤 보상.
- 잘못된 추정값; 측정 속도의 부호.

**창:** Matplotlib: 보상 방식별 RMS 오차(`outputs/22_friction_comp.png`).

## 기타 파일

| 파일 | 슬라이드 | 설명 |
|---|---|---|
| `live_view.py` | – | 헬퍼(직접 실행하지 않음): 01–12가 사용하는 passive 뷰어 루프(키, 텍스트 패널, 실시간 플롯, 추가 월드, 마커) |
| `panda_torque.py` | 35 | 헬퍼(직접 실행하지 않음): 7개의 `<motor>` 액추에이터(ctrl = 관절 토크, 실제 87/12 N·m 한계)를 가진 Menagerie Panda, 손가락 제거, `ee` site 포함 |
| `actuators.xml` | 9 | 슬라이드 9의 액추에이터(motor, position, velocity)를 각각 별도의 관절에 배치 |
| `tendons.xml` | 15 | 고정 텐던 하나에 연결된 모터 하나로 굽히는 손가락, 그리고 도르래에 걸친 케이블(공간 텐던) |
| `sensors.xml` | 16, 17 | 슬라이드 16의 모든 센서를 하나씩 |

XML 모델은 MuJoCo 뷰어에서 단독으로 열 수 있습니다:

```bash
uv run python -m mujoco.viewer --mjcf=actuators.xml     # move the sliders in the Control panel
uv run python -m mujoco.viewer --mjcf=tendons.xml
uv run python -m mujoco.viewer --mjcf=sensors.xml       # watch the Sensor panel
```

## 살펴볼 점

- **하나의 공식 (01):** gear 100에서 `ctrl = 0.7`은 70 N·m을 냅니다. ctrlrange ±1인 모터에
  `ctrl = 5`를 쓰면 `d.ctrl`은 5.0으로 남지만 `actuator_force`는 1.0입니다: MuJoCo는 힘 계산
  내부에서 클램핑하므로 `d.ctrl`이 아니라 `d.actuator_force`를 확인해야 합니다.
- **Armature (02):** 100:1 감속기 뒤의 1e-5 kg·m² 로터는 0.1 kg·m²를 더하며, 이는 0.083 kg·m²인 링크보다 큽니다.
  같은 PD(Kp = 2000, Kd = 90, h = 2 ms)가 armature가 있으면 정착하고, 없으면 0.15 s 안에 발산합니다
  (Kd·h/I가 0.98에서 2.2로 증가). 20 N·m forcerange는 계단 응답을 102 ms에서 144 ms로 늦춥니다(90 %까지).
  damping에 의한 감속은 10·exp(−bt/I)와 일치하며(2.58 대 2.56 rad/s), frictionloss 2 N·m은 ~1.8–2 N·m에서 미끄러지기 시작합니다.
- **Lag 대 delay (03):** t = τ에서 필터는 61 N·m(Euler)과 59 N·m(`filterexact`)을 내는데,
  공식은 63 N·m입니다. 힘이 업데이트 이전의 상태를 사용하기 때문입니다. Kp = 250, Kd = 12에서
  20 ms lag는 9 % 오버슈트하고, 20 ms delay는 불안정합니다.
- **텐던 (04):** 손가락 텐던에 ctrl 0.2와 0.4를 주면 두 관절이 모두 약 ctrl/k만큼 굽습니다
  (0.43/0.41 rad, 0.85/0.81 rad). 케이블은 0.3 m 들어 올린 뒤 0.26 s 동안 느슨하다가 0.9 m에서 팽팽해집니다
  (충격 시 16 mm 초과 신장, 소프트 구속조건(soft constraint) 때문).
- **센서 (05):** 정지한 IMU는 z축에서 +9.81 m/s²를 읽고, 터치 패드는 0.2 kg 블록의 1.962 N을 읽으며,
  손목 힘 센서는 손 + 블록의 무게인 4.905 N을 읽습니다. `noise="0.01"`은 `sensordata`에 아무 변화도
  주지 않으며, 직접 노이즈를 더하면 표준편차 0.0098이 됩니다.
- **카메라 (06):** 깊이는 미터 단위입니다: 중앙 픽셀(0.3472 m)이 `mj_ray`와 일치하고, 8 cm 큐브는
  0.267 m로 읽힙니다. 640×480 렌더링은 물리 스텝보다 훨씬 비쌉니다: 이전 실행에서 ~1 ms 대 ~14 µs, CPU 전용 서버(소프트웨어 렌더링)에서는 206 ms 대 25 µs였습니다.
- **제어가 실행되는 위치 (07):** PD 제어 법칙은 세 곳 모두에서 비트 단위까지 동일한 결과를 냅니다. `qfrc_bias`를 쓰면
  자체 루프는 2 s 후 3e-6 rad 차이가 납니다. `mj_step` 이후의 계산된 필드는 이전 상태에 해당하기 때문입니다.
- **제어 주기 (08):** 같은 PD + 중력 이득에서 RMS 오차는 500 및 250 Hz에서 0.029 rad,
  100 Hz에서 0.17 rad, 50 Hz에서 0.44 rad, 20 Hz에서 1.08 rad입니다.
- **관절 제어기 (09):** Kp = 200인 PD는 관절 2에서 0.25 rad 처집니다(g/Kp 예측값 0.23).
  `qfrc_bias`를 더하면 처짐이 사라집니다. `gravcomp="1"`은 `qfrc_gravcomp`를 통해 ctrl 0으로 팔을 유지합니다.
  Computed torque는 7개 관절 모두가 e0(1+ωt)e^(−ωt)를 1e-3 rad 이내로 따르게 하지만, 관절 damping도
  상쇄해야만 그렇습니다(`- qfrc_passive`). 슬라이드 공식만 쓰면 0.034 rad 벗어납니다.
- **데모 1 (10), RMS 오차(rad):**

  | 제어기 | 느림 (0.2 Hz) | 빠름 (1 Hz) |
  |---|---|---|
  | PD | 0.096 | 0.186 |
  | PD + 중력 | 0.011 | 0.121 |
  | Computed torque (슬라이드 공식) | 0.011 | 0.051 |
  | Computed torque + passive | 0.0001 | 0.0021 |
  | PD + 중력, 모델 +10 % 질량 | 0.015 | 0.122 |
  | Computed torque + passive, 모델 +10 % 질량 | 0.0045 | 0.0083 |

  최대 토크는 87/12 N·m 한계 아래에 머뭅니다. 더 무거운 모델은 computed torque를 4–45× 나쁘게 만들지만
  여전히 PD + 중력보다 낫습니다.
- **데모 2 (11):** Kp = 400에서는 두 제어기 모두 원을 그립니다(RMS JT 3.2 mm, OSC 1.0 mm). Kp = 50에서는
  자코비안 전치가 기울어진 타원(반폭 98 × 109 mm)을 그리고, OSC는 둥근 형태를 유지합니다(96 × 99 mm).
  10 N으로 밀면 JT 손은 x, y, z에서 모두 25.0 mm 밀립니다(강성 Kp). OSC 손은
  8.5, 11.0, 5.6 mm, 즉 Λ⁻¹F/Kp만큼 밀립니다: 강성이 Λ·Kp이며 방향에 따라 달라집니다.
- **실수 (12):** Panda의 position 서보에 토크 제어 법칙을 쓰거나 그 위에 자체 PD를 더하면
  팔이 1–2 rad/s로 진동하며, 서보만 쓰면 정착합니다. `sensors.xml`(nq = 15, nv = 13)에서는
  hinge의 qvel 인덱스 6이 qpos의 쿼터니언 성분을 가리킵니다.
- **DC 모터 (13):** 0-45 N·m 부하에서의 정상 속도는 토크-속도 직선 위에 정확히 놓입니다
  (무부하 6.0 rad/s, 그 63 %에 23 ms에 도달, I w0 / (N^2 tau_s)로 구한 값은 22 ms). 포화된 1 rad 이동은
  DC 모터로 280 ms, 토크 한계만 있으면 186 ms 걸립니다.
- **기어비 (14):** N* = sqrt(J_load / J_rotor) = 91. 최적 기어비는 0.01 rad에서 73, 0.1 rad에서 60,
  1 rad에서 38, 3 rad에서 28이며, N = 91에서 3 rad 이동은 258 ms 대신 465 ms 걸립니다.
- **엔코더 속도 (15):** 12비트 엔코더는 1 kHz에서 0.57 rad/s의 속도 노이즈를 줍니다(공식 0.63).
  저역 통과 필터 200 -> 10 Hz는 이를 1 -> 15 ms의 지연과 맞바꿉니다. 정지 상태를 유지하는 강성 높은 PD(Kp 2000, Kd 40)는
  필터 없이 55 N·m, 10 Hz에서 3.4 N·m(대신 10 % 오버슈트), 17비트로 1.1 N·m의 채터링을 보입니다.
- **IMU 기울기 (16):** 타격 중심(center of percussion) 근처에서는 기울기가 +34 deg일 때 가속도계가 -4 deg를 가리킵니다.
  자이로의 0.02 rad/s 바이어스는 20 s 동안 23 deg 드리프트하며, 상보 필터(tau 1 s)는 RMS 2.5 deg를 얻습니다.
- **깊이에서 점으로 (17):** z-깊이로 읽으면 바닥은 평평하고 상자 윗면은 정확합니다(0.00 mm). 광선 길이로
  읽으면 바닥이 최대 241 mm 어긋납니다.
- **PD 이득 (18):** wn 20 rad/s: zeta 0.3 / 0.7에서 오버슈트 37.1 / 4.4 %(공식 37.2 / 4.6 %).
  `dampratio="0.7"`은 kv = 5.133 = 2 zeta sqrt(kp I)를 줍니다.
- **PID (19):** PD는 146 mrad 처지고(g/Kp 147), PID는 0.01 mrad입니다. 12 N·m 모터로 매달린 상태에서 들어 올릴 때
  일반 PID는 627 mrad, 안티 와인드업을 적용하면 80 mrad 오버슈트합니다.
- **토크로부터 힘 추정 (20):** 20 N으로 누를 때 정확한 모델로 추정한 값은 접촉력과 같은 19.90 N입니다.
  10 % 더 무거운 모델은 5.2 N을 더합니다(허공에서는 5.0 N).
- **오차 예산 (21)과 마찰 (22):** 1 Hz 사인파에 대한 computed torque: 완벽한 경우 2.1 mrad; 100 Hz
  3.0, 14비트 엔코더 7.4, 모델 +10 % 8.3, 4 ms 지연 20.1, 마찰 1 N·m 28.3, 모두 적용 27.8 mrad.
  +-0.1 rad/s에서 식별한 마찰은 1.000 N·m이며, 이를 보상하면 1.7 mrad가 됩니다(절반 또는 1.5x: 14 mrad).
