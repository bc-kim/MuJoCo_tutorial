# 5강: 매니퓰레이션과 모델 예측 제어(Model Predictive Control)
[English](README.md)

5강 예제 코드입니다. 각 스크립트는 하나 이상의 슬라이드에 대응합니다. 모든 스크립트는
MuJoCo Menagerie의 Franka Panda(`robot_descriptions`가 내려받음)와 5 cm, 100 g 상자를 사용합니다.

| 스크립트 | 슬라이드 | 내용 |
|---|---|---|
| `pick_place_scene.xml` | 18, 37 | 장면: Menagerie Panda(로드 시 `<include>`됨) + 상자 + 목표 마커, 타원형 마찰 원뿔(elliptic cone), impratio 10 |
| `mocap_scene.xml` | 16, 17 | 같은 장면에 mocap 타깃과 손에 연결된 weld를 추가한 것 |
| `panda_scene.py` | – | 공용 헬퍼: 장면 로드(`tcp` site 추가, 패드 condim/friction 설정), `solve_ik`, `solve_ik_pose`, `interpolate`, 손가락 접촉력, 동영상 |
| `01_jacobian.py` | 7, 8 | FK 대 IK(하나의 목표에 대한 두 IK 해, `outputs/ik_two_answers.png`로 저장), `mj_jacSite`/`mj_jacBody`/`mj_jac`, dx ≈ J dq 확인, `mj_forward` 없이 얻은 오래된(stale) 자코비안. **창:** tcp에서 자코비안의 7개 열을 화살표로 표시; 한 번에 관절 하나씩 흔들림, 흰 화살표 = J dq, 주황색 궤적 = 실제 경로; J와 dx 대 J dq 패널, \|dx\|, \|J dq\| 및 그 차이의 플롯; 키 1–7 관절, A 진폭, I 두 IK 해를 고스트(ghost)로 표시 |
| `02_ik_dls.py` | 10, 12 | 슬라이드 12의 `solve_ik`, free joint 물체가 있을 때 그 clip 줄이 깨지는 이유, λ의 영향, `d_plan`에서 계획하고 서보로 추종. **창:** IK를 반복 한 번씩 애니메이션(빨간 선 = 오차, 흰 화살표 = 예측 스텝 J dq), 시도한 각 λ에 대한 반복별 log10 오차(키 1–5), 이어서 서보가 계획된 자세(초록 고스트)를 추종하며 처짐(sag)이 추종 플롯에 나타남; T 다른 목표 |
| `03_singularity.py` | 11, 13 | 데모: 도달 범위 밖 목표에 대해 λ = 0, 0.05, 0.2, 적응형 λ, 스텝 상한; 영공간(null-space) 자세 항; `outputs/singularity.mp4`(λ = 0과 λ = 0.2를 나란히, 프레임당 반복 한 번). **창:** 변형별 반복을 애니메이션하는 뷰어(키 1–5)와 tcp에서의 J 조작성 타원체(manipulability ellipsoid)(특이점에서 납작해짐; 노란 화살표 = 손이 움직일 수 없는 방향), 최소 특이값과 스텝 크기 플롯; T 목표를 도달 범위 밖 / 안으로, N 자세 항. 이후 저장된 matplotlib 플롯 또한 J의 각 특이 방향에 대한 DLS 이득 σ/(σ²+λ²)을 출력하고(홈 자세 대 거의 펴진 자세) `outputs/dls_gain.png`를 저장(슬라이드 11). |
| `04_ik_orientation.py` | 15 | 쿼터니언 자세 오차(각도를 빼지 말 것), 6-D IK, 행 가중치; `outputs/ik_orientation.png`. **창:** 위치 전용 IK(주황 고스트)와 6-D IK(실체 팔)가 나란히 반복; 목표와 두 tcp의 좌표계, 접근 축은 선으로 표시; 반복별 각도 및 위치 오차 플롯; W로 행 가중치 변경 |
| `05_mocap_teleop.py` | 16, 37 (실행 3) | Mocap + weld: `relpose` 함정, 추종 지연, 타깃을 움직여 하는 pick-and-place. **창:** 타깃을 직접 드래그하거나 P를 눌러 스크립트된 pick-and-place 실행; 빨간 선 = 손-타깃 지연, 노란 점 = 타깃이 tcp를 두려는 위치; 간격, 상자 높이, 손가락 힘 패널; 간격과 상자 높이의 롤링 플롯 |
| `06_pick_and_place.py` | 18, 21, 22, 37 (실행 1) | 데모: 슬라이드 22의 상태 기계(state machine), 파지 및 들어올리는 동안의 접촉력, 성공 판정, MP4. **창:** 실시간 뷰어(`--speed`)에 웨이포인트를 구로 표시, 현재 상태가 표시된 상태 목록, 실시간 높이 및 손가락 힘 플롯과 마지막의 판정 결과; 이후 실행 결과의 matplotlib 플롯 |
| `07_grasp_settings.py` | 18, 37 (실행 2) | 같은 작업을 condim 3 / 피라미드형 원뿔(pyramidal cone) / impratio 1, 중앙 및 편심 파지로 수행; 파지력을 결정하는 요인. **창:** 기록된 실행의 재생, 기준(왼쪽)과 키 1–6으로 고른 설정(오른쪽)을 나란히, G 중앙 / 편심 파지, 각 실행의 표 행을 담은 패널, 상자 회전과 높이 플롯; 이후 저장된 플롯 |
| `08_mpc_budget.py` | 26 | 초당 160,000 스텝 예산을 Panda에서 1–16 스레드로 측정(`mujoco.rollout`). **창:** 스레드 수에 따른 steps/s와 계획당 시간을 슬라이드 예산과 비교한 matplotlib 플롯(`outputs/mpc_budget.png`로 저장) |
| `09_predictive_sampling.py` | 25, 28, 30, 33, 38 | Panda에서 Python으로 구현한 예측 샘플링(predictive sampling); 슬라이드 38의 실험(가중치, 호라이즌, 샘플 수, 밀기); `outputs/predictive_sampling_push.mp4`는 상상된 tcp 경로와 함께 밀기를 보여 줌. **창:** 뷰어에서 실시간 플래너: 각 계획의 모든 상상된 tcp 경로를 흐린 선으로, 최선은 노란색으로; 설정, 비용, 계획 시간 패널, 거리와 계획 시간 플롯; 키 1–5 실험의 플래너로 전환, P 손 밀기, T 목표 이동; 이후 저장된 플롯 또한 첫 계획 주기들(공칭 대 최저 비용)을 출력하고 `outputs/one_cycle.png`를 저장(슬라이드 30). |
| `two_link_arm.xml` | 9 | 장면: 평면 2링크 팔(링크 0.30 m와 0.25 m, z축 회전 힌지), 기구학만 |
| `10_ik_one_step.py` | 9 | 모든 수치를 보여 주는 IK 한 스텝: e, `mj_jacSite`로 얻은 2 × 2 J, Δq = J⁻¹e, 끝점이 실제로 도달하는 위치; 반복 과정; `outputs/ik_one_step.png`. **창:** 위에서 본 팔, Right arrow 한 번에 IK 반복 한 번(Space: 초당 한 번), 이전 자세의 고스트, 흰색 = 예측된 J Δq, 주황 = 실제 끝점 경로; T 새 목표 |
| `11_null_space.py` | 14 | 6 × 7 팔 자코비안과 그 하나의 영공간 방향; 손은 고정된 채 팔꿈치가 휩쓸며 움직임(J⁺e 보정 유무에 따른 드리프트); 비교를 위한 관절 1 단독 움직임; `outputs/null_space.mp4`, `outputs/null_space.png`. **창:** 실시간 휩쓸기, 팔꿈치 경로는 주황; C 보정 켜기/끄기 |
| `12_weld_softness.py` | 17 | 5단계의 행들(weld, 접촉, 손가락 커플링); weld `solref` timeconst 0.005 / 0.02 / 0.1 s에 대한 5 cm 목표 점프와 원을 그리는 목표; `outputs/weld_softness.png`. **창:** 원을 그리는 목표, 빨간 선 = 지연; 키 1–3 timeconst, Up/Down 속도 |
| `13_grasp_forces.py` | 19, 20 | 들어올리기, 유지, 이동 중 손가락의 법선력·접선력과 마찰 사용률; 그리퍼 이득 × 마찰에 대한 유지/낙하 격자와 μ kp 0.025 = m g 직선의 비교; `outputs/grasp_forces.png`, `outputs/grasp_map.png`. **창:** 힘 화살표(초록 법선, 주황 접선)와 함께 재생되는 기준 실행 |
| `14_joint_vs_cartesian.py` | 23 | 이동 상태를 관절 공간 직선과 직교(Cartesian) 직선으로: 경로 길이, 직선 구간으로부터의 거리, 기울기, IK 비용; `outputs/joint_vs_cartesian.png`(+ `_plot.png`). **창:** 팔이 두 경로 중 하나를 따라 이동; 키 J / C |
| `15_rollout_state.py` | 27 | `mjSTATE_FULLPHYSICS`에 들어 있는 것; MPC 한 주기의 배열 형상; 전체 상태로부터 상상한 미래(같은 모델, h = 10 ms 모델, qpos만)와 실제의 비교; `mujoco.rollout` 호출 한 번의 비용; `outputs/rollout_state.png`. **창:** 세 개의 상상된 tcp 경로와 팔 |
| `16_plan_knots.py` | 29 | 0차 대 선형 노트(knot), 2 / 4 / 8개 노트를 사용한 예측 샘플링(시드 3개); `outputs/plan_knots.png`(관절 1의 계획 하나). **창:** 플롯 |
| `17_planners.py` | 32, 39 | `SamplingPlanner`(교체 가능한 업데이트를 가진 09의 주기): 최선 유지, MPPI 방식 가중 평균, 교차 엔트로피(cross-entropy) 엘리트, 같은 예산(시드 3개); `outputs/planners.png`. **창:** 플롯 |
| `18_model_mismatch.py` | 34 | 실제 서보가 플래너 모델보다 10× 부드러운 경우: 개루프 대 잘못된 모델의 MPC 대 올바른 모델의 MPC(시드 3개); `outputs/model_mismatch.png`. **창:** 플롯 |
| `19_mpc_push_box.py` | 39 | 데모 3: 예측 샘플링(그리퍼 닫힘)이 비용만으로 상자를 직선에서 56° 벗어난 180 mm 거리의 목표로 밀기, 시드 3개; `outputs/mpc_push_box.mp4`, `outputs/mpc_push_box.png`. **창:** 상상된 tcp 경로와 함께 실시간 플래너; G 다른 목표 |
| `viz.py` | – | 공용 뷰어 헬퍼: 키, 실시간 `MjvFigure` 플롯, 텍스트 패널, `user_scn`의 화살표/선/좌표계/타원체/고스트 로봇 |

번호가 붙은 모든 스크립트는 먼저 터미널에 결과를 출력한 뒤 창을 엽니다.
`--no-window`는 모든 창을 건너뜁니다(터미널 출력, PNG, MP4만). 예: 서버나 CI에서 사용.
모든 뷰어에서: **Space** 일시정지 / 재개, **Right arrow** 일시정지 중 한 스텝 진행(IK 반복 한 번,
보간점 하나 또는 제어 스텝 하나), **Backspace** 재시작; 키 도움말 패널에 스크립트의
다른 키가 나열됩니다. 물리를 애니메이션하는 스크립트는 `--speed`를 받습니다(예: 슬로 모션은 `--speed 0.5`).

슬라이드 31과 38은 소스에서 빌드하는 C++ 애플리케이션인 MJPC를 사용하며, 이 폴더에는 포함되어 있지 않습니다.
`09_predictive_sampling.py`는 그 가장 단순한 플래너를 구현하여 같은 실험을 여기서 실행할 수 있게 합니다.

출력(동영상, 플롯)은 `outputs/`에 저장됩니다.

## 설치

MuJoCo 4.1.0과 Python 3.12에서 테스트했습니다. [uv](https://docs.astral.sh/uv/)를 사용하는 경우 저장소 루트에서:

```bash
uv sync --all-extras
cd ch05
uv run python 06_pick_and_place.py --no-window
```

pip를 사용하는 경우:

```bash
pip install mujoco robot_descriptions mediapy matplotlib numpy imageio-ffmpeg
```

첫 실행 시 MuJoCo Menagerie(약 300 MB)를 `~/.cache/robot_descriptions`에 내려받습니다.

## 실행

```bash
python 01_jacobian.py                  # every script: terminal output, then its window(s)
python 02_ik_dls.py
python 03_singularity.py               # viewer, then the plot
python 04_ik_orientation.py
python 05_mocap_teleop.py              # viewer; --no-window: scripted version + MP4
python 06_pick_and_place.py            # viewer; --no-window saves outputs/pick_and_place.mp4
python 07_grasp_settings.py            # replay viewer, then the plot
python 08_mpc_budget.py                # matplotlib plot
python 09_predictive_sampling.py       # live planner viewer, then the plot
python 09_predictive_sampling.py --no-window   # terminal output and files only
python 10_ik_one_step.py ... python 19_mpc_push_box.py   # the scripts added for slides 9-39
```

이전 버전의 `--headless`(05, 06)와 `--show`(03, 07, 09)도 여전히 동작합니다. `--headless`는
`--no-window`를 뜻하며, 플롯 표시는 이제 기본 동작입니다.

macOS: 뷰어를 여는 스크립트(01–07, 09–15, 19)는 `mjpython`으로 실행하십시오.
디스플레이가 없는 Linux 서버: `MUJOCO_GL=egl python 06_pick_and_place.py --no-window`.

05의 뷰어에서: 주황색 구를 더블클릭한 뒤 Ctrl + 오른쪽 드래그로 움직입니다. Enter는 그리퍼를 닫거나 엽니다.
P는 스크립트된 pick-and-place를 실행합니다.

## 관찰할 점

24스레드 Windows PC에서 한 번 실행한 결과입니다(다른 작업이 실행 중일 때 측정한 시간이므로 잡음이 있습니다).

- **자코비안(01):** 1.6e-4 rad의 관절 스텝은 손을 J dq와 0.004 % 이내로 일치하게 움직입니다. J는 nq = 16이 아니라
  nv = 15개의 열(팔 7, 손가락 2, 상자 6)을 가집니다. `mj_forward` 없이 qpos를 바꾸면 자코비안이
  최대 0.29까지 틀어집니다.
- **IK(02):** 슬라이드 12의 코드는 Panda만 있을 때 4회 반복(0.5 ms)으로 수렴하지만, free joint를 가진
  상자가 장면에 들어가면 `ValueError: operands could not be broadcast together with shapes (16,) (10,) (10,)`를
  발생시킵니다. 서보로 추종하면 손이 6 mm 낮게 끝납니다: 순수 PD 서보의 중력 처짐입니다.
- **특이점(03):** 도달 범위에서 25 cm 벗어난 목표에 대해 λ = 0은 반복마다 최대 5.2 rad씩 튀며 끝내
  안정되지 않습니다. λ = 0.05도 여전히 튑니다(최대 2.5 rad: 스텝 상한은 |e| / 2λ). λ = 0.2와 적응형 규칙은
  팔을 펴서 가장 가까운 지점(0.254 m 떨어짐)에서 멈춥니다. 대가: 도달 범위 바로 안쪽의 목표에 대해
  λ = 0.2는 5회(λ = 0) 대신 86회 반복이 필요하고, 10회 반복 후에도 여전히 10 mm 빗나갑니다.
- **자세(04):** ±180°를 가로지를 때 각도 뺄셈은 358°, 쿼터니언 오차는 2°를 줍니다. 위치 전용 IK는
  그리퍼가 45° 기운 채로 낮은 목표에 도달하고, 6-D IK는 수직 아래를 향한 채 도달합니다.
- **Mocap(05):** 슬라이드 16과 똑같은 weld(`relpose` 없음)는 손을 목표에서 655 mm 떨어진 곳에 둡니다.
  `relpose="0 0 0 1 0 0 0"`을 쓰면 0.2 mm입니다. 손은 0.16 m/s로 움직이는 목표에 7 mm,
  0.63 m/s에서는 26 mm 뒤처집니다. 스크립트된 원격 조작은 상자를 99.8 mm 들어올려 목표 중심에서 4.5 mm 떨어진 곳에 놓습니다.
- **Pick-and-place(06):** 상자는 손과 함께 96 mm 올라가고(25 → 121 mm), 운반 중에는 ≥ 121 mm를 유지하며,
  그리퍼 안에서 0.6 mm 미끄러지고 목표 중심에서 4.4 mm 떨어진 곳에 착지합니다. 각 손가락은 1.25 N으로 누릅니다(상자 무게
  0.98 N). 25.5 s의 시뮬레이션은 렌더링을 포함해 약 1.5 s가 걸립니다.
- **파지 설정(07):** 중앙 파지에서는 모든 설정이 상자를 유지합니다. impratio 1의 피라미드형 원뿔은
  6 s 동안 5–7 mm 미끄러져 내려가게(creep) 합니다. 중심에서 15 mm 벗어난 파지에서는 중력이 상자를 비틉니다: 기준 설정은
  약 8° 돌리지만(들어올릴 때 4°, 운반 중 4° 추가) 그래도 상자를 놓는 데 성공합니다. condim 3은 손가락 사이에서 90–105° 흔들리게 하고, pyramidal + impratio 1은 떨어뜨립니다.
  파지력: Menagerie 그리퍼(kp 100 N/m, 한계 100 N)에서는 조이는 힘이 손가락당 1.25 N으로 이득이
  결정합니다. kp 2000 N/m에서는 한계가 결정합니다(20 N 한계 → 손가락당 10 N, 6 N 한계 → 3 N).
- **MPC 예산(08):** 스레드 하나로 초당 107,000–155,000 Panda 스텝(h = 5 ms, 두 번 실행): 슬라이드의
  160,000에 가깝습니다. 16 스레드로는 초당 약 110만 스텝이므로 32 × 100 계획 하나에 약 3 ms가 걸립니다.
- **예측 샘플링(09):** 기준 설정은 0.65 s 만에 2 cm 이내에 도달하고 목표에서 약 11 mm 떨어진 곳에
  안정되며, 주기당 약 3 ms로 계획합니다. 노력(effort) 가중치 0.01 → 10: 더 부드럽지만 63 mm 못 미쳐 멈춥니다.
  작업(task) 가중치 1 → 0.01: 움직이지 않습니다. 호라이즌 0.1 s: 헤매며 233 mm 벗어납니다. 샘플 2개: 더 덜컹거리며 66 mm 벗어납니다.
  150 N의 밀기는 손을 154 mm 밀어내며, 0.38 s 후에 다시 2 cm 이내로 돌아옵니다.

10–19의 수치는 MuJoCo 4.1.0을 사용한 2코어 Linux 머신에서 한 번 실행한 결과입니다(시간은 머신에 따라 다릅니다).

- **IK 한 스텝(10):** e = (+0.113, −0.160) m, 196 mm; J = [−0.310 −0.250; +0.287 −0.007] m/rad; Δq = (−31.5°, +13.1°)는
  끝점을 목표에서 48 mm 떨어진 곳에 놓습니다. 이어서 3.2 mm, 0.018 mm, 0.000001 mm: 2차 수렴(quadratic convergence)입니다.
- **영공간(11):** 관절 2 = 0.5 rad인 자세에서 J는 랭크 6인 6 × 7 행렬입니다. 영공간 방향은 팔꿈치를 10.3 cm
  움직입니다(관절 3을 43°). 손 드리프트는 J⁺e 항이 있으면 0.010 mm, 없으면 1.9 mm와 0.23°입니다. 관절 1만 같은 37° 움직이면: 416 mm.
- **Weld(12):** 5단계는 19개 행을 풉니다: weld 6, 바닥 접촉 12, 손가락 커플링 1. 5 cm 점프 후 손은
  38 ms(timeconst 0.005 s) 또는 250 ms(0.02 s) 후 1 mm 이내에 들어옵니다. 0.1 s에서는 끝내 들어오지 못하고 정지 상태에서도 6.7 mm 벗어납니다. 0.16 m/s에서의 지연:
  1.6 / 7.2 / 39 mm.
- **파지력(13):** 유지 중 손가락당 법선력 1.25 N; 접선력 0.79 + 0.19 = 0.98 N = m g(분배는
  유일하지 않음); 마찰 사용률 63 %(왼쪽), 들어올릴 때 71 %. 유지/낙하 격자는 42회 실행 모두에서 μ × kp × 0.025 m ≥ 0.98 N과 일치합니다.
- **관절 공간 대 직교 공간(14):** 관절 공간 직선은 390 mm로 직선 경로에서 최대 37.4 mm 벗어납니다. 직교 공간은 381 mm로 0.03 mm 벗어나며,
  IK를 2회(3 ms) 대신 301회(40 ms) 풉니다.
- **Rollout(15):** 상태는 32개의 수(time 1, qpos 16, qvel 15)입니다. 같은 모델: 오차 0. 플래너 모델 h = 10 ms:
  2.2 m/s로 뻗는 동안 최대 16.9 mm 벗어남. qpos만: 52 ms 후 52 mm 벗어남. 33 × 50 스텝: 2 스레드로 12.6 ms.
- **노트(16):** 기준 선형 노트 4개 0.65 s / 11.3 mm; 0차 0.61 s, 덜컹거림(jerkiness) 0.105(대 0.238); 노트 2개 0.33 s,
  7.5 mm; 노트 8개는 1.07 s에 도달한 뒤 162 mm까지 헤맵니다.
- **플래너(17):** 최선 유지 0.65 s / 11.3 mm; MPPI 방식 평균(T = 0.1 std) 0.51 s / 6.0 mm, 덜컹거림 0.093;
  T = 1 std 0.79 s; 교차 엔트로피(엘리트 4개) 0.58 s / 14.0 mm.
- **모델 불일치(18):** 실제 서보가 10× 부드러움: 손이 59 mm 처집니다(모델 6.7 mm). 개루프는 끝내 2 cm 이내에 들지 못하고 46.6 mm;
  잘못된 모델의 MPC는 3회 중 2회가 3.1 s 후 2 cm 이내, 26.5 mm; 올바른 모델로는 0.9 s, 2.7 mm.
- **밀기(19):** 목표는 180 mm 떨어져 있고 직선에서 56° 벗어남; 0.54 / 1.36 / 0.74 s(시드 0–2) 후 10 mm 이내, 최종 5.1 / 1.5 /
  0.3 mm; 2코어에서 계획 주기당 약 40–60 ms(그 환경에서는 실시간이 아님).
