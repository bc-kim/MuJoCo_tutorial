# 1강: 로봇 시뮬레이션 개요와 MuJoCo 기초
[English](README.md)

1강의 예제 코드입니다. 각 스크립트는 하나 이상의 슬라이드에 대응합니다.

| 스크립트 | 슬라이드 | 내용 |
|---|---|---|
| `06_design_check.py` | 9, 10 | 설계 검증: 세 가지 팔 설계를 도달 거리, 경로상의 충돌, 어깨 최대 토크(`mj_inverse`)로 검사하고, 이어서 CAD식 정적 검사와 같은 동작을 네 가지 속도로 수행한 결과를 비교합니다. 그다음 세 설계가 나란히 들어올리기 동작을 하는 뷰어를 엽니다(선반에 닿으면 빨갛게 변함, 빨간 공 = 모터가 한계를 넘음, 빨간 선 = 손이 목표에 못 미치는 거리). 도달/충돌/토크 판정 패널, 실시간 토크 대 한계 플롯, 속도별 막대그래프도 함께 표시합니다. `--no-window`를 주면 파일과 터미널 출력만 |
| `07_controller_tuning.py` | 11 | 제어기 개발: 하나의 PD 제어기를 세 가지 게인(너무 약함, 튜닝됨, 너무 공격적)으로, 지연과 토크 제한이 있는 200 Hz 루프에서 실행합니다. 그다음 세 실행을 나란히 재생하는 뷰어를 엽니다(빨간 고스트 = 목표). ±12 N m 한계에 대한 실시간 각도·토크 플롯과 판정, 각도 플롯을 함께 표시합니다. `--no-window`를 주면 파일과 터미널 출력만 |
| `08_data_generation.py` | 12 | 학습 데이터: 한 장면에서 미끄러지는 상자 16개, 이어서 2,000번의 실험을 몇 초 만에 수행하고 d = v²/(2μg)와 비교한 뒤 데이터셋으로 저장합니다. 그다음 위에서 내려다본 16개 상자를 실시간으로 실행하는 뷰어를 엽니다. 교과서 공식의 정지 지점에 고스트 상자, 속도/마찰 라벨, 시뮬레이션 대 공식 패널, 실시간 거리 대 공식 플롯, 산점도를 함께 표시합니다. `--no-window`를 주면 파일과 터미널 출력만 |
| `09_sim_to_real_gap.py` | 17 | 시뮬레이션과 실제가 다른 이유: 모델 오차, 마찰, 센서 노이즈, 지연(latency)이 있는 팔에 같은 제어기를 적용합니다. 그다음 완벽한 팔, 각 효과, 네 효과를 모두 합친 경우를 나란히 재생하는 뷰어를 엽니다. 실시간 추종 오차(tracking error)·RMS 오차 플롯, RMS 패널(시뮬레이션 대비 ×배수), 오차/RMS 그림을 함께 표시합니다. `--no-window`를 주면 파일과 터미널 출력만 |
| `10_contact_is_binary.py` | 18 | 접촉은 예 아니면 아니오: 같은 팔과 네 가지 효과가 각 스윙의 끝에서 버튼을 눌러야 합니다. 5.6°의 오차가 20/20회 누름을 3/20회로 바꿉니다. 그다음 여섯 팔을 나란히 실행하는 뷰어가 열립니다. 누를 때마다 각 버튼과 램프가 초록 또는 빨강으로 변하고, 패널이 누른 횟수를 세며, 실시간 플롯이 2-9 mm 구간에 대한 버튼 이동량을 보여 줍니다. 이어서 matplotlib 플롯을 표시합니다. `--no-window`를 주면 파일과 터미널 출력만 |
| `11_inside_one_step.py` | 21 | 한 스텝의 내부: 1R 팔이 상자를 칩니다. 그 2 ms 스텝 동안 충돌 검출(collision detection), 구속 풀이(constraint solving), 적분(integration)이 만들어 낸 결과를 출력하고 접촉점과 접촉력을 렌더링합니다. 그다음 바로 그 스텝 직전에 일시 정지된 상태로 뷰어가 열립니다. Right 화살표는 한 단계씩 실행하고(접촉점과 침투 깊이, 이어서 N 단위 힘 화살표, 이어서 새 qvel과 qpos), Space는 밀기 동작을 재생하며, 실시간 플롯이 접촉력과 팔 속도를 보여 줍니다. `--no-window`를 주면 파일과 터미널 출력만 |
| `12_integrators.py` | 28 | 네 가지 적분기로 본 낙하 상자: MuJoCo의 접촉을 사용해 h = 10 ms로 전체 낙하를 계산하고(명시적 오일러(explicit Euler)는 `mj_forward`를 쓰는 자체 루프로, 나머지는 MuJoCo의 `Euler`, `implicit`, `RK4`로), h = 0.1 ms 기준 실행과 비교해 네 레인 영상으로 렌더링합니다. `outputs/integrators_box_drop.mp4`와 `integrators_box_drop.png`를 저장합니다. 그다음 h = 0.1 ms 기준 옆에서 네 가지를 모두 떨어뜨리는 뷰어가 열리며, 금색 상자는 공식에 따른 높이를 나타냅니다. 패널은 오차와 침하를, 실시간 플롯은 오차와 충돌을 보여 주며, Enter로 h를 10 ms와 0.1 s 사이에서 전환합니다. 이어서 matplotlib 플롯을 표시합니다. `--no-window`를 주면 파일과 터미널 출력만. 적분기 이야기의 나머지(첫 스텝들, 스프링, 강한 감쇠)는 3강 `ch03/13_four_integrators.py`에 있습니다 |
| `falling_box.xml` | 32, 34 | MJCF 파일로 작성한 낙하 상자 모델 |
| `01_falling_box_viewer.py` | 33, 34 | 첫 시뮬레이션: 모델을 스텝하고 `launch_passive`로 관찰 |
| `02_model_and_data.py` | 24, 25, 26, 29, 30 | mjModel 대 mjData, 이름 기반 접근, NumPy 뷰와 `.copy()`(이유: MuJoCo 메모리에 대한 뷰, 일반 NumPy와의 비교, 슬라이스 대 단일 숫자, 저장한 상태 복원), 하나의 모델과 여러 데이터, `mj_saveLastXML`. 그다음 뷰어(상자 3개 = mjModel 1개를 공유하는 mjData 3개, 실시간 model/data 패널과 높이 플롯)와 `.copy()` 플롯을 엽니다. `--no-window`를 주면 터미널 출력만 |
| `03_reading_state.py` | 27, 36 | `m.opt`에서 옵션 설정, 매 스텝 `qpos`/`qvel` 읽기, 반암시적 오일러(semi-implicit Euler) 한 스텝을 손으로 검증. 그다음 뷰어(실시간 `m.opt`와 상태 패널, z와 vz 플롯; Space는 일시 정지, Right 화살표 = 손 계산으로 검증하는 `mj_step` 한 번; 0.25배속, 실시간은 `--speed 1`)와 z/vz/ncon 플롯을 엽니다. `--no-window`를 주면 터미널 출력만 |
| `04_save_video.py` | 33, 35 | `mujoco.Renderer`로 30 Hz 프레임을 렌더링해 MP4로 저장, 창 없음 |
| `05_analytic_check.py` | 37 | 데모: z(t) = z0 − ½gt²와 비교하고, 중력과 타임스텝을 바꾸고, 실시간 배율(real-time factor)을 측정합니다. 그다음 세 실험(지구 h = 2 ms, 지구 h = 20 ms, 달)을 금색 "공식" 고스트 상자 옆에 나란히 보여 주는 뷰어를 엽니다. 실시간 오차와 충돌 플롯, 비교 플롯을 함께 표시합니다. `--no-window`를 주면 터미널 출력만 |

출력물(영상, 플롯, 저장된 XML)은 `outputs/`에 저장됩니다.

## 설치

MuJoCo 4.1.0과 Python 3.12에서 테스트했습니다. [uv](https://docs.astral.sh/uv/)를 사용하는 경우 저장소 루트에서:

```bash
uv sync
cd ch01
uv run python 05_analytic_check.py
```

pip를 사용하는 경우:

```bash
pip install mujoco mediapy matplotlib numpy imageio-ffmpeg
```

## 실행

```bash
python -m mujoco.viewer --mjcf=falling_box.xml   # open the model in the viewer
python 01_falling_box_viewer.py                  # macOS: mjpython 01_falling_box_viewer.py
python 02_model_and_data.py
python 03_reading_state.py
python 04_save_video.py                          # Linux server: MUJOCO_GL=egl python 04_save_video.py
python 05_analytic_check.py --show
python 06_design_check.py                        # 1-1 demos: each writes a video and a plot to outputs/
python 07_controller_tuning.py
python 08_data_generation.py
python 09_sim_to_real_gap.py
python 10_contact_is_binary.py
python 11_inside_one_step.py                     # 1-2: one step of a 1R arm hitting a box
python 12_integrators.py                         # 1-2: the falling box with four integrators
```

뷰어에서: 더블클릭으로 바디(body)를 선택하고, Ctrl + 드래그로 밀고, Space로 일시 정지합니다.

## 데모(05)에서 볼 점

- **중력:** 시뮬레이션의 낙하 시간이 지구와 달 모두에서 √(2·0.9/g)와 일치합니다.
- **타임스텝:** 자유 낙하에서 기본 반암시적 오일러 적분기의 오차는 정확히 ½·g·h·t이므로,
  스텝을 10배 키우면 오차도 10배 커집니다(t = 0.4 s에서 3.9 mm 대 39 mm. 슬라이드 28에서 이 상자에 대한 네 가지 적분기를 모두 보여 주며, 이유는 3강에서 설명합니다).
  충돌도 달라집니다. h = 0.002 s에서는 소프트 접촉(soft contact)이 약 26 mm 파고들었다가 회복하고,
  h = 0.02 s에서는 상자가 한 스텝 안에 멈춥니다. 이에 대한 설명과 튜닝은 3강에서 다룹니다.
- **실시간 배율:** 렌더링 없이 실행하면 상자는 실시간보다 수백~수천 배 빠르게 실행되며,
  배율은 h에 비례합니다.

## 1-1 데모(06-10)에서 볼 점

- **06 설계 검증:** 설계 A는 9 cm가 모자라고, B는 15 N·m 모터로 통과하며(최대 12.1 N·m),
  C는 도달은 하지만 선반에 부딪히고 20 N·m가 필요합니다. 링크가 길다고 자동으로 더 좋은 것은 아닙니다.
  CAD만으로는 왜 안 될까요? 정적 검사(가장 불리한 자세에서의 중력)는 설계 B에 대해 12.8 N·m를 주지만, 같은
  경로를 0.7 s에 수행하면 23.3 N·m, 0.5 s에 수행하면 45.7 N·m가 필요합니다(`outputs/design_check_speed.png`).
- **07 제어기 튜닝:** 게인이 너무 작으면 중력 때문에 30° 처지고, 게인이 너무 크고 감쇠가 작은 데다
  한 샘플의 지연까지 더해지면 토크 한계에 부딪히며 진동합니다. 실제 하드웨어라면 이 실행으로 감속기가 부서집니다.
- **08 데이터 생성:** 2,000번의 실행이 몇 초 만에 끝나고 교과서 공식과 일치하므로
  (차이의 중앙값 약 0.4 %), 이 데이터를 학습에 믿고 쓸 수 있습니다.
- **09 Sim-to-real 격차:** 각 효과는 단독으로는 작습니다. 노이즈와 지연의 영향이 가장 크며, 네 가지가 모두 합쳐지면
  추종 오차가 모델에서보다 약 20배 커집니다.
- **10 접촉은 이진적:** 같은 팔이 버튼을 눌러야 합니다(2-9 mm 이동을 누름으로 인정). 모델 오차와
  관절 마찰이 있어도 20/20회 누르지만, 센서 노이즈는 6/20, 지연은 4/20(엔드 스톱에 세게 부딪힘), 네 가지 모두는
  3/20입니다. 0.45 m 팔 끝에서 5.6°는 약 44 mm입니다.

## 1-2 데모(11, 12)에서 볼 점

- **11 한 스텝의 내부:** 충돌의 첫 스텝에서 충돌 검출은 6개의 접촉(팁-상자 2개,
  상자-바닥 4개)을 찾고, 구속 풀이는 팁에서 5.8 N의 미는 힘과 4.9 N의 바닥 마찰력을 내며, 적분은
  팔을 0.397에서 0.340 rad/s로 감속시키고 상자를 움직이기 시작합니다. 이 모든 것이 h = 2 ms 안에 일어납니다.
- **12 적분기(낙하 상자):** h = 10 ms와 MuJoCo의 접촉을 사용할 때, t = 0.4 s에서 명시적 오일러는 공식보다 19.6 mm
  위에, 반암시적 오일러와 암시적 오일러는 19.6 mm 아래에 있고, RK4는 정확합니다. 충돌 시 명시적 오일러는 71 mm 파고들었다가
  115 mm 튀어 오르고, 반암시적(MuJoCo `Euler`)은 28 mm 파고들었다가 17 mm 반발하며, MuJoCo `implicit`은 `Euler`와
  같은 값을 줍니다(중력만 있고 속도 의존 힘이 없음). RK4는 29.5 mm 파고들고 반발이 없어 h = 0.1 ms
  기준(30.1 mm)과 같습니다. 새 속도를 사용하는 자체 오일러 루프는 MuJoCo `Euler`와 0.0 m까지 일치합니다. h = 0.1 s에서의
  첫 스텝들, 스프링, 강한 감쇠는 3강(`ch03/13_four_integrators.py`, 슬라이드 17-22)에 있습니다.
