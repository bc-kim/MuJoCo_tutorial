# 1강: 로봇 시뮬레이션 개요와 MuJoCo 기초
[English](README.md)

1강의 예제 코드입니다. 각 스크립트는 하나 이상의 슬라이드에 대응합니다. 스크립트는 이 폴더(`ch01`)에서 실행합니다.

## 설치와 실행

MuJoCo 4.1.0과 Python 3.12에서 테스트했습니다. [uv](https://docs.astral.sh/uv/)를 사용하는 경우 저장소 루트에서:

```bash
uv sync
cd ch01
uv run 01_falling_box_viewer.py
```

- 모든 스크립트를 같은 방식으로 실행합니다: `uv run 02_model_and_data.py`, `uv run 05_analytic_check.py`, ...
- `uv sync`가 만든 `.venv`를 활성화한 상태라면 `python 01_falling_box_viewer.py`로도 실행할 수 있습니다.
- macOS: 뷰어 창(`launch_passive`)에는 `mjpython`이 필요합니다: `uv run mjpython 01_falling_box_viewer.py`.
- 디스플레이가 없는 Linux 서버: `MUJOCO_GL=egl uv run 04_save_video.py` (또는 `--no-window`를 준 스크립트, 예: `MUJOCO_GL=egl uv run 12_integrators.py --no-window`).
- 모델 파일만 MuJoCo 뷰어로 열기: `uv run python -m mujoco.viewer --mjcf=falling_box.xml`.

pip를 사용하는 경우:

```bash
pip install mujoco mediapy matplotlib numpy imageio-ffmpeg
```

대부분의 스크립트는 먼저 결과를 터미널에 출력하고, 이어서 MuJoCo 뷰어 창을 열며, 창을 닫으면 matplotlib 플롯을 보여 줍니다. `--no-window`를 주면 창을 열지 않습니다(터미널 출력과 저장 파일만). 출력물(영상, 플롯, 저장된 XML, 데이터셋)은 `outputs/`에 저장됩니다.

## 뷰어 키

02-12번 스크립트는 물리 스텝을 직접 진행하며 다음 키를 처리합니다(각 창의 왼쪽 아래 패널에도 표시됩니다):

| 키 | 동작 |
|---|---|
| Space | 일시 정지 / 재개 |
| Right 화살표 | 일시 정지 중 한 스텝 진행(03, 05-12. 스텝 크기는 패널에 표시되며, 11에서는 한 단계) |
| Backspace | 리셋: 상자를 다시 떨어뜨리기 / 처음부터 다시 |
| 창 닫기 | 스크립트 계속 진행(대개 matplotlib 플롯 표시) |

- 오버레이 공간을 위해 양쪽 UI 패널을 숨겨 두었습니다. Tab(왼쪽)과 Shift+Tab(오른쪽)으로 다시 표시합니다.
- 마우스(MuJoCo 뷰어): 더블클릭으로 바디(body)를 선택하고, Ctrl + 드래그로 밉니다.
- 02에는 Right 화살표 스텝이 없습니다. 12에는 Enter(h 전환)가 추가됩니다. 01에는 키 콜백(key callback)이 없습니다(해당 항목 참고).

## 스크립트

### `01_falling_box_viewer.py` · 슬라이드 33, 34
**해 보기:** `uv run 01_falling_box_viewer.py` (macOS: `uv run mjpython 01_falling_box_viewer.py`). 상자를 더블클릭해 선택하고 Ctrl + 드래그로 밉니다. 창을 닫으면 종료됩니다.

- 첫 시뮬레이션: MJCF 문자열로 쓴 모델을 mjModel로 컴파일하고, `mj_step`으로 스텝하며 `launch_passive`로 관찰합니다.
- 루프가 매 타임스텝의 남은 시간만큼 대기하므로 상자가 실시간 속도로 떨어집니다.
- 여기서는 Space로 일시 정지되지 않습니다: 스크립트가 물리 스텝을 직접 진행하고 키 콜백이 없기 때문입니다.

### `02_model_and_data.py` · 슬라이드 24, 25, 26, 29, 30
**해 보기:** Space로 일시 정지/재개, Backspace로 상자를 다시 떨어뜨립니다. 뷰어를 닫으면 `.copy()` 플롯이 나옵니다. `--no-window`: 터미널 출력만(창 없음).

- mjModel 대 mjData, 이름 기반 접근.
- NumPy 뷰와 `.copy()`(이유: MuJoCo 메모리에 대한 뷰, 일반 NumPy와의 비교, 슬라이스 대 단일 숫자, 저장한 상태 복원).
- 하나의 모델과 여러 데이터, `mj_saveLastXML`.
- `outputs/falling_box_saved.xml`과 `outputs/copy_vs_view.png`를 저장합니다.

**창:** 상자 3개 = mjModel 1개를 공유하는 mjData 3개, 실시간 model/data 패널과 높이 플롯. 이어서 `.copy()` 플롯.

### `03_reading_state.py` · 슬라이드 27, 36
**해 보기:** Space로 일시 정지한 뒤 Right 화살표 = `mj_step` 한 번, 패널에서 손 계산으로 검증합니다. Backspace로 상자를 다시 떨어뜨립니다. 0.25배속으로 재생되며, 실시간은 `--speed 1`. `--no-window`: 터미널 출력만.

- `m.opt`에서 옵션 설정, 매 스텝 `qpos`/`qvel` 읽기.
- 반암시적 오일러(semi-implicit Euler) 한 스텝을 손으로 검증.
- `outputs/reading_state.png`를 저장합니다.

**창:** 실시간 `m.opt`와 상태 패널, z와 vz 플롯. 이어서 z/vz/ncon 플롯.

### `04_save_video.py` · 슬라이드 33, 35
**해 보기:** 누를 것 없음: 창이 없습니다. Linux 서버: `MUJOCO_GL=egl uv run 04_save_video.py`.

- `mujoco.Renderer`로 30 Hz 프레임을 렌더링해 MP4로 저장합니다(물리는 500 Hz, 그림은 30 Hz).
- `outputs/falling_box.mp4`를 저장합니다.

### `05_analytic_check.py` · 슬라이드 37
**해 보기:** Space로 일시 정지, 일시 정지 중 Right 화살표로 2 ms 진행, Backspace로 상자를 다시 떨어뜨립니다. 0.25배속으로 재생되며, 실시간은 `--speed 1`. 뷰어를 닫으면 비교 플롯이 나옵니다. `--no-window`: 터미널 출력과 저장된 플롯만.

- 데모: z(t) = z0 − ½gt²와 비교.
- 중력과 타임스텝을 바꾸고, 실시간 배율(real-time factor)을 측정.
- `outputs/analytic_check.png`를 저장합니다.

**창:** 세 실험(지구 h = 2 ms, 지구 h = 20 ms, 달)을 금색 "공식" 고스트 상자 옆에 나란히 표시, 실시간 오차와 충돌 플롯. 이어서 비교 플롯.

### `06_design_check.py` · 슬라이드 9, 10
**해 보기:** Space로 일시 정지, 일시 정지 중 Right 화살표로 2 ms 진행, Backspace로 처음부터 다시. 0.5배속으로 재생됩니다. 뷰어를 닫으면 속도별 막대그래프가 나옵니다. `--no-window`를 주면 파일과 터미널 출력만.

- 설계 검증: 세 가지 팔 설계를 도달 거리, 경로상의 충돌, 어깨 최대 토크(`mj_inverse`)로 검사합니다.
- 이어서 CAD식 정적 검사와 같은 동작을 네 가지 속도로 수행한 결과를 비교합니다.
- `outputs/design_check.mp4`, `design_check.png`, `design_check_speed.png`를 저장하고 표를 출력합니다.

**창:** 세 설계가 나란히 들어올리기 동작을 수행(선반에 닿으면 빨갛게 변함, 빨간 공 = 모터가 한계를 넘음, 빨간 선 = 손이 목표에 못 미치는 거리), 도달/충돌/토크 판정 패널, 실시간 토크 대 한계 플롯. 이어서 속도별 막대그래프.

### `07_controller_tuning.py` · 슬라이드 11
**해 보기:** Space로 일시 정지, 일시 정지 중 Right 화살표로 1 ms 진행, Backspace로 처음부터 다시. 뷰어를 닫으면 각도 플롯이 나옵니다. `--no-window`를 주면 파일과 터미널 출력만.

- 제어기 개발: 하나의 PD 제어기를 세 가지 게인(너무 약함, 튜닝됨, 너무 공격적)으로 실행.
- 지연과 토크 제한이 있는 200 Hz 루프.
- `outputs/controller_tuning.mp4`, `controller_tuning.png`, `controller_tuning_frame.png`를 저장하고 표를 출력합니다.

**창:** 세 실행을 나란히 재생(빨간 고스트 = 목표), ±12 N m 한계에 대한 실시간 각도·토크 플롯과 판정. 이어서 각도 플롯.

### `08_data_generation.py` · 슬라이드 12
**해 보기:** Space로 일시 정지, 일시 정지 중 Right 화살표로 2 ms 진행, Backspace로 처음부터 다시. 뷰어를 닫으면 산점도가 나옵니다. `--no-window`를 주면 파일과 터미널 출력만.

- 학습 데이터: 한 장면에서 미끄러지는 상자 16개.
- 이어서 2,000번의 실험을 몇 초 만에 수행하고 d = v²/(2μg)와 비교한 뒤 데이터셋으로 저장합니다.
- `outputs/data_generation.mp4`, `data_generation.png`, `data_generation_frame.png`, `sliding_dataset.npz`를 저장합니다.

**창:** 위에서 내려다본 16개 상자를 실시간으로 실행, 교과서 공식의 정지 지점에 고스트 상자, 속도/마찰 라벨, 시뮬레이션 대 공식 패널, 실시간 거리 대 공식 플롯. 이어서 산점도.

### `09_sim_to_real_gap.py` · 슬라이드 17
**해 보기:** Space로 일시 정지, 일시 정지 중 Right 화살표로 1 ms 진행, Backspace로 처음부터 다시. 뷰어를 닫으면 오차/RMS 그림이 나옵니다. `--no-window`를 주면 파일과 터미널 출력만.

- 시뮬레이션과 실제가 다른 이유: 모델 오차, 마찰, 센서 노이즈, 지연(latency)이 있는 팔에 같은 제어기를 적용합니다.
- `outputs/sim_to_real_gap.mp4`, `sim_to_real_gap.png`, `sim_to_real_gap_frame.png`를 저장하고 표를 출력합니다.

**창:** 완벽한 팔, 각 효과, 네 효과를 모두 합친 경우를 나란히 재생, 실시간 추종 오차(tracking error)·RMS 오차 플롯, RMS 패널(시뮬레이션 대비 ×배수). 이어서 오차/RMS 그림.

### `10_contact_is_binary.py` · 슬라이드 18
**해 보기:** Space로 일시 정지, 일시 정지 중 Right 화살표로 10 ms 진행, Backspace로 다시 실행. 0.5배속으로 재생되며, 실시간은 `--speed 1`. 뷰어를 닫으면 플롯이 나옵니다. `--no-window`를 주면 파일과 터미널 출력만.

- 접촉은 예 아니면 아니오: 같은 팔과 네 가지 효과가 각 스윙의 끝에서 버튼을 눌러야 합니다.
- 5.6°의 오차가 20/20회 누름을 3/20회로 바꿉니다.
- `outputs/contact_is_binary.mp4`, `contact_is_binary.png`, `contact_is_binary_frame.png`를 저장하고 표를 출력합니다.

**창:** 여섯 팔을 나란히 실행. 누를 때마다 각 버튼과 램프가 초록 또는 빨강으로 변하고, 패널이 누른 횟수를 세며, 실시간 플롯이 2-9 mm 구간에 대한 버튼 이동량을 보여 줍니다. 이어서 matplotlib 플롯.

### `11_inside_one_step.py` · 슬라이드 21
**해 보기:** 뷰어가 **일시 정지** 상태로 열립니다. **Right 화살표**를 누르면 한 단계씩 실행됩니다(1: 접촉점, 2: 힘 화살표, 3: 새 qvel/qpos). **Space**를 누르면 밀기 동작이 0.25배속으로 재생됩니다(실시간은 `--speed 1`). Backspace는 충돌 직전 스텝으로 되돌립니다. 창을 닫으면 스크립트가 끝납니다(플롯 없음). `--no-window`를 주면 터미널 출력과 저장된 PNG만.

- 한 스텝의 내부: 1R 팔이 상자를 칩니다.
- 그 2 ms 스텝 동안 충돌 검출(collision detection), 구속 풀이(constraint solving), 적분(integration)이 만들어 낸 결과를 출력하고 접촉점과 접촉력을 렌더링합니다.
- `outputs/inside_one_step.png`를 저장합니다.

**창:** 바로 그 스텝 직전에 일시 정지된 상태로 열립니다. Right 화살표는 한 단계씩 실행합니다: 접촉점(노랑)과 침투 깊이, 이어서 N 단위 힘 화살표(빨강), 이어서 새 qvel과 qpos(패널에 이전 -> 새 값 표시). Space는 밀기 동작을 재생하며, 실시간 플롯이 접촉력과 팔 속도를 보여 줍니다.

### `12_integrators.py` · 슬라이드 28
**해 보기:** **Enter**로 h를 10 ms와 0.1 s 사이에서 전환하고 다시 떨어뜨립니다. Space로 일시 정지, 일시 정지 중 Right 화살표로 h 한 스텝 진행, Backspace로 다시 떨어뜨립니다. 0.25배속으로 재생되며, 실시간은 `--speed 1`. 뷰어를 닫으면 플롯이 나옵니다. `--no-window`를 주면 파일과 터미널 출력만.

- 네 가지 적분기로 본 낙하 상자: MuJoCo의 접촉을 사용해 h = 10 ms로 전체 낙하를 계산합니다.
- 명시적 오일러(explicit Euler)는 `mj_forward`를 쓰는 자체 루프로, 나머지는 MuJoCo의 `Euler`, `implicit`, `RK4`로 스텝합니다.
- h = 0.1 ms 기준 실행과 비교해 네 레인 영상으로 렌더링합니다.
- `outputs/integrators_box_drop.mp4`와 `integrators_box_drop.png`를 저장합니다.
- 적분기 이야기의 나머지(첫 스텝들, 스프링, 강한 감쇠)는 3강 `ch03/13_four_integrators.py`에 있습니다.

**창:** h = 0.1 ms 기준 옆에서 네 가지를 모두 떨어뜨리며, 금색 상자는 공식에 따른 높이를 나타냅니다. 패널은 오차와 침하를, 실시간 플롯은 오차와 충돌을 보여 줍니다. 이어서 matplotlib 플롯.

## 기타 파일

| 파일 | 슬라이드 | 설명 |
|---|---|---|
| `viz.py` | – | 뷰어 창용 헬퍼 모듈(직접 실행하지 않음): `Keys` 키 콜백(Space, Right 화살표, Backspace), 텍스트 패널, 실시간 플롯, 한 장면에 여러 모델 그리기, 창을 닫을 때 창이 완전히 사라질 때까지 기다리는 수정. `ch02/viz.py`와 같은 파일 |
| `falling_box.xml` | 32, 34 | MJCF 파일로 작성한 낙하 상자 모델(02, 03, 04, 05, 12에서 사용) |

## 볼 점

### 데모(05)

- **중력:** 시뮬레이션의 낙하 시간이 지구와 달 모두에서 √(2·0.9/g)와 일치합니다.
- **타임스텝:** 자유 낙하에서 기본 반암시적 오일러 적분기의 오차는 정확히 ½·g·h·t이므로,
  스텝을 10배 키우면 오차도 10배 커집니다(t = 0.4 s에서 3.9 mm 대 39 mm. 슬라이드 28에서 이 상자에 대한 네 가지 적분기를 모두 보여 주며, 이유는 3강에서 설명합니다).
  충돌도 달라집니다. h = 0.002 s에서는 소프트 접촉(soft contact)이 약 26 mm 파고들었다가 회복하고,
  h = 0.02 s에서는 상자가 한 스텝 안에 멈춥니다. 이에 대한 설명과 튜닝은 3강에서 다룹니다.
- **실시간 배율:** 렌더링 없이 실행하면 상자는 실시간보다 수백~수천 배 빠르게 실행되며,
  배율은 h에 비례합니다.

### 1-1 데모(06-10)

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

### 1-2 데모(11, 12)

- **11 한 스텝의 내부:** 충돌의 첫 스텝에서 충돌 검출은 6개의 접촉(팁-상자 2개,
  상자-바닥 4개)을 찾고, 구속 풀이는 팁에서 5.8 N의 미는 힘과 4.9 N의 바닥 마찰력을 내며, 적분은
  팔을 0.397에서 0.340 rad/s로 감속시키고 상자를 움직이기 시작합니다. 이 모든 것이 h = 2 ms 안에 일어납니다.
- **12 적분기(낙하 상자):** h = 10 ms와 MuJoCo의 접촉을 사용할 때, t = 0.4 s에서 명시적 오일러는 공식보다 19.6 mm
  위에, 반암시적 오일러와 암시적 오일러는 19.6 mm 아래에 있고, RK4는 정확합니다. 충돌 시 명시적 오일러는 71 mm 파고들었다가
  115 mm 튀어 오르고, 반암시적(MuJoCo `Euler`)은 28 mm 파고들었다가 17 mm 반발하며, MuJoCo `implicit`은 `Euler`와
  같은 값을 줍니다(중력만 있고 속도 의존 힘이 없음). RK4는 29.5 mm 파고들고 반발이 없어 h = 0.1 ms
  기준(30.1 mm)과 같습니다. 새 속도를 사용하는 자체 오일러 루프는 MuJoCo `Euler`와 0.0 m까지 일치합니다. h = 0.1 s에서의
  첫 스텝들, 스프링, 강한 감쇠는 3강(`ch03/13_four_integrators.py`, 슬라이드 17-22)에 있습니다.
