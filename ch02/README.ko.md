# 2강: MJCF 로봇 모델링과 충돌 형상
[English](README.md)

2강 예제 코드입니다. 모든 명령은 이 폴더(`ch02`)에서 실행합니다. 각 스크립트는 하나 이상의 슬라이드에 대응하며, 아래에서는 파일 순서(01, 02, 03 ...)대로 슬라이드 번호와 함께 정리했습니다.

## 설치와 실행

MuJoCo 4.1.0과 Python 3.12에서 테스트했습니다. [uv](https://docs.astral.sh/uv/)를 사용할 경우 저장소 루트에서:

```bash
uv sync --all-extras
cd ch02
uv run 01_compiler_angle.py
```

(이 강의에 필요한 패키지는 `uv sync`만으로 모두 설치됩니다. `--all-extras`는 이후 강의의 패키지를 추가로 설치합니다.)

- 각 스크립트는 `uv run <script>.py`로 실행합니다. 예: `uv run 12_mug_demo.py`. `uv run`은 `.venv`를 활성화하지 않아도 프로젝트의 `.venv`를 사용합니다.
- `.venv`를 직접 활성화했다면 `python 12_mug_demo.py`도 똑같이 동작합니다.
- XML 파일을 MuJoCo 기본 뷰어로 열기: `uv run python -m mujoco.viewer --mjcf=two_link.xml`.
- **macOS:** 뷰어를 여는 스크립트는 `python` 대신 `mjpython`으로 실행해야 합니다: `uv run mjpython 01_compiler_angle.py`.
- 번호가 붙은 모든 스크립트는 `--no-window`를 받습니다. 모든 창을 건너뛰고 터미널 출력과 저장 파일만 남깁니다. 예: `uv run 03_mass_inertia.py --no-window`. 04, 06, 08, 12에서는 `--headless`도 `--no-window`의 다른 이름으로 여전히 동작합니다.

uv 대신 pip를 사용할 경우:

```bash
pip install mujoco mediapy matplotlib numpy scipy trimesh manifold3d coacd robot_descriptions
```

처음 실행하기 전에 알아 둘 점:

- Menagerie 모델과 Panda URDF는 처음 실행할 때 `robot_descriptions`가 내려받습니다(`~/.cache/robot_descriptions`에 저장). 스크립트 01, 02, 06, 07, 08이 이를 사용하므로 첫 실행이 더 오래 걸립니다.
- V-HACD(`pip install vhacdx`)와 `obj2mjcf`는 선택 사항이며, `11_coacd_decompose.py`는 설치되어 있을 때만 이를 사용합니다.
- `14_cad_checks.py`와 `15_sdf_mug.py`는 trimesh로 머그의 컵과 손잡이를 하나의 솔리드로 병합하는데, 여기에는 `manifold3d`가 필요합니다(저장소의 의존성이므로 `uv sync`가 설치합니다).
- 이 머그에서 CoACD는 threshold 하나당 1–3분이 걸리므로, `mug.py`는 조각들을 `outputs/mug_coacd_<threshold>/`에 캐시합니다. `11_coacd_decompose.py`를 먼저 실행하십시오. 처음 실행하면 threshold 네 개를 병렬로 분해하며(약 3분), 이후 실행과 `12_mug_demo.py`는 몇 초면 끝납니다. 12, 15, 16은 threshold 0.05 조각이 캐시되어 있지 않으면 먼저 CoACD를 실행합니다.
- 출력물(이미지, 그래프, 슬라이드 영상, 메시, 저장된 XML, `model.txt`)은 `outputs/`에 저장됩니다. 스크립트 02, 03, 04, 07, 10, 12, 15, 16은 실행할 때마다 영상을 렌더링하며, GPU가 없는 컴퓨터에서는 몇 분이 걸립니다(15와 16은 `--no-video`로 건너뛸 수 있음).

## 뷰어 키

번호가 붙은 모든 스크립트는 먼저 결과를 터미널에 출력한 다음, 같은 개념을 보여 주는 창을 엽니다(텍스트 패널과 실시간 그래프가 있는 MuJoCo 뷰어; 스크립트 10은 matplotlib 그래프도 띄웁니다). 각 뷰어의 왼쪽 아래 패널에 해당 키가 표시됩니다. 모든 뷰어에 공통인 키(`viz.py`):

| 키 | 동작 |
|---|---|
| **Space** | 일시정지 / 재개(뷰어는 일시정지가 아니라 실행 상태로 시작) |
| **Right arrow** | 일시정지 중 한 스텝 진행 |
| **Backspace** | 재시작(스크립트에 따라 처음부터 / 다시 떨어뜨리기 / 다시 재생) |
| 창 닫기 | 스크립트 계속 진행(10에서는 이어서 matplotlib 그래프가 열림; 나머지 스크립트는 종료) |

- 측면 UI 패널은 숨겨진 상태로 시작합니다. **Tab** / **Shift+Tab**으로 표시합니다.
- MuJoCo 뷰어 자체의 키도 그대로 동작합니다. 예: **2** / **3**은 visual / collision geom 그룹, **H**는 볼록 껍질(convex hull), **I** / **J** / **E**는 관성 상자, 관절, 좌표계(frame) 표시를 켜고 끕니다.
- 움직임이 빠른 스크립트는 `--speed`를 받습니다(예: 슬로 모션은 `--speed 0.25`): 01, 04, 09, 10, 12, 13, 15, 16.

## 스크립트

### `01_compiler_angle.py` · 슬라이드 6, 7, 8, 9

**해 보기:** `uv run 01_compiler_angle.py`로 실행해 터미널 출력을 읽은 뒤, 창에서 포인터 세 개를 지켜봅니다. 시뮬레이션 시간 20초 후 밀기가 끝납니다(패널에 "finished"). 슬로 모션은 `--speed 0.5`.

- 최상위 섹션 7개를 모두 담은 슬라이드 6의 진자 파일과 각 섹션이 만들어 낸 것.
- 요소와 속성 이름을 잘못 썼을 때의 오류.
- 컴파일 후 `compiler`, `default`, `option`에서 남는 것(`m.compiler` / `m.default`는 AttributeError를 발생시키지만 mjSpec에는 여전히 남아 있음).
- `angle`, `autolimits`, `inertiafromgeom`, `meshdir`의 실제 동작.

**창:** 같은 `range="0 90"`을 서로 다르게(degree / radian / `limited="false"`) 컴파일한 포인터 세 개를 같은 토크로 밀면, 하나는 90°에서, 하나는 14.3바퀴 후에 멈추고, 하나는 멈추지 않음; 한계선, 실시간 `jnt_range` 패널, q(t) 그래프.

### `02_joint_types.py` · 슬라이드 11, 12

**해 보기:** `uv run 02_joint_types.py`. 첫 실행에서 Go2 모델을 내려받으며, 창이 열리기 전에 영상을 먼저 렌더링합니다.

- free, ball, slide, hinge 관절의 nq/nv.
- `mj_differentiatePos`와 단순 차분의 비교.
- `outputs/joint_types.mp4`(슬라이드 11 영상)도 저장.

**창:** 네 가지 관절 유형이 나란히 움직이며 실시간 qpos/qvel(7 vs 6, 4 vs 3)과 각속도 화살표 표시; 실제 ω, `mj_differentiatePos`, 단순 쿼터니언 차분의 그래프.

### `03_mass_inertia.py` · 슬라이드 13

**해 보기:** `uv run 03_mass_inertia.py`. **Backspace**를 누르면 네 상자에 토크 펄스를 다시 가합니다.

- m = ρV와 Iₓₓ = ⅓m(b² + c²)를 MuJoCo 결과와 비교.
- 밀도(density), `shellinertia`, 명시적 `<inertial>`.
- `outputs/inertia_spin.mp4`(슬라이드 13 영상)도 저장.

**창:** 똑같은 상자 네 개(물, 알루미늄, 1 mm 셸, CAD 값)에 같은 토크 펄스를 가함; 관성 상자를 그리고, 패널에서 질량, I_zz, ω = τt/I_zz를 비교하며, 회전 속도 그래프 표시.

### `04_two_link_arm.py` · 슬라이드 5, 10, 15

**해 보기:** `uv run 04_two_link_arm.py --speed 0.25`(슬로 모션). **Backspace**를 누르면 팔이 다시 흔들립니다.

- 4절의 루프가 슬라이드 5의 시뮬레이션 스크립트 그림에 해당.
- 기구학 트리(kinematic tree), `<default>`에서 온 값, `ee` site와 순기구학(forward kinematics)의 비교, 자유 진동.
- `outputs/two_link_swing.mp4`(슬라이드 15 영상)도 저장.

**창:** 트리/디폴트 패널, site와 수작업 FK 고스트(차이를 실시간 표시), 엔드이펙터 궤적, 관절 속도 그래프.

### `05_default_classes.py` · 슬라이드 16, 26

**해 보기:** `uv run 05_default_classes.py`. 창에서 **2**와 **3**을 눌러 visual 그룹과 collision 그룹을 켜고 끕니다.

- 클래스 상속.
- 한 번의 수정으로 팔 전체의 감쇠(damping) 변경.
- visual 그룹과 collision 그룹.
- `outputs/arm_classes.png`(group 2 / group 3 / 둘 다)와 `outputs/arm_classes_sphere.png`(클래스에 `type="mesh"`가 있을 때와 없을 때의 visual 그룹: 슬라이드 16의 그림) 저장.

**창:** 슬라이드 버전(구 형태 visual) / 공이 있는 `arm_classes.xml` / damping 5가 나란히 회전; class/group/contype 패널, 실시간 공 접촉, damping 1과 5의 j1 속도 그래프.

### `06_menagerie_and_urdf.py` · 슬라이드 17, 18, 19

**해 보기:** `uv run 06_menagerie_and_urdf.py`. 첫 실행에서 Panda 모델을 내려받습니다. 뷰어는 마지막에 열리며, **3**을 누르면 충돌 geom이 보이고 **2**를 누르면 visual geom이 숨겨집니다. **Backspace**는 두 팔을 다시 home 자세로 되돌립니다.

- Menagerie Panda.
- Panda URDF를 불러와 `mj_saveLastXML`로 저장하고 Menagerie와 비교.

**창:** Menagerie Panda(액추에이터 있음, home 자세 유지) 옆에 변환된 URDF(액추에이터 없음, 힘없이 늘어지며 떨어짐); 비교 패널과 link7 높이 그래프.

### `07_mjspec.py` · 슬라이드 20, 21

**해 보기:** `uv run 07_mjspec.py`. 첫 실행에서 UR5e와 2F-85를 내려받으며, 창이 열리기 전에 영상을 먼저 렌더링합니다.

- 슬라이드 20 코드.
- 불러온 파일 수정.
- 생성, 무작위화, 부착(UR5e + Robotiq 2F-85), 간단한 설계 탐색.
- `outputs/*.xml`, `outputs/mjspec.png`, `outputs/mjspec_scene.mp4`(슬라이드 21 영상: 같은 장면, 카메라 네 대) 저장.

**창:** 모든 결과를 한 장면에 표시(지형, 7링크 팔, 그리퍼가 반복 개폐하는 UR5e + 2F-85, 두 목표에 모두 도달하는 최적 설계, 2초마다 새 무작위 물체); 설계 탐색 그래프.

### `08_check_model.py` · 슬라이드 22

**해 보기:** `uv run 08_check_model.py`. 점검 옵션을 켠 상태로 뷰어가 열립니다. **I**(관성 상자), **J**(관절), **E**(좌표계, 순환), **0**–**5**(geom 그룹, 3 = collision)로 켜고 끕니다.

- 슬라이드 22의 수치, `mj_printModel`.
- 충돌 geom, 관성 상자, 관절 축, 좌표계를 표시한 그림.

**창:** 이 옵션들을 켠 Panda 옆에 정상 2링크 팔과 망가진(관성 100배) 2링크 팔; 링크별 관성 상자 패널, j2 속도 그래프.

### `09_collision_filtering.py` · 슬라이드 26

**해 보기:** `uv run 09_collision_filtering.py`(기본 0.5배속; 실시간은 `--speed 1`).

- contype/conaffinity 규칙으로 먼저 예측한 뒤 MuJoCo의 접촉과 대조.

**창:** 구들을 서로 위로 떨어뜨림(로봇끼리는 겹치고, 물체는 그 위에 놓이며, visual은 바닥을 통과해 떨어짐); "seen" 열이 있는 규칙 표, 실시간 접촉 쌍, 높이 그래프.

### `10_convex_hull.py` · 슬라이드 27, 28, 29

**해 보기:** `uv run 10_convex_hull.py`(기본 0.5배속; 실시간은 `--speed 1`). **H**로 껍질 표시를 켜고 끄며, **Backspace**로 공을 다시 떨어뜨립니다. 뷰어를 닫으면 두 번째 창인 2D 그래프가 열립니다.

- 2D에서의 conv(S).
- 메시 껍질과 `maxhullvert`.
- 단일 껍질 위의 공과 직접 배치한 프리미티브(primitive) 위의 공 비교.
- `outputs/ball_drop.mp4`(슬라이드 29 영상) 저장.

**창:** 단일 껍질 / 프리미티브 21개 / `maxhullvert=8`을 나란히 띄운 뷰어, 껍질 표시, 공 낙하, 높이 그래프; 이어서 2D conv(S) 그래프.

### `11_coacd_decompose.py` · 슬라이드 31, 32, 33, 35

**해 보기:** `uv run 11_coacd_decompose.py`. 첫 실행에서는 CoACD를 실행합니다(threshold당 1–3분, 네 개를 병렬로 약 3분). 이후 실행은 몇 초면 끝납니다. 창(0.5배속)에서 **2** / **3**으로 visual 메시 / 조각을 켜고 끄며, **Backspace**로 공을 다시 떨어뜨립니다. 그다음: `uv run python -m mujoco.viewer --mjcf=outputs/mug_coacd.xml`(3을 누르면 충돌 조각, 2를 누르면 visual 메시 숨김).

- 머그에 CoACD 적용, threshold 스윕.
- 조각마다 메시 에셋 하나와 충돌 geom 하나씩 작성.
- `outputs/coacd_pieces.png`(슬라이드 32) 저장.
- 조각은 `outputs/mug_coacd_<threshold>/`에 캐시되며, 다시 분해하려면 이 폴더들을 지웁니다.

**창:** 단일 껍질 + threshold 네 개를 나란히 표시, 조각별 색칠, 각각에 공 하나, 손잡이 구멍 표시가 초록(열림) 또는 빨강(막힘), 실시간 스윕 표, 공 높이 그래프.

### `12_mug_demo.py` · 슬라이드 36

**해 보기:** `uv run 12_mug_demo.py`(왼쪽 모델 A, 오른쪽 모델 B). 끝까지 실행되면 멈추며, **Backspace**로 다시 재생합니다. **3**을 누르면 B의 충돌 조각이 보입니다(2는 visual 메시 숨김). 이어서 다른 threshold는 `uv run 12_mug_demo.py --threshold 0.1`, 슬로 모션은 `--speed 0.5`.

- 데모: 모델 A와 모델 B를 나란히 비교(공, 손잡이, 접촉, 스텝당 시간)한 뒤 다른 threshold 비교.
- `outputs/mug_demo.png`와 `outputs/mug_demo.mp4`(슬라이드 36 영상) 저장.

**창:** A와 B의 실시간 공 높이, 들어 올림 높이, 접촉 수와 µs/step; 들어 올림 및 접촉 수 그래프.

### `13_shapes_and_costs.py` · 슬라이드 24, 25

**해 보기:** `uv run 13_shapes_and_costs.py`. **Backspace**로 형상들을 다시 떨어뜨립니다.

- 프리미티브는 숫자 몇 개, 메시는 정점과 면: 머그의 구성(watertight, 법선, 셸 2개).
- `outputs/primitives.png`와 `outputs/mug_mesh.png` 저장.
- 이어서 종류별로 맞닿은 50쌍(구, 캡슐, 상자, 원기둥, 머그 껍질; 바닥 위 및 서로 간)에 대해 `mj_collision` 시간 측정.

**창:** 각 형상을 하나씩 바닥에 떨어뜨리고 접촉점을 표시하고 개수를 셈.

### `14_cad_checks.py` · 슬라이드 14, 34

**해 보기:** `uv run 14_cad_checks.py --weighed 61`(실제로 출력한 머그를 저울로 잰 값, g 단위). 창은 정지된 장면입니다. 왼쪽을 확대(zoom)하면 미터 머그가 보입니다. 여기서는 Space, Right arrow, Backspace가 아무 동작도 하지 않습니다.

- 1부: PLA 머그의 CAD 질량과 관성(g, mm, g·mm² → kg, m, kg·m²), `<inertial>` 줄, 같은 메시에서 MuJoCo가 추정한 값(기본값 `inertia="legacy"` vs `"exact"`); 단위 실수; 실제로 출력한 머그의 무게로 보정(`--weighed`, 기본값 61 g은 예시 값).
- 2부: 내보낸 메시를 trimesh로 점검(watertight, 바디 수, 크기, 부피, 면) — `mug.obj`, 병합한 `mug_solid.obj`, `mug_solid_mm.stl` 대상; mm 단위 파일을 `scale` 유무에 따라 MuJoCo에서 불러오기; STEP 파일; 삼각형 수와 부피 오차.

**창:** 밀리미터 머그와 미터 머그를 나란히 표시.

### `15_sdf_mug.py` · 슬라이드 37, 38

**해 보기:** `uv run 15_sdf_mug.py`(SDF 머그: 왼쪽 셸 2개, 오른쪽 솔리드 1개). **Backspace**로 다시 재생; 슬로 모션은 `--speed 0.5`; `--no-video`는 영상 생략.

- 컵 단면을 네 가지 방식으로 저장(`outputs/alt_*.png`: SDF, 복셀 격자, 프리미티브 집합, 점군).
- 충돌 모델 네 가지로 슬라이드 36 데모 수행: 단일 껍질, CoACD, `mug.obj`로 만든 `type="sdf"`, 병합한 `mug_solid.obj`로 만든 `type="sdf"`.
- `outputs/sdf_mug.mp4`(슬라이드 38 영상) 저장.
- threshold 0.05 CoACD 조각도 사용(캐시되어 있지 않으면 먼저 CoACD를 실행).

**창:** 두 SDF 머그를 나란히 표시하고 실시간 공 높이, 들어 올림 높이, 접촉 수, 들어 올림 그래프.

### `16_flex_mug.py` · 8강 미리보기

**해 보기:** `uv run 16_flex_mug.py`(미리보기: 왼쪽 CoACD, 오른쪽 rigid flex). **Backspace**로 다시 재생; 슬로 모션은 `--speed 0.5`; `--no-video`는 영상 생략.

- `mug.obj`로 만든 rigid flex(`<flexcomp type="mesh" dim="2" rigid="true">`)를 충돌 형상으로 사용: 삼각형 하나하나가 작은 볼록 요소로 충돌하므로 볼록 분해 없이도 컵 안쪽과 손잡이 구멍이 그대로 열려 있음.
- 형상 정확도: CoACD 조각은 메시의 근사(추정)입니다. threshold 0.05에서 조각 표면의 70 %가 머그 바깥에 있고, 평균 0.87 mm, 최대 3.3 mm 튀어나옵니다(threshold 0.1: 81 %, 1.36 mm, 5.4 mm; 단일 껍질: 최대 33.7 mm, 컵 입구가 막힘). flex는 메시 삼각형을 그대로 쓰고, 모든 곳에서 `radius`(1 mm)만큼만 두꺼워집니다.
- 단일 껍질, CoACD, flex로 슬라이드 36 데모 수행(공, 들어 올림, 접촉 수, µs/step).
- `outputs/flex_mug.mp4` 저장.
- 보여 주기만 하고, flex는 8강에서 다룸.

**창:** CoACD 머그와 flex 머그를 나란히 표시하고 flex 삼각형을 모서리로 그림, 실시간 공 높이, 들어 올림 높이, 접촉 수, 들어 올림 그래프.

## 기타 파일

| 파일 | 슬라이드 | 설명 |
|---|---|---|
| `viz.py` | – | 보조 모듈: 뷰어들이 함께 쓰는 작은 보조 함수들(키, 텍스트 패널, 실시간 그래프). 직접 실행하지 않음 |
| `mug.py` | 14, 24–38 | 보조 모듈: 머그 메시를 만들고, CoACD를 실행(캐시)하며, mjSpec으로 모델 A 또는 B를 조립. `uv run mug.py`는 `outputs/mug.obj`를 저장하고 크기를 출력 |
| `two_link.xml` | 10, 15 | 슬라이드 15의 2링크 팔을 모델 파일로 작성한 것. 슬라이드 10은 이를 바디 트리로 그림. 열기: `uv run python -m mujoco.viewer --mjcf=two_link.xml` |
| `arm_classes.xml` | 16 | 슬라이드 16의 디폴트 클래스(`arm`, `visual`, `collision`)를 2링크 팔에 적용. 열기: `uv run python -m mujoco.viewer --mjcf=arm_classes.xml`(2와 3으로 visual / collision 전환) |
| `mug_single_hull.xml` | 28, 29 | 모델 A: 메시가 하나의 볼록 껍질(convex hull)로 충돌하는 머그와, 그 위로 떨어지는 공. `outputs/mug.obj`가 필요하므로 먼저 `uv run mug.py`(또는 스크립트 10–12 중 아무거나)를 실행. 열기: `uv run python -m mujoco.viewer --mjcf=mug_single_hull.xml` |

## 살펴볼 점

아래 수치는 저희가 실행한 결과입니다. 시간 측정은 다른 작업이 같은 컴퓨터를 함께 쓰는 동안 이루어졌으므로
대략적인 값으로 보십시오.

- **섹션과 이름 (01):** 슬라이드 6 파일은 nbody = 2(world + pendulum), njnt = 1,
  ngeom = 1, nmat = 1, nu = 1, nsensor = 1로 컴파일됩니다. compiler, option, default는 셀 수 있는 것을 만들지 않습니다.
  `joint`나 `damping`을 잘못 쓰면 컴파일이 중단됩니다: "Schema violation: unrecognized element" /
  "unrecognized attribute: 'dampng'".
- **compiler, default, option (01):** 컴파일 후 `mjModel`에는 `compiler` 필드도 `default`
  필드도 없습니다(`m.compiler`와 `m.default`는 AttributeError 발생). `range="0 90"`은 1.5708 rad로 저장되고,
  디폴트 damping은 각 관절에 복사됩니다(`[0.1 0.5]`, j2는 자기 값 0.5를 유지). `option`은
  `m.opt`로 남습니다: 두 스텝 사이에 `m.opt.timestep = 0.001`로 설정하면 `d.time`이 0.002에서 0.003으로 진행합니다.
  컴파일 전에는 `MjSpec`이 세 가지를 모두 갖고 있습니다: `spec.compiler.degree = True`,
  `spec.joint('j1').range = [0, 90]`(degree), `spec.option.timestep = 0.002`.
- **각도와 한계 (01):** `range="0 90"`은 기본적으로 1.5708 rad로 컴파일되지만, `angle="radian"`에서는
  90 rad(14.3바퀴)가 됩니다. `autolimits="false"`이면 range만으로는 컴파일되지 않습니다
  ("joint has `range` but not `limited`"). 새로 만든 `MjSpec()`도 각도를 degree로 읽습니다.
- **inertiafromgeom과 meshdir (01):** `<inertial mass="2.5">`와 0.8 kg짜리 물 상자를 가진 바디는
  "auto"와 "false"에서 2.5 kg, "true"에서 0.8 kg입니다. "false"에서는 `<inertial>`이 없는 움직이는 바디는
  컴파일되지 않습니다. `<mesh file="link1.obj">`는 `meshdir="assets"`가 있으면 `assets/`에서 불러오고,
  없으면 "Error opening file 'link1.obj'"로 실패합니다.
- **nq vs nv (02):** free 7/6, ball 4/3이며, Go2 4족 보행 로봇은 nq = 19, nv = 18입니다. 2 rad/s로
  회전하는 free 바디에서 `(q2 - q1)/dt`는 쿼터니언 성분에서 1.0을 주지만, `mj_differentiatePos`는 2.0을 반환합니다.
- **관성 (03):** 0.2 × 0.1 × 0.04 m 상자의 질량은 0.800 kg이며, MuJoCo의 관성은
  ⅓m(b² + c²)와 정확히 일치합니다.
- **디폴트 클래스 (05):** visual 클래스에 `type="mesh"`가 없으면 visual geom은 메시에 맞춘
  구(r = 0.071 m)가 됩니다. 팔 위로 떨어뜨린 공은 충돌 캡슐에만 닿습니다.
- **URDF (06):** Panda URDF는 `<mujoco>` 블록에 `strippath="true"`와 `meshdir`이 있어야만 불러와집니다.
  액추에이터는 0개입니다(Menagerie: 8개). link1의 관성(0.71 kg m²)은 두 모델에서 같으며, 08에서 그 관성 상자는
  0.3 m 링크에 대해 1.3 m 길이로 나타납니다: 의심해 볼 만한 값입니다.
- **mjSpec (07):** 접두사 `gripper/`로 부착한 UR5e + 2F-85: nq = 14, nu = 7. 설계 탐색:
  l1 = 0.25 m, l2 = 0.35 m가 0.15 m에 여전히 도달하면서 토크가 가장 작은 분할(8.07 N m)입니다.
- **모델 점검 (08):** `mj_printModel`은 Panda에 대해 280 k줄(11.6 MB)을 쓰며, 대부분이 메시 데이터입니다.
  100배 큰 link2 관성은 2.8 m짜리 관성 상자로 드러납니다.
- **단일 껍질 (10):** 머그의 껍질은 머그 재료 부피의 3.7배를 차지합니다. 공은 90 mm 테두리 위
  104.6 mm에서 멈추지만, 직접 배치한 프리미티브 21개에서는 안으로 떨어져 22.6 mm에 놓입니다.
  `maxhullvert`는 껍질을 정점 140개에서 8개로 줄입니다.
- **분해 (11):**

  | threshold | 조각 수 k | 부피 / 재료 | 공 정지 위치 | 손잡이 구멍 | 머그 두 개의 쌍 수 (k×k) |
  |---|---|---|---|---|---|
  | 단일 껍질 | 1 | 3.73 | 104.6 mm (위) | 막힘 | 1 |
  | 0.05 | 35 | 1.43 | 23.2 mm (안) | 열림 | 1225 |
  | 0.1 | 14 | 1.62 | 23.3 mm (안) | 열림 | 196 |
  | 0.2 | 8 | 1.97 | 31.5 mm (안) | 막힘 | 64 |
  | 0.4 | 5 | 2.71 | 31.5 mm (안) | 막힘 | 25 |

  여기서 CoACD는 threshold당 115–177초가 걸렸습니다.
- **데모 (12):** 모델 A: 충돌 geom 1개, 공은 위에 머무르고, 막대가 손잡이를 걸지 못하며
  (들어 올림 0 mm), 스텝당 평균 접촉 4.8개. 모델 B (0.05): geom 35개, 공이 안으로 떨어지고,
  머그가 막대에 매달리며(질량 중심이 77 mm 상승), 스텝당 접촉 10.2개(최대 21개).
  최근 실행에서 `mj_step`은 7.2 µs(A) vs 16.7 µs(B)였습니다(2.3배; 편차 큼). threshold 0.1(조각 14개)에서도 손잡이는 여전히 동작하지만,
  0.2와 0.4에서는 다시 막힙니다.
- **형상과 비용 (13):** 머그 메시는 셸 2개(컵과 손잡이가 겹침)에 정점 484개, 면 960개입니다.
  충돌용으로 MuJoCo는 정점 140개짜리 껍질을 유지합니다. 맞닿은 쌍 하나당 `mj_collision`은
  바닥 위 프리미티브에서 0.10–0.17 µs, 프리미티브 쌍에서 0.14–0.33 µs였지만, 원기둥 두 개는 2.6 µs,
  상자 위 머그 껍질은 1.6 µs, 머그 껍질 두 개는 2.7 µs가 걸렸습니다(일반 볼록체 루틴).
  바닥 위 머그 껍질: 0.87 µs.
- **CAD 점검 (14):** PLA 머그(1.24 g/cm³, 병합된 솔리드 하나)는 180.7 g이며, 질량 중심 기준
  I = 2.48, 2.80, 2.40 × 10⁵ g·mm²입니다. 같은 메시에서 MuJoCo는 기본값인 메시
  `inertia="legacy"`로 0.833 kg(4.6배, 비볼록 부피를 과다 계산), `"convex"`로 0.631 kg,
  `"exact"`로 0.181 kg을 추정합니다. 밀리미터 단위로 내보낸 머그는
  `scale="0.001 0.001 0.001"`을 주기 전까지 1.8 × 10⁸ kg입니다. STEP 파일은 "no decoder found"를 냅니다. `mug.obj`는 바디가 2개이고,
  겹친 부분(1.1 cm³)이 두 번 계산됩니다. 단면 8개짜리 컵은 부피의 10 %를, 48개짜리는 0.3 %를 잃습니다.
- **SDF (15):** `type="sdf"`에서 공은 두 SDF 머그 모두의 안쪽에 놓입니다(22.8 및 22.5 mm, CoACD 23.2 mm).
  `mug.obj`(겹치는 셸 2개)로 만든 경우 막대가 벽 옆에서 손잡이를 빠져나가지만(들어 올림 0),
  병합한 `mug_solid.obj`로 만든 경우 머그를 76 mm 들어 올립니다(CoACD 77 mm). `mj_step`은 619 µs(C)와
  812 µs(D)로, CoACD의 16.4 µs와 단일 껍질의 7.0 µs에 비해 약 50배였습니다(편차 큼). 더 세밀한
  옥트리(`octree_maxdepth` 7 또는 8)나 더 많은 `sdf_initpoints`로도 셸이 2개인 메시는 해결되지 않았습니다.
- **Rigid flex (16):** 볼록 분해 없이도 공이 컵 안에 놓이고(24.0 mm, CoACD 23.2 mm) 막대가 머그를 76 mm
  들어 올립니다(CoACD 77 mm). 형상은 메시에 더 가깝지만(모든 곳에서 1 mm, CoACD 0.05는 바깥으로 최대 3.3 mm)
  비용이 더 듭니다: 스텝당 평균 접촉 61개 대 10개, 스텝당 42 µs 대 10 µs(약 4배, 그래도 15의 SDF 머그보다
  훨씬 쌉니다). 슬라이드에서 함께 말할 주의점: flex도 메시만큼만 정확하고(CAD를 삼각형으로 나눈 오차는 남음),
  `dim="2"` flex는 안쪽이 없는 얇은 껍질이라 빠르거나 작은 물체가 삼각형을 통과하면 다시 밀어내지 못하며,
  접촉이 많아 여러 물체가 닿는 장면에서는 비용이 커집니다. flex는 8강에서 다룹니다.
