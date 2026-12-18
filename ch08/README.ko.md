# 8강: MuJoCo Flex와 Genesis를 이용한 변형체 시뮬레이션
[English](README.md)

8강 예제 코드입니다. 각 스크립트는 하나 이상의 슬라이드에 대응합니다.

| 스크립트 | 슬라이드 | 내용 |
|---|---|---|
| `sponge.xml` | 9 | 슬라이드의 부드러운 정육면체를 `flexcomp`로 구성 (6 × 6 × 6 점, 10 cm) |
| `cloth.xml` | 12 | 슬라이드의 24 × 24 천을 공 위로 떨어뜨림 |
| `cable.xml` | 19 | 슬라이드 19 첫 번째 버전의 1 m 케이블(41개 점)을 작성된 그대로 구현 (에지 구속 없음) |
| `squeeze_flex.xml`, `squeeze_gripper.xml` | 18, 32 | 위치 제어되는 두 패드 사이의 8 cm 부드러운 정육면체 (MuJoCo); Genesis용으로는 같은 패드만 포함 |
| `01_sponge_flexcomp.py` | 8, 9, 10, 13 | `flexcomp`가 무엇으로 전개되는지; `discrete`는 안정적으로 정착하고, `Euler`/`RK4`는 2 ms에서 발산하며, `implicit`/`implicitfast`는 거부됨; Euler 시간 간격(time step) 스윕. **창:** 세 가지 적분기(integrator)로 시뮬레이션한 스펀지를 나란히 슬로 모션으로 표시 (솔리드 = `discrete`, 빨간 와이어프레임 = Euler 2 ms로 공중에서 발산하는 지점에서 멈춤, 파란색 = Euler 0.1 ms); 높이, 압축량, 접촉, 정점 속도, 재료를 보여주는 패널; 압축량과 log10 정점 속도의 실시간 그래프; 이후 안정성 그래프 |
| `02_cloth.py` | 12, 13, 17 | 드레이핑(draping), 자기 충돌(self-collision)의 비용, `<pin>`으로 두 모서리를 매달기, 에지 구속의 늘어남, `<elasticity thickness>`와 `elastic2d`. **창:** 드레이핑된 천과 매달린 두 천(기본값 vs 강한 `solref`)을 함께 표시, 늘어난 에지는 빨간색으로 그림; 평균/최대 늘어남, 최저점, 접촉을 보여주는 패널; 최대 늘어남과 처짐의 실시간 그래프 |
| `03_cable.py` | 19 | 첫 번째 버전의 케이블은 한없이 늘어남; `<edge equality>`로 수정; 네 가지 `young` 값에 대해 고정된(clamped) 케이블 vs 보 이론(beam theory). **창:** 슬라이드의 케이블(빨간색, 별도의 world), 수정된 케이블(파란색), 고정된 케이블 네 개를 동시에 표시; 길이/늘어남과 끝단 처짐 vs 보 이론을 보여주는 패널; 두 케이블 길이(슬라이드의 케이블은 킬로미터 단위까지 늘어남)와 수정된 케이블의 늘어남 실시간 그래프 |
| `04_material_and_contact.py` | 13, 17 | 허용되는 `poisson` 범위, 접촉 반경, 누르기 시험(압축량 vs `young`), 측정된 압입량(indentation)으로부터 `young` 보정. **창:** 2 kg 판으로 눌리는 정육면체 다섯 개(`young` 값 네 개 + 보정된 값 하나)를 나란히 표시; 실시간 및 0.5 s 평균 압축량 vs F/(AE), 바닥으로의 침하를 보여주는 패널; 실시간 압축량 그래프; 이후 압축량-young 그래프 |
| `05_flex_squeeze.py` | 32 | 데모의 MuJoCo 부분: StVK, Neo-Hookean, 탄소성(elasto-plastic, `yield`) flex로 정육면체를 폭의 절반까지 압착. **창:** A, B, C를 나란히 압착; 패드 간격, 폭 × 높이, 파지(접촉)력, 뒤집힌 사면체를 보여주는 패널; 파지력 vs 압착량, 폭 vs 시간의 실시간 그래프; 이후 터미널 실행 결과의 같은 곡선 (`05_flex_squeeze.png`) |
| `06_genesis_scene.py` | 22, 23, 26, 27 | 슬라이드 26의 Genesis 장면(Panda + MPM 정육면체), MPM 경계(bound) 문제, 입자 수 vs `grid_density`. **창:** 실행 중 Genesis 뷰어; 이후 정육면체 입자 높이와 손 높이 그래프 (`06_genesis_scene.png`) |
| `07_genesis_control_parallel.py` | 29 | `scene.build(n_envs=256)`, 관절별 PD 게인, 배치 처리된 `control_dofs_position`; 처리량과 추종 오차. **창:** Genesis 뷰어(처음 4개 복제본); 이후 두 제어 호출 각각에 대해 관절 1의 목표 vs 실제값과 모든 복제본에 대한 RMS 오차 (`07_genesis_tracking.png`) |
| `08_genesis_squeeze.py` | 32 | 데모의 Genesis 부분: `MPM.Elastic`과 `MPM.ElastoPlastic`으로 같은 압착 수행; 슬라이드 32의 표를 Flex 결과와 나란히 출력. **창:** Genesis 뷰어; 이후 패드 힘 vs 압착량, 폭 vs 시간을 05의 Flex StVK 곡선과 나란히 표시 (`08_genesis_squeeze.png`) |
| `09_penetration_free_contact.py` | 36–38 | 심화 주제: 1 cm 공이 0.5–10 m/s로 2 mm 시트에 충돌 (멈추지만 3 mm 파고듦, 관통됨, 또는 스텝 사이에서 건너뜀), 기본 접촉과 가장 강한 접촉 비교; IPC 배리어(barrier)의 밀어내는 힘 vs 간격; OGC의 오프셋 셸(offset shell)과 이동 제한(move limit) 개념도. **창:** 세 공을 50배 슬로 모션으로 표시하며 매 스텝마다 회색 점을 찍음; 각 공의 시트 위 높이를 보여주는 패널 |
| `10_flex_timestep.py` | 11 | 여섯 가지 `young` 값과 세 가지 메시에 대한 가장 큰 안정 Euler 스텝 (h_crit ~ dx / sqrt(E / rho)); 한계 스텝에서의 Euler vs 2 ms `discrete`의 CPU 비용. **창:** Matplotlib, h_crit vs young과 비용 막대그래프 |
| `11_element_energy.py` | 14 | 2 × 2 × 2 flex 정육면체 하나를 높이 s까지 누름 (뒤집힌 상태까지): MuJoCo의 탄성력 vs StVK 및 Stable Neo-Hookean(`elastic3d = 1`) 공식. **창:** Matplotlib, 반발력 vs 높이 |
| `12_flex_resolution.py` | 15 | 점 16개부터 925개까지의 외팔보(cantilever) vs 보 이론 (선형 사면체의 잠김(locking) 현상)과 CPU 시간. **창:** Matplotlib, 처짐(이론값 대비 %)과 비용 vs 점 개수 |
| `13_cloth_bending.py` | 16 | `elastic2d="both"`로 설정한 네 가지 두께의 고정된 띠 vs 판 이론(plate theory) (D ~ t³), 그리고 기본값 `none`으로 설정한 띠 하나. **창:** Matplotlib, 처짐 vs 두께 (띠의 렌더링 이미지가 저장됨) |
| `14_flex_grasp.py` | 18 | 부드러운 정육면체를 압착, 들어올리기, 유지: 기본 접촉 vs `cone="elliptic" impratio="10"`, 정육면체를 들어올리는 최소 파지력 vs 쿨롱(Coulomb) 마찰; `outputs/14_flex_grasp.mp4`를 저장. **창:** Matplotlib, 손과 정육면체의 높이 |
| `mpm2d.py` | 24 | NumPy로 구현한 2D 물질점법(material point method, MLS-MPM): P2G, 격자, G2P; 탄성체, 눈, 물; 스크립트로 구동되는 강체 패드. 15와 16에서 사용 |
| `15_mpm_2d.py` | 24, 25 | `mpm2d.py`로 세 블록(탄성체, 눈, 물)을 상자 안에 떨어뜨림; `outputs/15_mpm_three_materials.mp4`와 전달 과정 개념도를 저장. **창:** Matplotlib, 낙하의 네 순간 |
| `16_mpm_resolution.py` | 28 | 미터당 32, 64, 128 셀 해상도에서 강체 패드를 탄성 블록에 눌러 넣음: 패드 힘 vs 깊이와 CPU 시간. **창:** Matplotlib, 힘 vs 깊이와 비용 |
| `viewer_helpers.py` | – | 01–05와 09의 MuJoCo 뷰어가 공유: 키, 실시간 그림, 패널 레이아웃, 재생 속도 조절 |

모든 스크립트는 먼저 결과를 터미널에 출력한 뒤 창을 엽니다. `--no-window`를 주면 모든 창을
건너뜁니다(터미널 출력과 `outputs/`의 파일만 생성). MuJoCo 뷰어(01–05, 09)에서는
**Space**로 일시정지/재개, 일시정지 중 **Right arrow**로 한 프레임 진행, **Backspace**로 처음부터 다시 시작합니다.
왼쪽 아래의 작은 패널에 키 목록이 표시됩니다. 뷰어를 닫으면 Matplotlib 그래프가 나타납니다.
`--speed`는 뷰어의 재생 속도를 설정합니다(01의 기본값은 0.25x, 나머지는 실시간이지만
04와 05는 실시간에 도달하지 못하므로 패널에 시뮬레이션 시간을 표시합니다).

출력물(동영상, 그래프, `05_flex_results.json`)은 `outputs/`에 저장됩니다.

## 설치

Windows 11, RTX 5090 환경에서 MuJoCo 4.1.0, genesis-world 1.5.1, torch 2.14.1+cu130, Python 3.12로
테스트했습니다. [uv](https://docs.astral.sh/uv/)를 사용하여 저장소 루트에서 실행합니다.

```bash
uv sync --all-extras
cd ch08
uv run python 01_sponge_flexcomp.py
```

스크립트 06–08은 Genesis와 CUDA GPU가 필요합니다(`gs.init(backend=gs.gpu)`).
**Genesis를 처음 실행할 때는 GPU 커널을 컴파일하며, 여기서는 1–3분이 걸렸습니다**(느린 컴퓨터에서는 더 오래 걸립니다).
이후 실행에서는 캐시를 재사용하므로 몇 초 만에 빌드됩니다.

## 실행

```bash
python 01_sponge_flexcomp.py            # experiments, viewer, plot; --no-window: terminal only
python 02_cloth.py                      # --no-window, --speed 0.5
python 03_cable.py                      # --no-window, --speed 0.5
python 04_material_and_contact.py       # --no-window
python 05_flex_squeeze.py               # --no-window
python 06_genesis_scene.py              # Genesis viewer, then the plot; --no-window: headless
python 07_genesis_control_parallel.py   # --with-cube --n-envs 16 adds an MPM cube per copy
python 08_genesis_squeeze.py            # run 05 first for the side-by-side table and curves
python 09_penetration_free_contact.py   # viewer at 0.02x by default; --speed, --no-window
python 10_flex_timestep.py              # each of 10-16: --no-window for terminal + files only
python 11_element_energy.py
python 12_flex_resolution.py
python 13_cloth_bending.py
python 14_flex_grasp.py                 # about 3.5 minutes on a slow CPU
python 15_mpm_2d.py                     # NumPy MPM, no Genesis needed
python 16_mpm_resolution.py
```

`--no-window`로 실행했을 때 모든 스크립트가 여기서 2분 이내에 끝났습니다(01–03: 4–25 s, 04: ~50 s, 05: ~30 s, 06–08: 첫 실행 컴파일 이후 20–110 s).
단, 14는 예외입니다(10–16에 사용한 더 느린 클라우드 CPU에서 약 3.5분). Genesis 뷰어를 연 상태에서는 06–08이 실시간 속도로 맞춰 실행되므로 출력되는 시간이 더 깁니다.
이전 플래그도 여전히 동작합니다: `--headless` = `--no-window`; `--show`와 `--viewer`는 이제 기본 동작입니다.
아래의 시간 측정값은 다른 작업이 동시에 돌고 있던 컴퓨터에서 얻은 것이므로 대략적인 값으로 보시기 바랍니다.

## 관찰 포인트

- **적분기 (01, 슬라이드 9):** `integrator="discrete"`로 설정하면 스펀지가 착지한 뒤 정지합니다
  (윗면 103 mm, 3 s 후 정점 속도 ~1e-10 m/s). 기본값인 `Euler`를 2 ms로 쓰면
  t ≈ 0.074 s에서 발산하는데, **바닥에 닿기 전 공중에서** 발산합니다. 탄성력만으로도 시스템이 너무 강성(stiff)하기 때문입니다.
  `RK4`는 t ≈ 0.016 s에서 발산하며, `implicit`와 `implicitfast`는 flex 탄성 계산의 실행을 거부합니다.
  Euler는 슬라이드의 감쇠(damping)로는 0.1 ms(감쇠 없이는 0.5 ms)가 필요하며, 그렇게 해도 정점들이
  정지하지 않고 계속 진동합니다.
- **flexcomp 전개 (01):** 216개의 점이 각각 slide 관절 3개를 가진 216개의 body가 되며(nv = 648),
  사면체 750개와 에지 1115개가 생성됩니다.
- **천 (02):** 슬라이드의 천은 드레이핑 시 평균 2 % 늘어납니다(가장 심한 에지에서 21 %).
  자기 충돌(`auto`)은 여기서 약 1.7배의 시간이 듭니다. 두 모서리로 매달면, 기본값인 부드러운 에지
  구속 때문에 핀 옆의 에지가 124 % 늘어나며, `solref="0.004 1"`로 하면 13 %로 줄어듭니다.
  `<elasticity thickness=...>`만으로는 아무 효과가 없습니다: `elastic2d`의 기본값이 `none`이기 때문입니다.
- **케이블 (03):** 첫 번째 버전의 케이블은 3 s 안에 1 m에서 킬로미터 단위로 늘어납니다. 1D 탄성은
  굽힘과 비틀림에만 저항하기 때문입니다. `<edge equality="true" solref="0.003 1"/>`를 쓰면 1.00 m를 유지합니다.
  한쪽을 고정하면(`<pin id="0 1"/>`) 강성이 큰 케이블의 처짐은 보 이론 q L⁴ / 8EI와 일치합니다
  (young 1e10: 12.0 mm vs 11.3 mm; 1e9: 119 mm vs 113 mm). 슬라이드의 1e7은 아래로 곧게 늘어집니다.
- **재료와 접촉 (04):** `poisson="0.5"`는 거부됩니다(범위 [0, 0.5)). 정육면체는 바닥에서
  `radius`만큼 위에 놓입니다. 2 kg 판 아래에서 압축량은 대략 F/(AE)를 따르지만 30–50 %
  더 강성이 크게 나타나며(거친 선형 사면체 때문), 하중을 받은 정육면체는 바닥 접촉 속으로 5–8 mm 가라앉습니다.
  무거운 하중에는 접촉 `solref`를 더 강하게 설정하십시오. "측정된" 3 mm 압입량으로 young을 ≈ 4.7e4 Pa로 보정합니다.
- **압착 데모 (05, 08, 슬라이드 32):**

  | 비교 항목 | MuJoCo Flex (StVK, 슬라이드 재료) | Genesis MPM Elastic |
  |---|---|---|
  | 압착 중 형상 (w × h × d) | 3.5 × 8.3 × 9.6 cm | 5.0 × 8.1 × 8.2 cm (입자 중심 기준) |
  | 해제 후 복원 | 복원되지 **않음**: 3.9 × 8.3 × 9.5 cm, 사면체 1296개 중 432개 뒤집힘 | 복원됨: 7.5 × 7.5 × 7.5 cm (시작 7.45) |
  | 접촉 | 유지 중 점 속도 ≤ 0.04 m/s; 각 패드로 1.7 mm 파고듦 | ≤ 0.002 m/s; 각 패드로 ~7 mm 파고듦 (격자 셀 해상도) |
  | 시뮬레이션 1초당 소요 시간 | CPU ~1.5 s (점 343개) | 두 정육면체 합쳐 GPU ~10 s (2 × 4284 입자, 0.1 ms 서브스텝) |

  Neo-Hookean flex(`elastic3d = 1`, MjSpec 전용)는 절대 뒤집히지 않고 8.1 cm로 되돌아오지만,
  반발력이 너무 강해 패드가 그 안으로 ~15 mm 파고듭니다. `yield="0.05"`로 하면 flex가 탄소성이 되어
  움푹 들어간 형태를 유지합니다(해제 후 폭 4.2 cm). 이는 `MPM.ElastoPlastic`(폭 6.3 cm, 높이 8.6 cm)과 비슷합니다.
- **무관통 접촉(penetration-free contact) (09, 슬라이드 36–38):** 기본 접촉(h = 2 ms)에서 1 cm 공은 0.5 m/s일 때 2 mm 시트 위에서 멈추지만 3.0 mm 파고듭니다. 1, 2, 5 m/s에서는 겹침이 시트의 중간을 넘어 접촉력이 공을 반대편으로 밀어내 관통시킵니다(1 m/s에서 최대 6.0 mm). 10 m/s에서는 한 스텝에 20 mm를 이동하여 어떤 스텝에서도 접촉이 감지되지 않습니다. `solref="0.004 1"`(허용되는 가장 강한 값, 2h)로 하면 5 m/s까지 멈추지만 10 m/s는 여전히 건너뜁니다. 20 mm 판은 1 m/s 공을 멈춥니다(6.1 mm 깊이). IPC 배리어, d̂ = 1 mm: 0.1 mm에서의 밀어내는 힘은 0.5 mm에서의 10배, 0.01 mm에서 90배, 0.001 mm에서 848배입니다.
- **시간 간격 (10, 슬라이드 11):** Euler의 최대 안정 스텝은 `young`이 10배 커질 때마다 sqrt(10)배 줄어들고
  (기울기 -0.51), 메시가 세밀해질수록 줄어듭니다: 18번의 실행 모두에서 h_crit / (dx / c) = 0.46-0.49 (c = sqrt(E / rho)).
  `discrete` 한 스텝의 비용은 Euler 약 11스텝이지만 모든 경우에 2 ms로 동작합니다. 부드럽고 감쇠가 없는
  스펀지에서는 한계 스텝의 Euler가 더 저렴하고(시뮬레이션 1 s당 CPU 0.35 s vs 1.1 s), 슬라이드의
  감쇠(Euler 0.09 ms)나 young 1.5e6 Pa(Euler 0.10 ms)에서는 `discrete`가 2배 저렴합니다.
- **단일 요소 (11, 슬라이드 14):** MuJoCo의 힘은 두 공식 모두와 3e-11 Pa 이내로 일치합니다. StVK의 반발력은
  높이 58 %에서 최대(13 kPa)이며, 평평할 때 0이 되고 뒤집혔을 때 다시 0이 됩니다(두 번째 정지 형상). Stable Neo-Hookean은
  평평할 때 67 kPa, 뒤집혔을 때 135 kPa로 밀어냅니다. `elastic3d = 1`의 공식 출처: MuJoCo flex
  벤치마크 논문 arXiv:2611.24008이며, 여기서 수치적으로 확인했습니다.
- **해상도 (12, 슬라이드 15):** 외팔보(이론값 13.2 mm)의 처짐은 점 16개에서 이론값의 7.5 %,
  25 x 3 x 3에서 54 %, 37 x 5 x 5(점 925개)에서 79 %이며, 이때 CPU 시간은 220배입니다.
- **천의 굽힘 (13, 슬라이드 16):** 0.7-2 mm 두께에서 처짐이 판 이론과 7-10 % 이내로 일치하며 기울기는 -2.98입니다.
  기본값 `elastic2d="none"`에서는 1 mm 띠가 아래로 곧게 늘어집니다(215 mm). MuJoCo는 `young`을
  에지 구속과 함께 사용하는 것을 거부합니다.
- **파지 (14, 슬라이드 18):** 기본 접촉에서는 잡힌 정육면체가 파지력 16 N에서 18 mm/s로 미끄러집니다(30 N에서
  24 mm/s). `cone="elliptic" impratio="10"`은 CPU 시간 1.7배로 0.5 mm/s를 달성합니다. `noslip_iterations`는
  discrete 적분기를 쓰는 flex에서는 거부됩니다. 정육면체는 파지력 1.0 N부터 들어올려집니다(쿨롱: 1.26 N,
  파지력은 들어올리기 전에 측정).
- **MPM (15, 16, 슬라이드 24, 25, 28):** 64 x 64 격자 위의 입자 2,352개, 여기서 NumPy로 스텝당 3.7 ms.
  탄성 블록은 20 cm 중 14 cm까지 튀어 오르고, 눈은 항복(입자의 98 %)하여 납작한 상태로 남으며,
  물은 부피를 1.4 % 이내로 유지하면서 퍼집니다. 3 cm에서의 패드 힘: 미터당 32 / 64 / 128 셀에서
  3.1 / 5.3 / 6.3 kN/m; 시뮬레이션 1 s당 CPU 1.5 / 7.5 / 52 s.
- **Genesis (06, 07):** 첫 번째 버전의 슬라이드 18 경계(z = 0.0)는 거부됩니다. `lower_bound` z = −0.1로 하면 장면이 실행되고
  제어되지 않는 Panda가 부드러운 정육면체 위로 쓰러집니다. Panda 256대가 ~30 000 env-steps/s로 실행됩니다.
  `control_dofs_position`은 움직이는 목표를 늦게 따라갑니다(RMS 4.5°, 위상 지연 kv/kp = 0.1 s).
  `control_dofs_position_velocity`는 0.2° 이내로 추종합니다.
