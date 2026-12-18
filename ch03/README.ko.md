# 3강: MuJoCo 계산 파이프라인과 접촉 튜닝
[English](README.md)

3강 예제 코드입니다. 각 스크립트는 하나 이상의 슬라이드에 대응합니다.

| 스크립트 | 슬라이드 | 내용 |
|---|---|---|
| `arm.xml` | 6-19 | 모터, 스프링, 댐퍼, 관절 한계(joint limit), `ee` site와 센서를 갖춘 2링크 팔, 그리고 바닥에 놓인 상자 |
| `demo_scene.xml` | 44 | 데모 장면: 테이블 위에 쌓인 상자 세 개, 그리고 원기둥을 잡고 있는 2지 그리퍼 |
| `falling_box.xml` | 27, 37, 45 | 1강의 낙하 상자(`ch01/falling_box.xml`의 사본) |
| `01_pipeline_stages.py` | 6, 7, 9-11, 15 | `mj_forward`의 단계를 하나씩 호출하며 각 단계가 무엇을 채우는지 보여 줍니다. 2단계를 정지 상태와 1배, 3배 속도에서 실행합니다(코리올리/원심력 항은 qvel²에 비례해 커짐). `outputs/arm_state.png`(슬라이드 7)를 저장하고, mjData 필드 이름으로 `M qacc + c = tau + J^T f`를 확인합니다. **뷰어:** 오른쪽 화살표로 팔에서 한 번에 한 단계씩 실행하며, 패널에 완료된 단계와 채워진 필드가 표시됩니다(접촉점과 접촉력은 1단계 이후에 나타나고, `xfrc_applied` 미는 힘은 화살표로 표시). Space로 `mj_step`을 실행하며, 두 개의 플롯이 j1과 j2에 대해 슬라이드 15의 모든 힘 항을 보여 줍니다 |
| `02_reading_contacts.py` | 16-17 | 필드 크기, 이름으로 접근하기, `.copy()`, 슬라이드 17의 접촉 루프, 그리고 충돌 상태로 시작하는 모델. **뷰어:** 접촉점과 힘 화살표, 패널에서 실시간으로 돌아가는 슬라이드 17 루프, 바닥 안 3 cm에서 시작하는 추가 상자 두 개(solref 0.02는 부드럽게 밀려 나오고, solref 0.004는 위로 튕겨 나감). 상자 높이와 수직력 플롯 |
| `03_constraint_solvers.py` | 13 | Newton, CG, PGS가 같은 구속력(constraint force)을 찾는다는 것, 그리고 스텝당 반복 횟수와 시간. **뷰어:** 데모 장면을 솔버별로 하나씩, 세 개를 나란히 배치하고 스텝당 반복 횟수, 스텝당 µs, 미끄러짐(slip)을 패널과 플롯에 실시간 표시 |
| `04_forward_inverse.py` | 18-19 | 슬라이드 19 코드, 순동역학-역동역학 확인, 궤적을 따른 토크, `mj_step1`/`mj_step2`. **뷰어:** 팔이 `mj_inverse` 토크로 스윙 궤적을 따라가고, 반투명 고스트가 목표 자세를 보여 주며, 토크와 추종 오차 플롯, 매 스텝 후의 오래된(stale) 센서 값과 최신(fresh) 센서 값 비교 |
| `05_timestep_stability.py` | 27, 29 | k = 1e4 N/m인 10 g 스프링: 모든 적분기에 대한 h·ω < 2 한계, 반감 테스트(halving test), h에 따른 실시간 배율(real-time factor). **뷰어:** 1/100 속도로 나란히 놓인 스프링 6개(Euler 1.9/2.0/2.1 ms, implicitfast, RK4, 2.1 ms의 discrete). 발산한 것은 멈추고 표시됨. 이어서 플롯 창(반감 테스트 포함) |
| `06_integrators.py` | 21, 29 | 암시적 감쇠(Euler vs implicitfast), 에너지 드리프트(RK4), 접촉이 있을 때 RK4 vs 더 작은 스텝. **뷰어:** 끝점 궤적과 실시간 에너지 오차 플롯이 있는 이중 진자 4개를 나란히 배치. 이어서 실험 A와 C의 플롯 창 |
| `07_soft_contact.py` | 36-38 | `efc_KBIP`를 읽어 solref/solimp 공식, refsafe, 직접(음수) 형식, d(r) 곡선을 확인합니다. **플롯 창:** 깊이에 따른 d(r)와 기준 가속도 a* = -b v - k r, MuJoCo의 실제 값은 점으로 표시. `outputs/solref_drop.mp4`(슬라이드 37 동영상: 네 가지 solref 설정으로 떨어뜨린 상자)도 저장합니다. |
| `08_sinking_vs_timeconst.py` | 45 (37-38) | 슬라이드 45 코드, 4자리까지 일치하는 정지 침하(rest-sink) 공식, 질량 무관성, solimp, margin/gap, 그리고 1강의 충돌. **뷰어:** 나란히 떨어뜨린 상자 5개(timeconst 5/10/20/50 ms, 그리고 h = 20 ms)와 1000배 침하 게이지, 패널에 침하량 vs 공식, 충돌 및 정지 침하 플롯. 이어서 플롯 창 |
| `09_friction_condim.py` | 39 | 경사면에서의 condim 1/3/4/6, 회전하는 공과 구르는 공, 마찰 혼합 규칙(friction mixing rule), 접촉당 행 수. **뷰어:** 7개 실험을 모두 나란히 배치(공 위의 점으로 회전을 표시), 회전 속도와 구름 속도 플롯. `outputs/condim.mp4`(슬라이드 39 동영상)도 저장합니다. |
| `10_friction_cones.py` | 40-41, 44 | 슬라이드 41의 MJCF를 불러옵니다. 실험 3: 마찰 원뿔(friction cone) 설정별로 원기둥이 파지에서 서서히 빠져나가는 현상. **뷰어:** 6가지 파지를 나란히 배치하고 실시간 미끄러짐 플롯 표시. 이어서 플롯 창. `outputs/grasp_creep.mp4`(슬라이드 40 동영상)도 저장합니다. |
| `11_demo_three_failures.py` | 43-44 | 라이브 데모. 먼저 모든 측정값과 슬라이드 43의 해결책을 출력합니다. **뷰어:** 한 번에 하나의 실험을, 그 실험의 모든 설정을 나란히 표시(접촉점과 접촉력, 실시간 플롯, 측정값). 키 1/2/3으로 실험 선택, N으로 다음 실험 |
| `12_debug_checklist.py` | 46 (43) | 코드로 옮긴 체크리스트: 초기의 깊은 접촉, `d.warning`, 반감 테스트, `mj_saveLastXML`. **뷰어:** 세 페이지(키 1/2/3, N): t = 0에서의 깊은 접촉을 빨간색으로 표시하고 수정된 자세와 나란히 비교, 실시간 경고 카운터가 있는 `memory="30K"`, 그리고 반감 테스트를 나란히 표시 |
| `13_four_integrators.py` | 22, 24-26, 28 | 1강에서 옮겨 왔습니다. 한 타임스텝을 진행하는 네 가지 방법을 손으로 직접 작성하고 MuJoCo와 비교합니다: h = 0.1 s에서 낙하 상자의 첫 스텝들(명시적, 반암시적, 암시적 Euler, RK4), 반암시적 Euler와 암시적 Euler가 달라지는 1 Hz 스프링, 20 N·s/m 감쇠를 가진 10 g 물체에서 암시적 방법만 안정되는 경우, 같은 댐퍼에 더 작은 h를 쓴 경우, 그리고 `Euler`와 `implicitfast`에서 관절 감쇠 또는 속도 액추에이터로 같은 제동력을 주는 경우. **플롯만 있고 뷰어 없음** (`outputs/integrator_step_*.png`, `integrators_spring.png`, `integrators_stiff.png`, `integrators_stiff_small_h.png`, `integrators_mujoco_damping.png`) |
| `14_one_ball_six_stages.py` | 7-12, 14-15 | 수직 레일 위의 1 kg 공 하나(slide 관절 하나라서 모든 물리량이 숫자 하나)를 바닥에 닿는 순간 멈춰 놓고, 여섯 단계를 하나씩 호출하며 모든 숫자(접촉 깊이, 중력, 댐퍼, 모터, `qacc_smooth`, a*와 임피던스 d로부터 구한 접촉력, 새 상태)를 `mj_step`과 비교합니다. `outputs/one_ball.png`(슬라이드 7)도 저장합니다. **뷰어:** 오른쪽 화살표로 한 단계를 실행하고 그 단계가 더하는 힘을 그립니다. Space로 시뮬레이션 실행 |
| (1강 코드) | 14, 23 | 슬라이드 14와 23은 1강 슬라이드 27, 28을 다시 사용합니다: `ch01/03_reading_state.py`(`mj_step` 한 번을 손으로 확인)와 `ch01/12_integrators.py`(네 가지 적분기로 본 낙하 상자, 동영상과 뷰어) |
| `15_between_steps.py` | 30-31 | 두 타임스텝 사이에 일어나는 일: 바닥을 처음 감지하는 스텝에서의 겹침(overlap)은 최대 v·h입니다(1 m/s의 1 kg 공, h = 0.5/2/10 ms, 낙하 높이 20가지). 3 m/s로 얇은 벽에 부딪히는 10 g 공은 h = 20 ms에서는 벽을 놓치고(벽 안에 들어가는 스텝이 없음), h = 0.5 ms에서는 기본 소프트 접촉에 의해 밀려서 통과합니다. solref 0.004는 공을 멈춥니다. `outputs/between_steps.mp4`(슬라이드 31)를 저장합니다. **뷰어:** 네 가지 벽 경우를 나란히, 느리게 재생 |
| `16_rigid_laws.py` | 32-33 | 1 kg 상자에 적용한 강체 법칙: 정지 상태(phi = -0.03 mm, f_n = 9.81 N)와 1 mm 위에 띄운 상태(접촉 없음, 힘 없음). mu m g = 5.886 N에 대해 3/5/5.8/7 N으로 밀기(크리프(creep)와 함께 붙어 있거나, Coulomb 법칙의 예측대로 1 s에 558 mm 미끄러짐). arctan(0.6) = 30.96 부근의 20-35도 경사면. `outputs/friction_slope.mp4`(슬라이드 33)를 저장합니다. **뷰어:** 네 경사면 위의 상자 |
| `17_three_supports.py` | 34 | 세 지지점 위의 막대: 정역학으로는 힘 세 개에 대해 식이 두 개뿐입니다. MuJoCo의 소프트 접촉은 하나의 답을 주며(지지점이 같으면 같은 스프링처럼), 이 답은 접촉에 따라 달라집니다(가운데 지지점이 0.5 mm 높은 경우, 왼쪽 지지점이 더 부드러운 경우). `outputs/three_supports.png`(슬라이드 34)를 저장합니다. **뷰어:** 접촉력 화살표가 표시된 세 경우 |
| `18_soft_vs_penalty.py` | 35 | 0.1-100 kg 공에 대해 페널티 스프링 바닥(k = 1e5 N/m, 직접 힘을 가함)과 MuJoCo 기본 접촉을 비교: 페널티 방식의 침하는 무게에 따라 커지고 0.1 kg 공은 발산합니다(h·omega = 2.0). MuJoCo는 모든 질량에서 0.367 mm 침하합니다. `outputs/soft_vs_penalty.png`(슬라이드 35)를 저장합니다. **뷰어:** 나란히 안정되어 가는 공 8개 |
| `viewer_tools.py` | | 공용 뷰어 도우미: 하나의 장면에 그리는 추가 world, 실시간 플롯, 키 처리(단독으로 실행하지 않음) |

모든 스크립트는 먼저 결과를 터미널에 출력한 다음 창을 엽니다.
`--no-window`는 모든 창을 생략합니다(터미널 출력만, 테스트용이나 헤드리스(headless)
환경용). `--speed`는 뷰어의 재생 속도를 설정합니다. 모든 뷰어에서
**Space**는 일시정지/재개, **Right arrow**는 일시정지 중 한 스텝 진행(01에서는 한
단계), **Backspace**는 처음부터 다시 시작이며, 왼쪽 아래에 키 도움말 패널이 표시됩니다.
뷰어를 닫으면 플롯 창으로 넘어갑니다(05, 06, 08, 10). 양옆 메뉴는 숨겨져 있으며,
Tab과 Shift+Tab으로 표시할 수 있습니다. macOS에서는 뷰어 스크립트를 `mjpython`으로 실행하세요.

출력물(플롯, 슬라이드 동영상, 튜닝된 XML)은 `outputs/`에 저장됩니다. MuJoCo가
`WARNING: Nan, Inf or huge value in QACC` 줄을 출력할 때는 현재 폴더에 `MUJOCO_LOG.TXT`도
기록합니다. 스크립트 05, 06, 11, 12는 일부러 이 경고를 발생시킵니다.

## 설치

MuJoCo 4.1.0과 Python 3.12에서 테스트했습니다. [uv](https://docs.astral.sh/uv/)를 사용하는 경우, 저장소 루트에서:

```bash
uv sync --all-extras
cd ch03
uv run python 08_sinking_vs_timeconst.py
uv run python 08_sinking_vs_timeconst.py --no-window   # terminal output only
```

pip를 사용하는 경우:

```bash
pip install mujoco matplotlib numpy scipy
```

## 실행

```bash
python -m mujoco.viewer --mjcf=demo_scene.xml   # open the demo scene in the viewer
python 01_pipeline_stages.py
python 02_reading_contacts.py
python 03_constraint_solvers.py
python 04_forward_inverse.py
python 05_timestep_stability.py
python 05_timestep_stability.py --speed 0.03    # faster slow motion
python 06_integrators.py
python 07_soft_contact.py
python 08_sinking_vs_timeconst.py
python 09_friction_condim.py
python 10_friction_cones.py
python 11_demo_three_failures.py                # macOS: mjpython 11_demo_three_failures.py
python 11_demo_three_failures.py --exp 3        # only experiment 3 (the viewer starts there)
python 12_debug_checklist.py
python 12_debug_checklist.py --no-window        # any script: no window at all
python 13_four_integrators.py                   # slides 22, 24-26, 28: plots only
python 14_one_ball_six_stages.py                # slides 7-12, 14-15
```

`--no-window`를 쓰면 모든 스크립트가 몇 초 안에 끝납니다. 스크립트 01-04와
08-12의 뷰어는 접촉점과 접촉력 표시를 자동으로 켭니다(`python -m mujoco.viewer`에서는
Rendering 탭의 "Contact Point"와 "Contact Force").

## 살펴볼 점

아래 숫자는 저희가 실행한 결과입니다. 시간 측정은 다른 작업이 CPU를 함께 쓰는 동안 이루어졌으므로 대략적인 값으로 보세요.

- **파이프라인 (01):** `mj_fwdPosition` 이후에는 엔드이펙터 위치, `M`, 접촉 행이 존재하지만
  (접촉 4개, 16행 + 관절 한계 1행) `qfrc_bias`는 아직 0이며, `mj_fwdVelocity` 이후에 나타납니다.
  다섯 단계는 `mj_forward`를 비트 단위까지 똑같이 재현하고, `mj_forward` + `mj_Euler`는 `mj_step`과 같습니다.
  `M qacc + qfrc_bias`는 힘 필드들의 합과 1e-15까지 일치합니다. `xfrc_applied`는
  `qfrc_applied`에 나타나지 않고 `qfrc_smooth` 안에서 더해진다는 점에 주의하세요.
- **공 하나 (14):** 1단계: dist = −0.50 mm, M = 1 kg, 1행. 2단계: `qfrc_bias` 9.81 N, `qfrc_passive` +1.00 N. 3단계: +2.00 N. 4단계: `qacc_smooth` −6.81. 5단계: a* = 53.91(b·v에서 52.63, k·r에서 1.28), d = 0.925, f = 56.17 N, `qacc` = 49.36 = 0.075 × (−6.81) + 0.925 × 53.91. 6단계: qvel −0.4017(손 계산은 −0.4013: Euler는 관절 댐퍼를 암시적으로 처리함). 정지 시: 깊이 0.31 mm, 7.81 N.
- **접촉 (02):** 시각 0에서 상자의 네 모서리는 각각 2.51 N을 보고하고, 1 s 후에는 합이 m·g = 9.81 N이 됩니다.
  바닥 안 3 cm에서 시작한 상자는 `dist=-0.0300`을 보입니다. 기본 solref에서는 부드럽게 밀려 나오고
  (0.57 m/s, 튀어 오르지 않음), `solref="0.004 1"`(h = 2 ms에서 허용됨)에서는 0.8 m 공중으로 튕겨 나갑니다.
- **솔버 (03):** Newton, CG, PGS는 같은 상태에서 1e-9 / 1e-6 N까지 일치합니다. 기본 설정에서 Newton은
  스텝당 약 2회, CG는 약 13회, PGS는 약 27회 반복하며, 스텝당 약 16, 18, 49 µs가 걸립니다.
- **역동역학 (04):** `qfrc_inverse`는 `qfrc_actuator + qfrc_applied`와 1e-15까지 같습니다. 스윙 궤적에는 최대
  7.6 N m가 필요하며, 이는 20 N m 모터 한계 안입니다. `mj_step` 이후의 센서 데이터는 한 스텝 전 값입니다(2.9 rad/s에서 1.2 mm).
  `mj_step1`이 이를 갱신합니다.
- **네 가지 적분기 (13, 슬라이드 22, 24-26, 28):** h = 0.1 s에서 첫 스텝은 상자를 4.9 cm 떨어뜨려야 합니다. 명시적
  Euler는 이전 속도(0)로 움직이므로 상자가 움직이지 않고, 반암시적 Euler는 9.8 cm 떨어뜨립니다. 암시적 Euler는
  중력이 위치에 의존하지 않으므로 여기서는 반암시적과 같습니다. RK4는 정확히 4.9 cm 떨어뜨립니다. 4스텝 후: +19.6 cm,
  −19.6 cm, −19.6 cm, 정확. 스프링(1 Hz, h = 20 ms, 3 s): 명시적 Euler는 10 cm 진폭을 32 cm로 키우고
  (에너지 ×10.5), 암시적 Euler는 4.5 cm로 줄이며(×0.095), 반암시적은 유지하고(0.998), RK4는 정확합니다. MuJoCo의
  `Euler`와 `implicit`는 둘 다 우리가 만든 반암시적 Euler와 일치하고(0.0 m), `RK4`는 우리 RK4와 일치합니다(1.4e-16 m). 강성 댐퍼(10 g,
  20 N·s/m, h = 2 ms, h·b/m = 4): 스텝마다 속도에 −3(반암시적), 5(RK4), 0.2(암시적)가 곱해집니다.
  정확한 값은 0.018입니다. h = 0.2 ms에서는 0.600, 0.714, 0.6704로, 정확한 값 0.6703과 비교됩니다. MuJoCo의 기본 `Euler`는 관절 감쇠를
  암시적으로 풀기 때문에 1, 0.2, 0.04를 줍니다. `mjDSBL_EULERDAMP`를 쓰면 1, −3, 9가 됩니다. 같은 힘을
  속도 액추에이터(kv = 20)로 주면 `Euler`에서는 1, −3, 9, `implicitfast`에서는 1, 0.2, 0.04가 됩니다.
- **타임스텝 (05):** ω = 1000 rad/s에 대해 Euler는 h = 1.9 ms에서 유계(최대 3.2·x0), 정확히
  2 ms에서는 선형 증가(0.2 s 후 201·x0), 2.1 ms에서는 발산합니다. implicitfast도 **같은** 한계를 가지는데, 감쇠는
  암시적으로 처리하지만 강성은 그렇지 않기 때문입니다. RK4는 약 2.8 ms까지 안정합니다. 새로운 `discrete` 적분기는 어떤 h에서도 안정하지만
  감쇠가 큽니다. 1강 상자에 대한 반감 테스트: h = 8 ms에서 0.25 ms까지 최대 침하량은 32.7, 23.5, 26.2, 27.5, 29.8, 29.3 mm로,
  약 0.5 ms 아래에서 수렴합니다. 실시간 배율은 h를 반으로 줄일 때마다 대략 절반이 됩니다
  (약 1550배, 815배, 370배, 190배).
- **적분기 (06):** 10 g 슬라이더에 b = 50 N s/m(h·b/m = 10). 관절 감쇠로 주면 Euler가 처리하지만, 액추에이터
  속도 게인으로 주면 Euler가 발산합니다. implicitfast는 둘 다 처리하고, RK4는 둘 다 발산합니다. 10 s 동안의 이중 진자:
  에너지 오차 1.14 J(Euler), 0.12 J(h/4의 Euler), 0.0004 J(같은 비용의 RK4). 접촉이 있을 때 2 ms의 RK4
  (충돌 오차 0.06 mm)는 같은 비용의 0.5 ms Euler(0.18 mm)만큼 좋았습니다.
- **소프트 접촉 (07):** MuJoCo의 `B = 105.26`과 `K = 2770.1`은 2/(dmax·tc)와 1/(dmax²tc²dr²)에 정확히 일치하며,
  d(r)는 1 mm에 걸쳐 0.900에서 0.950으로 올라갑니다. h = 2 ms에서 solref 0.001은 4 ms로 사용됩니다(refsafe). 직접
  형식: `-10000 -200`은 B = damping/dmax, K = stiffness/dmax²를 줍니다.
- **침하 (08, 슬라이드 45):** timeconst 5, 10, 20, 50 ms에 대해 0.01, 0.03, 0.11, 0.49 mm(6.8, 27.3, 107.8, 491 µm).
  이는 sink = (1−d)·g·dmax²·tc²·dr²/(n·d²)와 4자리까지 일치하며, n = 4는 모서리 접촉 수입니다(구는 n = 1).
  침하량은 8 g 상자와 800 kg 상자에서 같습니다. solimp 0.95/0.99는 침하량을 절반으로 줄입니다(108에서 53 µm).
  1강의 충돌: 수렴한 최대 침하량은 약 30 mm(≈ v0·tc·dmax/e)이고, h = 2 ms에서는 26.2 mm입니다.
  h = 20 ms에서는 refsafe가 timeconst를 2h = 40 ms로 올리고, 그러면 접촉 감쇠가 한 스텝 안에 접근 속도 전체를
  없애므로 상자가 "한 스텝 안에 멈춥니다"(6.4 mm, 이후 1.6 mm).
- **마찰 (09):** 20° 경사면에서 condim 1은 1 s에 1.6 m 미끄러지고, condim 3은 버팁니다(초당 약 1-2 mm 크리프). 20 rad/s로
  회전하는 공은 condim 3에서는 계속 회전하고 condim 4에서는 멈춥니다(예측값 0.41 s). 기본 구름 마찰(rolling friction)
  계수는 구르는 공을 거의 늦추지 못하며(3 s 후 0.995 m/s), 0.002로 하면 0.42 m/s가 됩니다. 마찰 혼합은
  기본적으로 max입니다(MuJoCo 4에는 `fricmix="geometric"`과 `"min"`도 있음).
- **파지 (10, 실험 3):** 5 s 후 원기둥 미끄러짐: pyramidal 55 mm(11 mm/s), elliptic 28 mm,
  elliptic + impratio 10 2.9 mm, + noslip 0.19 mm, 슬라이드 41 전체 설정 1.3 mm.
- **데모 (11):** `solref="-30000 -30"`을 쓴 실험 1: 1 ms에서는 쌓인 상자가 정지해 있고(약 1e-8 m/s), 5 ms에서는 떨리며
  (최대 1.9 m/s, 맨 위 상자는 0.652 m 아래에 머묾), 20 ms에서는 폭발합니다(13 m 높이). 실험 2: 쌓인 상자 중 맨 아래 상자는
  0.02, 0.08, 0.29, 0.93 mm 침하합니다(상자 3개를 받치므로 단일 상자의 약 3배). 실험 3: 3 s 동안 33 mm vs 1.8 mm.
  5 ms에서의 해결책: implicitfast는 아무것도 바꾸지 못하고(접촉력은 암시적 스텝에 포함되지 않음), 직접 형식의
  임계 감쇠(critical damping)는 더 나쁘게 만들며(42 m/s), h = 2.5 ms, `discrete` 적분기, 또는 timeconst 형식
  `solref="0.01 1"`(= 2h)이 문제를 해결합니다.
- **체크리스트 (12):** 4 cm 너무 낮게 놓인 상자는 `dist = -40.0 mm` 접촉 4개로 나타납니다. `<size memory="30K"/>`는
  `mjWARN_CNSTRFULL`을 발생시키고, 상자들이 테이블을 뚫고 떨어집니다. 강성이 큰 상자 더미는 h = 1.25 ms 아래에서 더 이상 변하지 않습니다.
- **스텝 사이 (15):** 첫 겹침은 최대 v·h입니다: h = 0.5 ms에서 0.01-0.51 mm, 2 ms에서 0.06-2.16 mm,
  10 ms에서 0.49-10.78 mm(1 m/s). 3 m/s의 10 g 공: 2 mm 벽은 h = 20 ms에서는 전혀 감지되지 않고,
  h = 0.5 ms에서는 밀려서 통과합니다(깊이 5.8 mm). 20 mm 벽조차 밀려서 통과하며(깊이 14 mm), solref 0.004는 공을 멈춥니다.
- **강체 법칙 (16):** 정지 시 phi = -0.03 mm, f_n = 9.81 N. 3/5/5.8 N으로 밀면 붙어 있고(1 s에 1-10 mm 크리프),
  7 N은 558 mm 미끄러집니다(Coulomb: 557 mm). 30도까지의 경사면은 버티고, 31도에서 미끄러지기 시작하며, 32도에서는 110 mm 미끄러집니다.
- **세 지지점 (17):** 같은 지지점 9.41/13.07/16.77 N(같은 스프링: 9.40/13.08/16.76). 가운데가 0.5 mm
  높을 때 0/31.88/7.36 N. 왼쪽이 더 부드러울 때 4.09/23.71/11.44 N. 합은 항상 39.24 N.
- **소프트 vs 페널티 (18):** 페널티 k = 1e5 N/m는 1/10/100 kg에서 0.098/0.981/9.81 mm 침하하고 0.1 kg에서 발산합니다.
  MuJoCo는 모든 질량에서 0.367 mm 침하합니다.
