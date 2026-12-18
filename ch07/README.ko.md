# 7강: MJX와 MuJoCo Warp를 이용한 GPU 병렬 시뮬레이션
[English](README.md)

7강의 예제 코드입니다. 각 스크립트는 하나 이상의 슬라이드에 대응합니다. 모든 명령은 이 폴더(`ch07`)에서 실행합니다.

모든 스크립트는 먼저 결과를 터미널에 출력한 뒤, 같은 내용을 보여 주는 창(MuJoCo 뷰어, matplotlib 그림, 또는 둘 다)을
엽니다. **`--no-window`를 주면 창을 모두 생략합니다**(터미널 출력과 저장 파일만 남음, 예: 서버에서 실행할 때).
학습 스크립트는 학습이 끝난 뒤에만 창을 열기 때문에, 그리기 때문에 학습이 느려지는 일은 없습니다.
출력물(플롯, CSV, 동영상, 정책 가중치)은 `outputs/`에 저장됩니다.

## 설치와 실행

MuJoCo 4.1.0, mujoco-mjx 4.1.0, mujoco-warp 4.1.0, warp-lang 1.20.1, JAX 0.12.1, playground 0.2.0,
brax 0.14.2, Python 3.12로, RTX 5090을 장착한 Windows 11에서 테스트했습니다. [uv](https://docs.astral.sh/uv/)를 사용하여
저장소 루트에서 다음을 실행합니다.

```bash
uv sync --extra gpu          # JAX, MJX, MuJoCo Warp, Playground (all scripts except 10)
uv sync --all-extras         # everything, also PyTorch for 10_warp_torch_ppo.py (the tested setup)
cd ch07
uv run 05_throughput.py
```

- 각 스크립트는 `uv run 01_jax_basics.py`처럼 실행합니다. `.venv`를 활성화한 상태라면 `python 01_jax_basics.py`도
  동작합니다.
- macOS: 뷰어 스크립트는 `python` 대신 `mjpython`으로 실행하십시오(예: `uv run mjpython 11_contact_gap.py`).
- Linux / WSL2 GPU: 같은 환경에 CUDA JAX도 설치하십시오. 예: `uv pip install "jax[cuda12]"`.
- 디스플레이가 없는 Linux 서버: `MUJOCO_GL=egl uv run 06_playground_rollout.py --no-window`(09도 마찬가지).
- Playground 환경을 처음 `registry.load`할 때 MuJoCo Menagerie를 다운로드합니다(약 1분).
- 새 모델의 첫 MuJoCo Warp step에서는 GPU 커널을 컴파일합니다(10-25 s). 컴파일된 커널은 디스크에 캐시됩니다.
- 05, 07, 08, 10의 예전 `--show` 플래그도 여전히 받아들이지만, 이제는 창을 보여 주는 것이 기본값입니다.

빠른 참조:

```bash
uv run 01_jax_basics.py
uv run 02_mjx_batch_step.py                # --impl warp, --batch 4096 on a GPU
uv run 03_mjx_slowdowns.py                 # --skip-full skips the slow full model
uv run 04_warp_basics.py                   # NVIDIA GPU
uv run 05_throughput.py                    # Demo 1, about 1-2 minutes
uv run 06_playground_rollout.py            # --policy zero | random | outputs/<...>_params.pkl
uv run 07_train_ppo.py --smoke             # Windows / CPU: pipeline check, ~1 minute
uv run 07_train_ppo.py                     # Linux GPU: the full 200 M-step run
uv run 08_sysid.py
uv run 09_sim_to_sim.py                    # trained policy if present (search order below)
uv run 11_contact_gap.py                   # CPU only: push height, friction, three gap measures
```

어느 스크립트든 `--no-window`를 붙이면 터미널 출력과 저장 파일만 남습니다.

### 플랫폼 지원

| | MJX (JAX) | MuJoCo Warp | Playground 학습 |
|---|---|---|---|
| **Windows (네이티브)** | **CPU만 가능**: JAX는 Windows용 CUDA wheel을 제공하지 않음 | **GPU** (warp-lang은 Windows용 CUDA를 포함해 배포됨) | `--smoke`만 가능 |
| **Linux / WSL2** | `pip install "jax[cuda12]"`(또는 `jax[cuda13]`)로 GPU 사용 | GPU | GPU 1개로 전체 실행 |

- 모든 스크립트는 Windows에서 실행됩니다. MJX 스크립트(01-03, 06, 07)는 CPU에서도 끝나도록 기본 배치를 작게 잡았습니다.
  CUDA JAX가 설치된 Linux에서는 같은 코드가 GPU에서 실행되며, 슬라이드처럼 `--batch`를 4096으로 올리십시오.
- `mjx.put_model(m, impl="warp")`(MJX의 Warp 백엔드, 슬라이드 13과 19)는 **Windows에서도 동작하지만**, CPU 전용
  JAX에서는 GPU가 아니라 Warp의 *CPU* 커널을 실행합니다. 배열은 JAX가 놓는 곳에 있기 때문입니다. `put_data`에
  접촉 및 구속 조건 버퍼 크기(`naconmax`, `njmax`)를 지정해야 합니다.
- Windows에서 실제 GPU 수치를 얻으려면 MuJoCo Warp를 직접 사용하십시오(04, 05).

## 뷰어 키

모든 뷰어 창(02, 04, 06, 08, 09, 10, 11)은 다음 키를 공통으로 사용합니다(`vis.py`). 모든 뷰어는 일시정지가 아니라
**실행 중** 상태로 시작합니다.

| 키 | 동작 |
|---|---|
| **Space** | 일시정지 / 재개 |
| **Right arrow** | 일시정지 중 한 스텝 진행(06, 09, 10: 제어 스텝 하나, 08: 로그 10 ms) |
| **Backspace** | 리셋(무엇을 리셋하는지는 아래 스크립트별로 적었습니다) |

- 왼쪽 아래의 키 도움말 패널에 이 키들과 스크립트별 추가 키가 나열됩니다.
- 오버레이 공간을 확보하기 위해 측면 UI 패널은 숨겨져 있으며, Tab / Shift+Tab으로 표시할 수 있습니다.
- 뷰어 창을 닫으면 스크립트가 계속 진행됩니다. 08과 10은 이어서 matplotlib 창을 열고, 02, 04, 06, 09, 11은 종료됩니다.

## 스크립트

### `01_jax_basics.py` · 슬라이드 9, 10
**해 보기:** 그냥 실행하면 됩니다. matplotlib 창을 닫으면 끝납니다.

- 진자 에너지에 대한 `jit`, `vmap`, `grad`.
- 한 번 컴파일하고, 새로운 shape이 들어오면 다시 컴파일; `x.at[i].set(v)`.
- 배치 크기 1부터 1 M까지 jit 사용 vs 미사용.

**창:** Matplotlib: 호출당 시간(컴파일 vs 재사용), jit vs jit 없음 vs NumPy(log-log), `E(q)`와 `jax.grad`를
`9.81 sin q`와 비교. `outputs/jax_basics.png`에도 저장됩니다.

### `02_mjx_batch_step.py` · 슬라이드 7, 13, 14
**해 보기:** 뷰어는 실행 중 상태로 열립니다. Space로 일시정지, Right arrow로 한 스텝, Backspace로 배치를 다시 시작합니다.
옵션: `--impl warp`(MJX의 Warp 백엔드), `--batch 4096`(Linux GPU), `--full`(Menagerie Go1, MJX에서 약 1,000배 느림).

- `mjx.put_model`/`put_data`, `qpos`를 무작위로 한 배치, `jit(vmap(mjx.step))`.
- CPU MuJoCo와 비교 검증.

**창:** 뷰어: 배치를 실시간으로, 로봇 9대를 나란히 표시(각 `qpos`를 CPU `mjData`로 복사), 금색 고스트 = CPU float64
로봇 0; 처리량(throughput)과 차이를 보여 주는 패널, 몸통 높이 플롯.

### `03_mjx_slowdowns.py` · 슬라이드 8, 16, 34
**해 보기:** `--skip-full`은 느린 전체 모델을 건너뜁니다.

- 전체 Menagerie Go1과 Playground의 MJX Go1의 접촉 슬롯(contact slot).
- 재컴파일, 호스트 복사.
- 발산하는 world 하나(감지 및 리셋).
- world당 메모리.

**창:** Matplotlib: A-E 막대 그래프(steps/s, 컴파일 시간, 호스트 복사, 리셋 전후의 NaN world, world 4,096개의 MiB).
`outputs/mjx_slowdowns.png`에도 저장됩니다.

### `04_warp_basics.py` · 슬라이드 19, 20
**해 보기:** NVIDIA GPU가 필요합니다(없으면 Warp가 CPU 디바이스로 대체되어 느립니다). 뷰어는 실행 중 상태로 열리며,
Backspace는 새 무작위 초기 상태를 뽑습니다. world를 더 늘리려면 `--nworld 16384`.

- Python에서 MuJoCo Warp 사용: 휴머노이드 4,096개.
- CUDA graph 캡처, world별 초기 상태.
- float32 vs float64.

**창:** 뷰어: 모든 world를 GPU에서 진행, 9개를 나란히 그림, 금색 고스트 = CPU float64 world 0; 몸통 높이와 전체
world 중 넘어진 비율(%) 플롯.

### `05_throughput.py` · 슬라이드 7, 8, 22, 36
**해 보기:** 전체 실행은 약 1-2분 걸리며, 창은 모든 측정이 끝난 뒤에만 열립니다. 빠른 실행은 `--max-envs 512`,
느린 MJX(CPU) 열을 건너뛰려면 `--no-mjx`.

- 데모 1: Go1 1개부터 65,536개까지 steps/s.
- CPU(1 스레드와 24 스레드) vs Warp GPU vs MJX.
- 플롯과 CSV(`outputs/throughput.png`, `outputs/throughput.csv`).

**창:** Matplotlib: GPU/CPU 교차점과 최고치를 표시한 log-log 처리량 차트, CPU 1 스레드 대비 속도 향상.

### `06_playground_rollout.py` · 슬라이드 24, 37
**해 보기:** **Up / Down 화살표**로 전진 명령을 바꿉니다(한 번에 ±0.25 m/s). Backspace는 로봇을 리셋합니다(넘어진 로봇은
자동으로 리셋됨). `--policy zero | random | outputs/<...>_params.pkl`로 정책을 고릅니다. 기본값은 학습된 정책이 있으면
그것입니다(탐색 순서는 Colab 절 참고). 뷰어를 닫으면 종료됩니다.

- Playground registry, `Go1JoystickFlatTerrain`.
- 무작위·0·학습된 정책으로 jit된 reset/step 롤아웃, 동영상(`outputs/playground_go1_<policy>.mp4`).
- vmap 배치.

**창:** Go1을 따라가는 실시간 뷰어: 정책 출처(trained / smoke / random / zero), 명령 속도와 측정 속도를 보여 주는 패널,
로봇 위 화살표(흰색 명령, 녹색 측정), 명령 vs 측정 속도 및 yaw rate 플롯.

### `07_train_ppo.py` · 슬라이드 26, 37
**해 보기:** Windows / CPU에서는 `uv run 07_train_ppo.py --smoke`(약 1분)를 실행합니다. `--smoke` 없이 실행하면
Linux GPU용 200 M 스텝 전체 실행입니다(더 짧게는 `--timesteps 20000000`).

- Playground의 튜닝된 설정으로 Go1 joystick에 Brax PPO 적용.
- 작은 CPU 실행은 `--smoke`.
- `outputs/<env>_params.pkl`(06과 09용)과 `outputs/<env>_reward.png` 저장.

**창:** 학습 후 Matplotlib: 스텝에 따른 평가 보상, 실제 경과 시간(wall time)에 따른 스텝(컴파일 시간은 음영 처리).

### `08_sysid.py` · 슬라이드 30, 31
**해 보기:** 뷰어는 로그를 실제 속도로 한 번 재생합니다. **Backspace는 로그를 다시 재생**하고, Right arrow(일시정지 중)는
로그를 10 ms씩 진행합니다. 뷰어를 닫으면 플롯이 열립니다. `--no-viewer`: 플롯만.

- `least_squares`를 이용한 시스템 식별(system identification)(슬라이드 코드).
- 관절별, 가진(excitation).
- 후보 1,024개 병렬.

**창:** 뷰어: 팔 4개가 같은 로그를 나란히 재생('실제', 초기 추정, 단일 값 피팅, 관절별 피팅), 파라미터와 실시간 오차
표시; 이어서 matplotlib: 피팅 vs '실제' 각도(`outputs/sysid.png`에도 저장).

### `09_sim_to_sim.py` · 슬라이드 33, 37
**해 보기:** **키 1-6**으로 오른쪽(CPU) 로봇의 시나리오를 고릅니다. 뷰어는 6(all of the above)으로 시작합니다.
Backspace는 두 로봇을 모두 리셋합니다(넘어진 로봇은 스스로 리셋됨). `--policy zero` 또는 `--policy PATH`로
정책을 고릅니다.

- 정책을 CPU MuJoCo(float64)에서 전체 충돌, 낮은 마찰, 밀기, 지연 조건으로 실행.
- Playground와 관측값 비교 검증.
- "all of the above" 시나리오의 동영상 저장(`outputs/sim_to_sim_<policy>.mp4`).

**창:** 뷰어: 같은 정책을 학습 시뮬레이터(MJX, 왼쪽)와 CPU MuJoCo(주황색, 오른쪽)에서 나란히; 명령 대비 속도 플롯,
쪽별 넘어짐 횟수.

### `10_warp_torch_ppo.py` · 슬라이드 38 (데모 3)
**해 보기:** PyTorch가 필요합니다(`uv sync --all-extras`, 또는 `uv run --all-extras`로 실행). 먼저 학습이 진행되며
(RTX 5090에서 1분이 채 걸리지 않음), 이어지는 뷰어에서 **P로 카트를 밀고**, Backspace로 모든 world를 리셋합니다.
뷰어를 닫으면 학습 곡선이 열립니다.

```bash
uv run --all-extras 10_warp_torch_ppo.py                  # cart-pole balance
uv run --all-extras 10_warp_torch_ppo.py --task swingup   # swing up from hanging, then balance
uv run --all-extras 10_warp_torch_ppo.py --envs 16384 --iterations 30
```

- JAX 없이 네이티브 Windows에서 GPU RL: MuJoCo Warp 물리 + PyTorch PPO, 카트-폴 균형 또는 `--task swingup`,
  모두 GPU에서.
- Playground와 Isaac Lab이 감추고 있는 루프를, 모두 네이티브 Windows에서 CUDA를 지원하는 부품들로 직접 구성합니다.
  물리는 MuJoCo Warp, 정책과 PPO 업데이트는 PyTorch를 사용합니다(JAX 없음).

```
mjw.step x 2 (one CUDA graph, 4,096 worlds)
  -> wp.to_torch(d.qpos), wp.to_torch(d.qvel)    zero-copy views: obs, reward, termination, resets as torch ops
  -> policy MLP (torch)                          Gaussian actions
  -> ctrl_view.copy_(action)                     writes straight into d.ctrl
  ... 32 steps, then GAE + clipped PPO update on the same GPU
```

- 출력물: `outputs/warp_ppo_<task>.pt`(가중치 + 관측 통계), `_reward.png`, `.mp4`(world 0을 GPU qpos로부터
  CPU MuJoCo로 렌더링).
- 플래그: `--envs`, `--iterations`, `--rollout`, `--seed`, `--device`, `--no-window`.

**창:** 학습 후: GPU world 5개에서 학습된 정책을 실시간으로 나란히 보여 주는 뷰어(P로 카트를 밂), 학습 곡선과 막대 각도
플롯; 이어서 matplotlib 학습 곡선.

### `11_contact_gap.py` · 슬라이드 28, 29
**해 보기:** CPU 전용입니다. 뷰어는 세 가지 밀기를 반속으로 한 번 재생하며, **Backspace로 다시 재생**합니다.
`--no-video`는 동영상 저장을 건너뜁니다.

- 손가락이 키 큰 상자를 밂: 미는 높이 1 mm(39 vs 41 mm) 또는 마찰 10 % 차이로 미끄러짐이 넘어짐으로 바뀜
  (h* = w / 2mu).
- 이어서 시뮬레이션 vs 시뮬레이션으로 만든 대역(stand-in) "실제" 시행 20회를 결과, 궤적, 힘으로 측정하고, 힘에서 mu를 복원.
- `outputs/contact_gap.mp4`와 `contact_gap.png` 저장.

**창:** 뷰어: 동영상의 세 가지 밀기를 반속으로 나란히, 결과·기울기·미는 힘 패널, 실시간 기울기 플롯.

### `12_jit_control_flow.py` · 슬라이드 11
**해 보기:** 그냥 실행하면 됩니다. 플롯 창을 닫으면 끝납니다.

- `jit` 내부: 값에 대한 `if`는 실패함(대신 `jnp.where`, `lax.cond` 사용, `vmap` 아래에서도 마찬가지).
- 정적 인자(static argument)는 값마다 다시 컴파일됨.
- Python 루프는 펼쳐짐(unroll)(컴파일 시간 vs `lax.fori_loop`).

**창:** Matplotlib: 루프 길이에 따른 컴파일 시간, Python 루프 vs `lax.fori_loop`(log-log). `outputs/jit_control_flow.png`에도
저장됩니다.

### `13_mjx_randomize.py` · 슬라이드 15
**해 보기:** 그냥 실행하면 됩니다. 플롯 창을 닫으면 끝납니다.

- 디바이스 상의 도메인 랜덤화(domain randomization): `geom_friction`에 world 축을 추가(마찰 계수 256개).
- `in_axes`를 준 `vmap`으로 model과 data를 함께 매핑.
- 쿨롱 `v0² / (2 mu g)`와 비교 검증.

**창:** Matplotlib: 마찰 계수에 따른 미끄러짐 거리, world마다 점 하나, 쿨롱 곡선. `outputs/mjx_randomize.png`에도 저장됩니다.

### `14_auto_reset.py` · 슬라이드 25
**해 보기:** 그냥 실행하면 됩니다. 플롯 창을 닫으면 끝납니다.

- 카트-폴 1,024개를 하나의 컴파일된 scan 안에서 마스크로 리셋.
- 매 스텝 NumPy로 복사하는 방식과 비교.

**창:** Matplotlib: 에피소드 길이, 처음 40개 world가 각각 언제 리셋되었는지. `outputs/auto_reset.png`에도 저장됩니다.

### `15_mjx_grad.py` · 슬라이드 17, 18
**해 보기:** 그냥 실행하면 됩니다. 플롯 창을 닫으면 끝납니다.

- `mjx.step` 250회 호출을 관통하는 `jax.grad`로 던지기를 튜닝(유한 차분(finite differences)과 비교 검증).
- 벽이 있으면 기울기가 틀려짐(접촉 솔버가 루프를 돌기 때문에 `jax.jacfwd` 사용).

**창:** Matplotlib: 기울기 스텝마다의 빗나간 거리; 발사 속도에 따른 도착 지점과 기울기를 접선으로 표시.
`outputs/mjx_grad.png`에도 저장됩니다.

### `16_compile_cost.py` · 슬라이드 12
**해 보기:** 그냥 실행하면 됩니다. 측정마다 새 Python 프로세스를 띄우므로 플롯이 나오기까지 시간이 좀 걸립니다.

- 배치된 Go1 step의 첫 호출을 trace, lower, compile 단계로 나누어 각각 새 프로세스에서 측정.
- 영구 컴파일 캐시(persistent compilation cache)(`outputs/jax_cache/`).

**창:** Matplotlib: 첫 step까지 걸리는 초, 캐시 없음 / 콜드 캐시 / 웜 캐시. `outputs/compile_cost.png`에도 저장됩니다.

### `17_float32_chaos.py` · 슬라이드 21
**해 보기:** 그냥 실행하면 됩니다. 플롯 창을 닫으면 끝납니다.

- 이중 진자: CPU float64, 1e-9 rad 어긋나게 시작한 CPU float64, MJX float32.
- 언제 갈라지는지와 에너지.
- `outputs/float32_chaos.mp4`(와 `float32_chaos.png`) 저장.

**창:** Matplotlib: float64 실행과의 각도 차이(log), 시간에 따른 에너지.

### `18_delay_id.py` · 슬라이드 32
**해 보기:** 그냥 실행하면 됩니다. 플롯 창을 닫으면 끝납니다.

- 시뮬레이션으로 만든 대역 관절에 20 ms 명령 지연.
- 지연 없이 감쇠를 피팅한 뒤, 모델의 지연을 스윕.

**창:** Matplotlib: 두 피팅을 함께 그린 스텝 응답, 모델 지연에 따른 RMS 오차. `outputs/delay_id.png`에도 저장됩니다.

### `19_ppo_budget.py` · 슬라이드 27, 39
**해 보기:** 그냥 실행하면 됩니다. 학습도 GPU도 필요 없습니다.

- Playground Go1의 PPO 1회 반복(iteration)을 숫자로 정리(transition 수, 미니배치, 기울기 스텝, 로봇 시간).
- 아래 데모 3(10)의 수치로 학습 시간이 어디에 쓰이는지 그림.

**창:** Matplotlib: 환경 스텝 100만 회당 시간, 물리 / 정책 + 리셋 / PPO 업데이트. `outputs/training_time_split.png`에도
저장됩니다.

## 기타 파일

| 파일 | 슬라이드 | 설명 |
|---|---|---|
| `go1.py`, `policy.py` | | 헬퍼: Go1 모델 로드, 저장된 PPO 정책 로드 |
| `vis.py` | | 창 관련 헬퍼: 뷰어 키, 패널, 실시간 플롯, 추가 world를 하나의 뷰어에 그리기 |
| `warp_env.py` | | 10용 헬퍼: 제로 카피(zero-copy) torch 뷰로 다루는 MuJoCo Warp 기반 배치 카트-폴(obs, reward, GPU 리셋, CUDA graph) |
| `train_go1_colab.ipynb` | 26, 37 | 무료 Colab GPU에서 Go1 전체 학습 실행(설치 불필요); 정책을 `policies/`로 다운로드 |
| `policies/` | 24, 33, 37 | 저장소에 커밋된 학습된 정책; `06`과 `09`가 자동으로 사용 |

모델은 패키지(Playground의 Go1, MuJoCo Menagerie, mujoco-warp의 휴머노이드)에서 가져오거나 스크립트 안에서 만들며,
이 폴더에는 XML 파일이 없습니다.

## Linux PC 없이 보행 정책 학습하기 (Colab)

네이티브 Windows에서는 JAX가 GPU를 쓰지 못하므로 `07_train_ppo.py`의 전체 PPO 실행은 며칠이 걸립니다.
대신 무료 Colab GPU에서 학습하십시오. 아무것도 설치할 필요가 없습니다.

1. [Google Colab](https://colab.research.google.com/)에서 `train_go1_colab.ipynb`를 엽니다
   (*File → Upload notebook*, 또는 저장소가 공개되면 GitHub에서).
2. *Runtime → Change runtime type → T4 GPU*를 선택한 뒤 *Runtime → Run all*을 실행합니다. 무료 T4에서 약 1시간 걸립니다.
3. 마지막 셀이 `Go1JoystickFlatTerrain_params.pkl`을 다운로드합니다. 이 파일을 `ch07/policies/`에 넣습니다.
4. 본인 PC(Windows 포함)에서:

```bash
uv run 06_playground_rollout.py   # the trained Go1 walking: viewer + video
uv run 09_sim_to_sim.py           # the same policy under pushes, low friction, delay (viewer: MJX vs CPU)
```

노트북은 `uv.lock`과 같은 버전(MuJoCo 4.1.0, playground 0.2.0, brax 0.14.2, JAX 0.12.1)을 고정하므로,
저장된 파일을 `policy.py`로 불러올 수 있습니다. 정책 실행에는 CPU만 있으면 됩니다.
노트북에서 `SMOKE = True`로 설정하면 1분짜리 점검을 실행합니다(보행은 학습되지 않음).

`06`과 `09`의 정책 탐색 순서: `policies/`(커밋된 것), 그다음 `outputs/`에 있는 본인의 전체 실행 결과,
그다음 `--smoke` 정책, 마지막으로 `random`(06) 또는 `zero`(09).

## 살펴볼 점

아래 수치는 다른 작업이 함께 돌고 있던 한 대의 머신(24 스레드 Intel CPU, RTX 5090)에서 얻은 것이므로
대략적인 값으로 보십시오. 인용하기 전에 두 번 실행해 보십시오.

**MJX (02, 03)**
- CPU에서 Go1 64개로 `jit(vmap(mjx.step))`: 약 12,000 steps/s; world 0은 1,000 스텝 후 CPU MuJoCo와
  약 1e-5 이내로 일치합니다(float32 vs float64).
- 접촉(슬라이드 16): Menagerie Go1은 world당 충돌 geom 43개와 접촉 슬롯 1,112개를 가지며, Playground의
  MJX Go1은 geom 5개(구 형태의 발 4개와 바닥)와 슬롯 4개를 가집니다. MJX는 후자를 400-1,000배 빠르게
  진행합니다(약 9 vs 3,000-12,000 steps/s).
- 새 배치 크기는 다시 컴파일되며(3 s), 같은 크기는 컴파일된 코드를 재사용합니다(6 ms).
- 발산하는 world 하나는 자기 행 안에만 머물지만(물리 world들은 서로 독립), 배치 평균을 NaN으로 만듭니다.

**MuJoCo Warp (04)**: 휴머노이드 4,096개, 1,000 스텝: 일반 루프로 약 0.7-1.3 M steps/s, CUDA graph로 7-12 M
steps/s(5-10배). world 0은 CPU MuJoCo와 약 1e-6 이내로 일치합니다.

**데모 1, 처리량 (05)**: Playground의 Go1, 무작위 행동, 초당 전체 물리 스텝 수.

| 환경 수 | CPU, 1 스레드 | CPU, 24 스레드 | MuJoCo Warp, RTX 5090 | MJX (CPU의 JAX) |
|---:|---:|---:|---:|---:|
| 1 | 141,920 | 98,101 | 4,329 | 127 |
| 64 | 112,251 | 1,679,592 | 276,661 | 6,034 |
| 512 | 111,041 | 2,133,670 | 1,934,197 | 7,655 |
| 4,096 | 123,780 | 2,188,544 | 9,171,022 | 8,656 |
| 16,384 | 112,128 | 2,155,129 | 15,194,775 | - |
| 65,536 | 112,986 | 2,196,876 | 14,035,423 | - |

(마지막 실행 결과 `outputs/throughput.csv`로, 슬라이드 7, 22, 36과 같습니다. 이전 실행과는 최대 25 %까지 차이가 났습니다.)

- 환경 1개: GPU가 CPU 코어 1개보다 약 33배 **느립니다**(슬라이드 7).
- GPU는 환경 512개와 4,096개 사이에서 CPU 24 스레드 전체를 앞지르고, 환경 16k개부터 약 15 M steps/s에서
  포화됩니다. 실제 시간 1초당 약 17시간의 로봇 시간입니다.
- 표에 없는 첫 호출: Warp 커널 컴파일 12 s(모델 첫 실행 시, 이후 캐시됨); MJX jit는 CPU에서 배치 크기마다
  2-4 s.
- Windows CPU의 MJX는 CPU MuJoCo보다 훨씬 느립니다. 이 열은 위 플랫폼 표의 요점을 보여 주는 것이지,
  GPU에서의 MJX 성능을 나타내는 것이 아닙니다.

**Playground (06, 07)**: 무작위 정책은 약 1 s 안에 넘어지고, zero 정책은 서 있습니다.
`--smoke` 학습(환경 16개, 20k 스텝)은 CPU에서 약 1분 걸리며 보행을 학습하지 못합니다. 파이프라인을
점검하고 06과 09가 불러올 수 있는 가중치를 저장하는 용도일 뿐입니다.

**시스템 식별 (08)**: 관절별 피팅은 여섯 값을 모두 0.1 % 이내로 복원합니다(RMS 오차 1 mrad,
노이즈와 같은 수준). 슬라이드 버전(모든 관절에 하나의 값)은 두 관절을 동시에 맞추지 못합니다(60 mrad).
느린 사인파는 스윕과 스텝 입력보다 armature를 약 7배 덜 정밀하게 결정합니다. `mujoco.rollout`으로 24 스레드에서
후보 파라미터 세트 1,024개: 약 5 s 대신 0.3 s.

**Sim-to-sim (09)**: 우리의 NumPy 관측값은 Playground의 관측값과 1e-5 이내로 일치합니다. smoke 또는 zero 정책에서는
로봇이 가만히 서 있기 때문에 nominal, 전체 충돌, 낮은 마찰, 지연 실행에서 버티는 것일 뿐이며, 밀기를 받으면
넘어집니다. 학습된 정책은 모든 행에서 버티면서 명령 속도를 추종해야 합니다.

**데모 3, 네이티브 Windows에서 GPU RL (10)**: RTX 5090에서 얻은 수치입니다(다른 작업이 머신을 사용 중이었을 수
있으므로 인용하기 전에 두 번 실행하십시오).

| | balance (기본값) | swing-up |
|---|---:|---:|
| 물리만, CUDA graph, world 4,096개 | 12-13 M env steps/s (25 M `mj_step`/s) | 동일 |
| 롤아웃 (정책 + 물리 + 리셋) | 1.8 M env steps/s | 1.7 M env steps/s |
| PPO 업데이트 포함 전체 학습 루프 | 380,000 env steps/s | 380,000 env steps/s |
| 학습 | 100 반복, 13 M 스텝, 34 s | 150 반복, 20 M 스텝, 52 s |
| 평균 에피소드 리턴 (최대 500) | 22 -> 500 (약 7 M 스텝에서 500 도달) | 0 -> 428 |
| 결정론적 평가, world 4,096개 | 모두 10 s 동안 균형 유지 | 모두 스윙업 후 직립 유지 |

- 새 머신에서의 첫 실행: Warp가 커널을 약 16 s 동안 컴파일합니다(이후 캐시됨). balance 전체 실행은
  콜드 상태에서 53 s, 웜 상태에서 36 s 걸렸습니다.
- 병목은 물리가 아니라 PPO 업데이트입니다. 작은 커널 실행(kernel launch)이 많기 때문입니다.
  `--envs 16384`에서는 전체 루프가 1.4 M env steps/s(물리 41 M env steps/s)로 돌고, balance는
  30 반복(11 s) 만에 해결됩니다.
- Swing-up에는 실패 종료 조건이 없고 시간 제한만 있으며, 레일에는 끝 멈춤(end stop)(관절 한계(joint limit))이 있습니다.
  "카트가 레일을 벗어나면 에피소드 종료"로 설정하면 PPO는 40 스텝 후 일부러 충돌하는 법을 학습합니다. 막대가
  매달려 있는 동안 보상은 0에 가까우므로, 에피소드를 끝내도 잃을 것이 없기 때문입니다. 보상 설계가 중요합니다.
- 관절 한계는 물리 속도를 떨어뜨립니다. 관절 한계가 없으면(구속 조건이 전혀 없으면) 같은 graph가 18 M env
  steps/s로 실행되었습니다.

**접촉 간극(contact gap) (11, CPU 전용)**: 40 × 40 × 120 mm 상자를 50 mm/s로 밀면, 30-40 mm 높이에서 밀 때는
미끄러지고 41 mm 이상에서는 넘어집니다(이론값 h* = w / 2mu = 40 mm, mu 0.5일 때). 38 mm에서는 mu 0.55가
상자를 넘어뜨립니다. 자유 공간에서는 같은 1 mm가 손가락을 1 mm 움직일 뿐입니다. 대역 "실제" 시행 20회
(높이 38 ± 1 mm, mu 0.45-0.6)와 비교하면 시뮬레이터의 결과는 20회 중 11회 일치했습니다. 미끄러짐 힘
(시뮬레이션 0.881 N, "실제" 0.866 ± 0.072 N)을 시뮬레이터를 통해 보정하면 각 시행의 mu를 0.04 이내로
복원합니다(F / mg만으로는 mu 0.5에서 0.45로 읽힙니다. MuJoCo의 소프트 마찰은 mu N보다 작은 힘에서 미끄러지기 때문입니다).

**jit 내부 (12)**: `jit(reset_python)`은 `TracerBoolConversionError`를 발생시킵니다. `jnp.where`를 쓰면 테스트 world
4,096개 중 1,365개를 약 15 µs에 리셋합니다. 정적인 `h_fall`은 새 값마다 다시 컴파일되지만(25-46 ms), 배열
인자는 한 번만 컴파일됩니다. 3,000 스텝짜리 Python 루프는 컴파일에 24 s, `lax.fori_loop`은 0.09 s가 걸리며 결과는
같습니다.

**랜덤화된 world (13)**: 하나의 컴파일된 step에서 마찰 계수 256개(컴파일 5 s, CPU에서 약 9,600 world-steps/s).
mu 0.75 미만에서는 모든 상자가 쿨롱 거리의 0.6 % 이내로 미끄러지고, mu ≥ 0.76인 상자 41개는 미끄러지는 대신
다음 면으로 넘어갑니다.

**자동 리셋 (14)**: 시뮬레이션 시간 20 s 동안 0.17-2.40 s 길이의 에피소드 37,060개; 디바이스에서 world 1,024개
전체가 스텝당 3.3 ms, 매 스텝 NumPy로 복사하면 35 ms(10.6배).

**기울기 (15)**: `jax.grad` (-0.700, 0, -1.031) vs 유한 차분 (-0.699, 0, -1.032); 손실과 기울기를 함께 계산하는
비용은 손실만 계산할 때의 7.5배; 경사 하강 32스텝으로 빗나간 거리가 1,246 mm에서 0.99 mm로 줄어듭니다. 벽이 있을 때:
접촉 전 기울기는 +1이지만, 이후 0.8 m/s에서 기울기는 -1.9 s라고 나오는 반면 곡선의 실제 기울기는 -0.11 s입니다.

**컴파일 비용 (16)**: world 256개의 Go1: trace 1.9 s, lower 0.5 s, compile 7.6 s; 웜 상태의 영구 캐시가 있으면
compile은 0.3 s(디스크 0.7 MB)로 줄지만, trace와 lower는 여전히 실행됩니다.

**float32 (17)**: MJX float32는 4.4 s 후 CPU float64에서 0.1 rad 벗어나고, 1e-9 rad 어긋나게 시작한 float64 실행은
7.8 s 후에 벗어납니다. 에너지(22.56 J)는 float32에서 1.4e-4 J, float64에서 5e-5 J 표류합니다.

**지연 (18)**: 모델에 지연이 없으면 감쇠가 0.77(실제 0.40)로 피팅되고 RMS는 98 mrad입니다. 스윕은
정확히 20 ms를 찾아내며(0.99 mrad, 노이즈 수준), 감쇠는 0.400입니다.

**PPO 예산 (19)**: 환경 8,192개 × 20 스텝 = 반복당 transition 163,840개, 기울기 스텝 128회, 반복 1,221회,
물리 스텝 10억 회(로봇 시간 46일).
