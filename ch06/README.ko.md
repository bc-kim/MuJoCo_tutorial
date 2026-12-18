# 6강: MuJoCo를 이용한 강화학습

[English](README.md)

6강 예제 코드입니다. 각 스크립트는 하나 이상의 슬라이드에 대응합니다.

| 스크립트 | 슬라이드 | 내용 |
|---|---|---|
| `arm.xml` | 18 | 위치 서보(position servo)와 엔드이펙터 사이트 `ee`를 갖춘 직접 작성한 7관절 팔 |
| `reach_env.py` | 18, 19, 26, 27 | `ReachEnv`: 슬라이드 18의 Gymnasium 환경(관측 17개). 도메인 랜덤화(domain randomization)와 행동 지연(action delay) 포함 |
| `viz.py` | - | 스크립트들이 공유하는 창 도우미 함수(뷰어 키, 텍스트 패널, 실시간 플롯, 나란히 놓인 월드) |
| `01_gym_interface.py` | 15, 16 | 무작위 정책으로 Ant-v5에서 돌리는 `reset`/`step` 루프, 내장 환경들의 행동/관측 크기. **뷰어:** 무작위 행동을 받는 Ant, 각 `step()`이 반환하는 값(행동, 관측의 일부, 보상, terminated, truncated)을 보여주는 패널, 보상과 몸통(torso) 높이 및 healthy 구간의 플롯. **플롯:** 내장 환경들의 행동/관측 크기 |
| `02_ant_reward_terms.py` | 20, 21 | `info`에서 읽은 Ant의 네 가지 보상 항, 에피소드가 끝나는 이유, critic과 SB3에서의 terminated와 truncated의 차이. **뷰어:** 스텝마다 네 항과 그 합의 실시간 플롯, healthy 구간 대비 몸통 높이, 에피소드 합계와 에피소드 종료 이유(`Enter`: 약한 / 완전한 무작위 행동). **플롯:** 10개 에피소드의 항을 누적한 그래프, 에피소드별 몸통 높이 |
| `03_reach_env_check.py` | 18, 19, 22, 29 | `check_env`, 관측 스케일, 무작위 정책 기준선(성공 여부만 주는 보상이 왜 평탄하게 머무는지). **뷰어:** 목표 마커와 손-목표 연결선이 있는 ReachEnv, 17개 관측과 보상 및 플래그를 보여주는 패널, 1 cm 기준선이 있는 거리 플롯(`C`: 무작위 정책 / 목표에 도달하는 손으로 작성한 IK 제어기). **플롯:** 관측 스케일, 무작위 정책의 최근접 거리 |
| `04_actor_critic.py` | 9, 11, 12 | Actor와 critic 네트워크, 샘플링된 행동과 결정적(deterministic) 행동, 어드밴티지(advantage), PPO 확률 비(probability ratio)와 클리핑(clipping). **플롯:** 학습 전과 학습 후 actor의 가우시안 분포, 행동 분산, 클립 구간과 함께 본 비율 대 어드밴티지, 학습된 에피소드를 따라 critic의 가치와 실제 반환값(return) 비교. 또한 학습된 ReachEnv 정책의 개별 행동을 그 critic으로 평가합니다: delta = r + gamma V(s') - V(s) (슬라이드 12). |
| `05_randomization.py` | 23, 25-27 | 랜덤화된 리셋이 바꾸는 것, "nominal 값이 아닌 현재 값 기준 스케일링" 버그, 위치 서보의 모터 강도, 지연 버퍼, 엔코더 노이즈. **뷰어:** nominal 팔 하나와 랜덤화된 팔 네 개를 나란히 놓고 같은 명령을 주며, 각 팔의 질량, kp, 지연, 밀기(빨간 화살표)를 보여주는 패널, 관절 2 플롯. **플롯:** 누적되는 버그, gear 대 kp, 지연 버퍼 |
| `06_train_reach.py` | 29-31 | `ReachEnv`에서 PPO 학습(고정 또는 `--randomize`), 모델과 곡선 저장. 학습은 헤드리스(headless)로 진행되며, **학습 후** 학습 곡선과 학습된 정책을 뷰어에서 보여줍니다(`--watch`로 저장된 실행을 다시 열 수 있음) |
| `07_train_ant.py` | 29, 30 | 슬라이드 29의 코드를 Ant-v5에 적용, 곡선과 영상 포함. **학습 후:** 곡선, 이어서 뷰어에서 학습된 Ant(반환값, 걸은 거리, 보상 및 x 플롯; 저장된 실행은 `--watch`) |
| `08_evaluate.py` | 29, 30 | 저장된 정책 불러오기, 성공률, 영상 녹화. **뷰어:** 새로운 목표들에 대해 실시간으로 동작하는 정책과 성공 카운터, 거리 플롯(`D`: 결정적 / 샘플링) |
| `09_compare_dr.py` | 31 | 데모: nominal, 더 무거운, 더 약한, 밀린, 지연된 팔에서 고정 정책과 랜덤화 정책 비교. **플롯:** 성공률 막대 그래프. **뷰어:** 같은 목표에서 두 정책을 나란히 표시, 키 `1`-`5`로 테스트 조건 선택, 조건별 성공 카운터 |
| `10_throughput.py` | 29, 32 | 초당 스텝 수: DummyVecEnv 대 SubprocVecEnv, CPU 대 GPU에서의 PPO. **플롯:** 결과 수치를 막대 그래프로 표시(`--quick`으로 빠르고 대략적인 실행) |
| `11_policy_gradient_basics.py` | 8, 10, 13 | 두 개의 숫자로 이루어진 선형 정책을 쓰는 1관절 팔에서 PPO의 바탕이 되는 아이디어: 정책 경사(policy gradient)의 세 가지 추정(전체 반환값, reward to go, 기준선(baseline) 차감)과 그 노이즈; 한 배치를 제한 없이 최적화한 경우와 PPO 클립을 적용한 경우(약속된 이득 대 실제 이득); 좋은 critic과 20 % 틀린 critic에 대한 Monte Carlo, TD, GAE 타깃 비교. **플롯:** 경사 분포 구름과 학습 곡선, 약속된 이득 대 실제 이득, 타깃 히스토그램 |
| `12_friction_range.py` | 24 | 측정으로서의 기울이기 시험(tilt test)(mu = 미끄러짐 각도의 tan); MuJoCo의 마찰 결합 규칙(두 geom 중 최댓값, 또는 priority가 높은 쪽); 랜덤화된 블록 마찰이 조용히 무시되는 경우. **뷰어:** 천천히 기울어지는 바닥 위의 블록 세 개(mu 0.3, priority가 있는 mu 0.3, mu 0.7) |

출력물(모델, 로그, 플롯, 영상, 표)은 `outputs/`에 저장됩니다.

번호가 붙은 모든 스크립트는 먼저 결과를 터미널에 출력한 뒤 창을 엽니다.
어느 스크립트든 `--no-window`를 추가하면 모든 창을 건너뜁니다(플롯과 영상은 여전히 저장됨).
뷰어에서: **Space**는 일시정지 / 재개, **Right arrow**는 일시정지 중 한 스텝 진행,
**Backspace**는 에피소드 리셋입니다. 왼쪽 아래의 키 도움말 패널에 추가 키가 나열되어 있습니다.
측면 UI 패널은 숨겨져 있으며, Tab과 Shift+Tab으로 표시할 수 있습니다. 학습 스크립트는
학습 중에는 절대 렌더링하지 않습니다.

## 설치

Windows 11에서 MuJoCo 4.1.0, Gymnasium 1.4.0, Stable-Baselines3 2.9.2, PyTorch 2.14, Python 3.12로
테스트했습니다. [uv](https://docs.astral.sh/uv/)를 사용하는 경우 저장소 루트에서:

```bash
uv sync --all-extras
cd ch06
uv run python 06_train_reach.py
```

pip를 사용하는 경우:

```bash
pip install mujoco "gymnasium[mujoco]" stable-baselines3 tensorboard torch mediapy matplotlib imageio-ffmpeg
```

## 실행

```bash
python 01_gym_interface.py                 # add --no-window to any script: no windows
python 02_ant_reward_terms.py
python 03_reach_env_check.py
python 04_actor_critic.py
python 05_randomization.py
python 06_train_reach.py                   # fixed simulator, ~7 min  -> outputs/ppo_reach_fixed.zip
python 06_train_reach.py --randomize       # randomized,       ~7 min  -> outputs/ppo_reach_dr.zip
python 07_train_ant.py                     # Ant-v5, ~10 min; --timesteps 2_000_000 for a longer run
python 06_train_reach.py --watch --name fixed   # no training: curves + viewer of a saved run
python 08_evaluate.py --model fixed        # success rate + outputs/eval_ppo_reach_fixed.mp4
python 09_compare_dr.py                    # the slide 31 table -> outputs/compare_dr.md
python 10_throughput.py                    # --quick: a rough run in seconds
python 11_policy_gradient_basics.py        # seconds: gradient noise, step size, MC vs TD
python 12_friction_range.py                # tilt test and MuJoCo's friction rule
tensorboard --logdir outputs               # the curves of slide 30, live
```

모든 학습 스크립트는 더 긴 학습을 위해 `--timesteps`를 받습니다. 예:
`python 06_train_reach.py --randomize --name dr_10m --timesteps 10_000_000` (~20 min), 이후
`python 09_compare_dr.py --fixed fixed_10m --dr dr_10m`.
각 스크립트는 플롯을 `outputs/`에 저장하고 화면에도 표시합니다(`--no-window`인 경우 제외).
디스플레이가 없는 Linux 서버에서는 영상을 위해 `MUJOCO_GL=egl`을 설정하세요.

## 관찰 포인트

RTX 5090을 갖춘 24스레드 데스크톱 CPU에서 다른 작업과 동시에 돌린 한 번의 실행 결과이므로,
시간은 대략적인 값입니다.

- **학습은 CPU에서 빠르다 (10):** 환경 16개를 쓰는 PPO는 정책을 CPU에 두었을 때 8,700 steps/s,
  GPU에 두었을 때 4,300 steps/s로 동작했습니다. 64-64 네트워크는 GPU의 이점을 보기에는 너무
  작습니다. 병렬 프로세스는 한 스텝이 비쌀 때 도움이 됩니다: Ant-v5는 `DummyVecEnv`로 7,600 steps/s,
  `SubprocVecEnv`로 22,300 steps/s였지만, 스텝이 저렴한 팔은 이득이 없습니다(둘 다 ≈ 31,000).
- **Reach, 고정 시뮬레이터 (06):** 3 M 스텝에 6.8 min. 평균 에피소드 보상 −239 → −6.0,
  학습 중 성공률 0 → 96 %. 에피소드 길이는 250에서 ≈ 50 스텝으로 줄고(목표 도달까지 1 s),
  행동 분산은 1.0에서 0.3으로, 가치 손실(value loss)은 1000× 줄어듭니다.
- **결정적 정책은 학습 곡선과 같지 않다 (08):** 새로운 목표 50개에서 결정적 정책은 에피소드의
  70 %에서 1 cm 이내에 도달했고(최종 거리 중앙값 0.9 cm), 샘플링된 행동은 96 %였습니다.
  에피소드는 손이 처음으로 1 cm 안에 들어오는 순간 끝납니다. 탐색 노이즈는 손을 흔들어 그 안으로
  밀어 넣지만, 평균 행동은 몇 밀리미터 바깥에 머물 수 있습니다.
- **Reach, 랜덤화 (06 --randomize):** 3 M 스텝에 6.2 min, 보상 −234 → −19,
  학습 중 성공률 0 → 56 %. 랜덤화는 과제를 더 어렵게 만들어 학습이 느려집니다:
  슬라이드 23의 대가입니다.
- **슬라이드 31 데모 (09), 3 M 스텝 정책, 셀당 50 에피소드:**

  | 테스트 조건 | 고정 학습 | 랜덤화 학습 |
  | --- | --- | --- |
  | Nominal 모델 | 72% (0.9 cm) | 8% (3.2 cm) |
  | 몸체 질량 +20% | 66% (0.9 cm) | 12% (3.4 cm) |
  | 모터 강도 −20% | 54% (1.0 cm) | 12% (3.7 cm) |
  | 30 N으로 0.1 s 밀기 | 64% (0.9 cm) | 8% (3.7 cm) |
  | 행동 지연 40 ms | 6% (19.5 cm) | 38% (6.3 cm) |

  1 cm 이내 성공률(최종 거리 중앙값). 고정 정책은 nominal 팔에서 더 정밀하고 질량, 강도,
  밀기에도 대처하지만, 40 ms 지연에서는 진동합니다(영상을 확인하세요): 이것이 슬라이드 27의
  실패 사례입니다. 랜덤화 정책은 덜 정밀하지만(엔코더 노이즈도 보기 때문) 지연 하에서도 계속
  동작합니다.
- **더 긴 학습 (각 10 M 스텝; 고정 20.3 min, 랜덤화 19.4 min):**

  | 테스트 조건 | 고정 학습 | 랜덤화 학습 |
  | --- | --- | --- |
  | Nominal 모델 | 92% (0.9 cm) | 30% (3.2 cm) |
  | 몸체 질량 +20% | 86% (0.9 cm) | 30% (3.2 cm) |
  | 모터 강도 −20% | 84% (0.9 cm) | 24% (3.0 cm) |
  | 30 N으로 0.1 s 밀기 | 92% (0.9 cm) | 36% (2.9 cm) |
  | 행동 지연 40 ms | 2% (21.5 cm) | 54% (1.0 cm) |

  패턴은 유지됩니다: 이 강성이 높은 서보 팔에는 질량, 강도, 짧은 밀기가 거의 영향을 주지 않으며,
  고정 정책을 무너뜨리는 것은 지연입니다. 랜덤화 정책의 결정적 성공률은 낮게 유지됩니다
  (샘플링된 행동은 nominal 팔에서 82 %에 도달). 정밀해지려면 더 많은 학습이 필요하며, 이것이
  랜덤화의 대가입니다. 결론을 내리기 전에 여러 시드(seed)로 실행해 보세요.
- **Ant (07):** 1.5 M 스텝에 9.5 min (2,600 steps/s). 평균 에피소드 보상 −93 → 71,
  에피소드 길이 89 → 155 스텝: 분명히 학습하고 있지만 아직 잘 걷지는 못합니다. PPO 기본 설정으로는
  Ant에 2 M 스텝을 훨씬 넘는 학습이 필요합니다. 테스트 에피소드 하나는 끝나기 전까지 1.2 m를 걸었습니다.
- **Ant의 종료 (02):** 무작위 발차기는 넘어짐이 아니라 몸통이 1.0 m *위로* 튀어 오르면서
  Ant 에피소드를 끝냅니다: "healthy"는 높이 구간이며, 그 구간 안에 있는 뒤집힌 ant도 여전히
  생존 보너스를 받습니다.
- **클리핑은 부드럽다 (04):** PPO 업데이트 한 번 후 샘플의 12 %가 확률 비 0.8-1.2 밖에
  있었습니다(범위 0.6-1.5). Ant 실행에서 SB3가 기록한 `clip_fraction`은 ≈ 0.4였습니다.
- **랜덤화 세부사항 (05):** 질량을 nominal 값이 아닌 현재 값 기준으로 U(0.8, 1.2) 스케일링하면
  1000 에피소드 후 1e-6 kg까지 랜덤 워크합니다. 위치 서보의 `actuator_gear`를 1.1배 하면 목표가
  이동합니다(어깨가 1.079 rad 대신 0.970에 안착). `gainprm[0]`과 `biasprm[1]`을 스케일링하면
  강성만 바뀝니다(처짐 0.079 → 0.071 rad).
- **정책 경사 (11):** 같은 16 에피소드 배치에서, 경사의 노이즈는 전체 반환값을 쓰면 평균의 3.2×,
  reward to go를 쓰면 2.1×, 기준선을 쓰면 0.77×였습니다. 같은 스텝 크기에서 기준선 버전만 매 점검마다
  개선되었고(반환값 −10.5 → −6.4), 나머지는 −143까지 떨어졌습니다. 한 배치를 제한 없이 1000 스텝
  최적화하자 +1.23을 약속했지만 새 에피소드에서는 −1.19를 냈습니다(비율 최대 38). PPO 클립을 쓰면
  +0.03을 약속하고 +0.02를 냈습니다. 첫 스텝에 대해 Monte Carlo 타깃의 분산은 0.37, TD는 0.008
  (20 % 틀린 critic에서 편향 +0.95), GAE (0.95)는 0.23(편향 +0.25)이었습니다.
- **마찰 (12):** 기울이기 시험은 mu를 0.01 이내로 복원합니다(0.5는 26.97°에서 미끄러짐,
  atan 0.5 = 26.57°; 소프트 접촉(soft contact)은 한계보다 약간 낮은 각도에서 조금씩 미끄러집니다).
  mu 0.5 바닥 위에서 mu 0.3 블록은 블록의 priority가 더 높지 않으면(17.1°) 바닥 값인 27.0°에서
  미끄러집니다. U(0.3, 0.7)에서 뽑은 블록 mu 8개 중 0.5 미만인 것은 priority가 같을 때 하나도
  살아남지 못했고, priority를 주면 8개 모두 살아남았습니다.
