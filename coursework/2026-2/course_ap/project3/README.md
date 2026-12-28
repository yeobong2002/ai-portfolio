# 프로젝트3: SKAB 데이터셋 이상탐지

충북대학교 대학원 산업인공지능학과 여인봉 (2026254010)

가우시안 혼합 모델과 LSTM 오토인코더로 펌프 센서 데이터의 이상 구간을 찾고, 성능 개선 실험과 결과 분석을 수행한다.

## 실행 방법

```bash
pip install numpy pandas scikit-learn scipy matplotlib seaborn torch
python run_all.py                  # 1~4단계 전체 실행 → results/ 폴더
```

- 데이터(SKAB)가 없으면 GitHub에서 자동으로 내려받아 `SKAB/data`에 저장합니다.
- 모든 화면 출력은 `results/run_all.log`에도 저장됩니다.
- 중간에 멈췄다면 `python run_all.py --from-stage 3`처럼 그 단계부터 다시 실행할 수 있습니다. 3단계는 학습한 점수를 캐시에 저장하므로, 다시 실행하면 이미 학습한 부분은 건너뜁니다.
- `python run_all.py --quick`은 에포크와 seed를 줄여 동작만 확인하는 모드입니다(보고서용 결과 아님).
- 2단계 그래프만 다시 그리려면 `python run_stage2.py --plots-only`를 쓰면 됩니다(저장된 점수 사용, 학습 없음).

## 용어

| 코드·CSV의 키 | 보고서·그래프 표기 |
|---|---|
| `GMM` | 가우시안 혼합 모델 |
| `LSTM-AE` | LSTM 오토인코더 |
| `FAR` | 오경보율 (정상인데 알람이 울린 비율) |
| `MAR` | 미탐율 (고장인데 놓친 비율) |
| `p99`, `p99.5`, `p95` | 정상 구간 점수의 상위 1%, 0.5%, 5% 경계 |

센서는 그래프에서 한글로 표시합니다(Thermocouple = 순환수 온도, Temperature = 모터 온도 등). 표시 이름은 `skab_plot.py`에서 한곳에 관리합니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `run_all.py` | 1~4단계 통합 실행 |
| `skab_preprocess.py` | 데이터 다운로드, 전처리, 윈도우 생성 |
| `skab_eda.py` | 1단계 데이터 분석 그래프 |
| `skab_models.py` | `GMMDetector`(가우시안 혼합 모델), `LSTMAEDetector`(LSTM 오토인코더) |
| `run_stage2.py` | 2단계 모델 구현 및 비교 |
| `run_stage3.py` | 3단계 성능 개선 실험(E1~E5) 및 최종 설정 선정 |
| `run_stage4.py` | 4단계 결과 분석 (유형별, 탐지 지연, 통계 검정, 오류 분석, 고장 후 센서 상태) |
| `skab_plot.py` | 한글 폰트 자동 설정, 모델·센서 한글 표시 이름 |
| `quick_compare.py` | 2단계 모델 선정용 후보 6종 사전 비교 |
| `run_peer_review.py` | 동료검토 질문 3개 추가 실험 (3단계 결과 필요, `python run_peer_review.py`) |
| `reports/` | 단계별 보고서(MD) 4개, 동료검토 추가 실험 보고서, 보고서에 들어간 그래프 |

### 3단계 실험 번호

| 실험 | 요인 |
|---|---|
| E1 | 임계값 (상위 5/1/0.5/0.1%, 평균+3σ) |
| E2 | 센서 선택 (압력·전압·전류 제외) |
| E3 | 윈도우 길이 (LSTM 오토인코더, 30/60/120초) |
| E4 | 연속 k초 후처리 (1/3/5/10초) |
| E5 | 모델 크기 (가우시안 성분 수·공분산, LSTM 오토인코더 잠재 크기) |

## 결과 폴더 (`results/`)

| 폴더/파일 | 내용 |
|---|---|
| `preprocess_summary.csv` | 파일별 전처리 요약 |
| `eda_out/` | 1단계 그래프, 파일별 요약 |
| `stage2_out/` | 2단계 지표, 점수, 그래프 |
| `stage3_out/` | E1~E5 결과(`ablation.csv`), 선정 근거(`selection.csv`), 최종 설정(`best_config.json`), 개선 전후(`final.csv`), 그래프 |
| `stage4_out/` | 유형별 성능, 탐지 지연, 파일별 AUC, 오류 분석, 고장 후 센서 상태, 그래프 |
| `run_all.log` | 전체 실행 로그 |

## 재현성 관련 설정

- LSTM 오토인코더의 미니배치를 섞는 순서는 항상 CPU 난수로 만듭니다. 그래서 CPU와 GPU의 결과 차이가 줄어듭니다. GPU 연산 자체의 미세한 차이는 남을 수 있습니다.
- 3단계에서 LSTM 오토인코더 설정은 seed 3개 평균으로 비교합니다. 기준 설정보다 AUC가 max(0.005, seed 표준편차) 넘게 높을 때만 설정을 바꾸고, 그 근거는 `stage3_out/selection.csv`에 남습니다.
- 4단계 탐지 지연은 고장 직전에 알람이 꺼져 있던 경우만 집계합니다. 이미 알람이 켜져 있으면 지연이 0초로 계산되어 실제보다 좋아 보이기 때문입니다.
