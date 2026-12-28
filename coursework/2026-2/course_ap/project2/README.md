# 프로젝트2: ETT 오일 온도 예측 (RNN / LSTM / GRU 비교)

변압기의 과거 96시간 데이터로 앞으로 24시간의 오일 온도(OT)를 예측하고, 순환 신경망 세 종류를 같은 조건에서 비교합니다.

## 결과

ETTh1 테스트 구간, 시드 3개의 평균 ± 표준편차입니다.

| 모델 | MAE (°C) | RMSE (°C) | R² | Naive 대비 MAE 개선 |
|---|---|---|---|---|
| Naive (마지막 값 유지) | 1.442 | 1.951 | 0.680 | - |
| RNN | 1.326 ± 0.012 | 1.778 ± 0.008 | 0.734 ± 0.003 | 8.0% |
| LSTM | 1.344 ± 0.013 | 1.790 ± 0.013 | 0.731 ± 0.004 | 6.8% |
| **GRU** | **1.319 ± 0.028** | **1.770 ± 0.023** | **0.736 ± 0.007** | **8.6%** |

- GRU의 평균 오차가 가장 작지만, 모델 간 차이는 시드 편차와 비슷한 수준입니다.
- 1시간 뒤와 24시간 뒤 예측에서는 Naive의 MAE가 더 작습니다. 6시간 뒤와 12시간 뒤에서는 세 모델이 모두 앞섭니다.
- 검증 손실 기준 최적값은 세 모델 모두 입력 길이 168시간, hidden size 128입니다.
- 같은 방법을 ETTh2에 적용하면 Naive 대비 MAE가 38~41% 개선됩니다.
- ETTh1에서 학습한 모델을 ETTh2에 그대로 쓰면 개선 폭이 10~16%로 줄어듭니다.

## 실험 설정

| 항목 | 내용 |
|---|---|
| 데이터 | ETTh1, 시간 순서 6:2:2 분할 (학습 10,452 / 검증 3,484 / 테스트 3,484시간) |
| 입력 → 출력 | 변수 7개의 과거 96시간 → 미래 24시간 OT |
| 정규화 | 인스턴스 정규화 (입력 구간마다 자기 평균·표준편차로 정규화한 뒤 예측값을 되돌림) |
| 모델 | 순환층 2개(hidden 64) + 선형층 1개, 셀 종류만 변경 |
| 학습 | Adam(lr 0.001), 배치 64, 최대 50 epoch, 조기 종료 7, 기울기 클리핑 1.0 |
| 반복 | 시드 0, 1, 2 |

설정은 `ett_common.py`의 `CONFIG`에서 바꿉니다.

## 실행 방법

```bash
pip install numpy pandas matplotlib torch
python step1_eda.py
python step2_compare.py
python step3_ablation.py seq_len        # 입력 길이
python step3_ablation.py hidden_size    # 은닉 크기
python step4_analysis.py
python step5_etth2.py
```

- 4·5단계는 2단계 결과를 사용하므로 순서대로 실행합니다.
- 데이터는 `data/`에 들어 있습니다. 파일이 없으면 자동으로 내려받습니다.
- GPU가 있으면 자동으로 사용합니다.
- 그래프 창이 뜨면 창을 닫아야 프로그램이 끝납니다.
- 전역 정규화와 비교하려면 `CONFIG`의 `"norm"`을 `"global"`로 바꿔 2단계를 실행합니다. 결과는 `results/step2_global/`에 저장됩니다.

## 파일 구성

| 파일 | 내용 | 결과 폴더 |
|---|---|---|
| `ett_common.py` | 설정, 데이터 처리, 모델, 학습·평가 함수 | - |
| `step1_eda.py` | 데이터 탐색 | `results/` |
| `step2_compare.py` | 세 모델과 Naive 비교 | `results/step2_instance/` |
| `step3_ablation.py` | 입력 길이, 은닉 크기 등 한 변수씩 바꾸는 실험 | `results/step3_<변수>/` |
| `step4_analysis.py` | 예측 시점별·월별 오차 분석 | `results/step4/` |
| `step5_etth2.py` | ETTh2 독립 실험과 교차 실험 | `results/step5_etth2/` |
