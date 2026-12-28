# ETT 오일 온도 예측: RNN / LSTM / GRU 비교

## 파일 구성

| 파일 | 내용 |
|---|---|
| `ett_common.py` | 실험 설정(CONFIG), 데이터 처리, 모델, 학습·평가 함수 |
| `step1_eda.py` | 1단계: 데이터 탐색(EDA) 그래프와 통계 |
| `step2_compare.py` | 2단계: 세 모델 동일 조건 비교 + Naive 기준선 |

## 실험 설정 요약

- 데이터: ETTh1, 시간 순서 6:2:2 분할 (학습 10,452 / 검증 3,484 / 테스트 3,484시간)
- 문제: 7개 변수의 과거 96시간 → 미래 24시간 OT 예측
- 정규화: 인스턴스 정규화 (입력 96시간 구간마다 자기 평균·표준편차로 정규화 후 예측값을 되돌림)
- 모델: 순환층 2개(hidden 64) + 선형층 1개, 셀 종류만 RNN / LSTM / GRU로 변경
- 학습: Adam(lr 0.001), 배치 64, 최대 50 epoch, 조기 종료 7, 기울기 클리핑 1.0
- 반복: 시드 0, 1, 2 → 평균 ± 표준편차
- 평가: 테스트 구간, °C 단위 MAE / MSE / RMSE / R²

설정을 바꾸려면 `ett_common.py` 맨 위의 `CONFIG`만 수정하면 됩니다.

## 실행 방법 (Anaconda Prompt)

```
conda activate grad-school
cd 압축을_푼_폴더
python step1_eda.py
python step2_compare.py
```

- 처음 실행할 때 데이터를 인터넷에서 받아 `data/` 폴더에 저장합니다.
- 결과 표와 그래프는 `results/` 폴더에 저장됩니다. 2단계 결과는 `results/step2_instance/`에 저장됩니다.
- 이전 방식(전역 정규화) 결과가 필요하면 `CONFIG`의 `"norm"`을 `"global"`로 바꿔 실행하세요. `results/step2_global/`에 따로 저장됩니다.
- 실행 첫 줄에 `장치: GPU (...)`이 보이면 GPU로 학습 중입니다.
- 그래프 창이 뜨면 창을 닫아야 프로그램이 끝납니다.
