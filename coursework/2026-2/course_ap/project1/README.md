# Project 1 — 전국 산업단지 입주업체 수 예측 (회귀)

충북대학교 산업인공지능연구센터 어프렌티스 프로젝트 · 2주차(학습·검증·테스트 / Feature Scaling) 적용 과제

- 데이터: 한국산업단지공단 전국산업단지현황통계(일반), 공공데이터포털, 810행 × 14열
- 목표(Y): 입주업체(개) / 입력(X): 지정면적, 분양률, 시도(원-핫), 조성상태(원-핫)
- 모델: 의사결정나무, KNN

## 폴더 구조
```
project1_산업단지_입주업체_예측/
├─ README.md
├─ data/raw/      원본 CSV (UTF-8 BOM, 컬럼명 뒤 공백 → 코드에서 strip)
├─ src/           project1_pipeline.py  (분할 → 튜닝 → 모델 선택 → 테스트 1회)
├─ results/       tuning_validation.csv (검증 점수 전체), final_test_metrics.csv
├─ docs/lecture/  2주차 강의 PDF 2종 + 정리본(.md)
└─ reports/       Project1_최종본.pptx, archive/ (이전 생성 버전 v1~v4)
```

## 실행
```bash
pip install pandas scikit-learn
python src/project1_pipeline.py
```

## 원칙(코드에 반영)
1. 6:2:2 분할(shuffle, random_state=42). 테스트는 마지막에 1회만 평가
2. 하이퍼파라미터·모델·스케일러 선택은 검증 RMSE만 사용
3. 스케일러는 학습 데이터로만 fit(누수 방지), 연속형 2개 컬럼에만 적용
4. 최종 모델은 학습+검증으로 재학습 후 테스트 평가

## 재현 결과
| 항목 | 값 |
|---|---|
| 평균 예측 기준선 검증 RMSE | 327.24 |
| 의사결정나무 최적(검증) | max_depth=6, min_samples_leaf=5, RMSE 314.37 |
| KNN 최적(검증) | K=3, uniform, RobustScaler, RMSE 302.78 |
| 최종 선택 | KNN (검증 RMSE 최저) |
| 테스트 RMSE (1회) | 187.83 (MAE 70.72, R² −4.32) |

R²가 음수인 이유: 테스트 세트의 Y 분산이 학습·검증보다 훨씬 작아 평균 예측보다 나쁘게 계산됨(Y 왜도 7.93, 극단값이 분할마다 고르지 않게 분포).

## 참고
- 소스 코드는 컨테이너 교체로 유실되어 이전 분석 내용을 기준으로 다시 작성했습니다. 테스트 RMSE가 이전 보고값(187.82)과 187.83으로 반올림 수준만 다릅니다.
- `reports/Project1_최종본.pptx`가 사용자가 직접 수정한 최종 PPT이고, `archive/`는 자동 생성한 이전 버전입니다.
