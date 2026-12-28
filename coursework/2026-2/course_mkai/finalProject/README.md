# 유압 설비 밸브 이상탐지

제조AI실제 기말 프로젝트

주파수 영역 자기지도학습으로 유압 설비의 밸브 이상을 탐지합니다. 입력 구성 8개와 학습 방법 3개를 시드 3개로 비교하고, 검증 데이터로 고른 구성을 시험 데이터로 평가합니다.

| 방법 | 내용 |
|---|---|
| M1 | 마스킹 없는 오토인코더 |
| M2 | 모든 센서의 같은 주파수 위치를 마스킹 |
| M3 | 센서마다 다른 확률로 마스킹 (강한 주파수는 덜, 약한 주파수는 더) |

## 결과

선정 구성은 `10Hz_w10s_S14` · M3 · `q0.95_ema3_single`입니다. PC 실행값은 `results/summary.txt`에 있는 값입니다.

| 항목 | PC 실행 | 발표자료 (클라우드 CPU) |
|---|---|---|
| 검증 AUROC / 오경보율 | 0.9600 / 3.33% | 0.9601 / 3.33% |
| 검증 탐지율 (밸브 90·80·73%) | 52.78 / 75.74 / 98.15% | 52.78 / 75.74 / 98.15% |
| 시험 AUROC | 0.8564 ± 0.0731 | 0.8564 ± 0.0730 |
| 시험 오경보율 | 17.78 ± 2.55% | 17.78 ± 2.55% |
| 시험 탐지율 (밸브 90·80·73%) | 52.59 / 73.89 / 98.89% | 52.59 / 73.89 / 99.07% |
| 시험 AUROC (M1 / M2 / M3) | 0.8554 / 0.8557 / 0.8564 | 0.8554 / 0.8566 / 0.8564 |

- 시험 데이터에서 세 방법의 AUROC 차이는 시드 편차보다 작습니다.
- 오경보율은 검증 3.33%에서 시험 17.78%로 올라갑니다.

## 데이터 준비

1. [UCI Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)에서 zip을 받습니다.
2. 압축을 풀어 아래 18개 파일을 `data/raw/`에 넣습니다.
   - `PS1.txt` ~ `PS6.txt`, `EPS1.txt`, `FS1.txt`, `FS2.txt`, `TS1.txt` ~ `TS4.txt`
   - `VS1.txt`, `CE.txt`, `CP.txt`, `SE.txt`, `profile.txt`

## 실행 방법

Windows PowerShell 기준입니다.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install numpy pandas scikit-learn
pip install torch --index-url https://download.pytorch.org/whl/cpu

python 01_prepare_data.py
python 02_train.py
python 03_evaluate.py
```

- 분할이 **학습 159 / 보정 60 / 검증 630 / 시험 600** 으로 나오면 발표자료와 같은 분할입니다.
- 72회 학습에 CPU로 36.7분이 걸렸습니다. PC 사양에 따라 달라집니다.
- 동작만 확인하려면 `python 02_train.py --quick`을 실행합니다 (9회 학습).
- GPU를 쓰려면 `python 02_train.py --device cuda`를 실행합니다.
- CPU 종류, torch 버전, 스레드 수에 따라 수치가 조금 달라질 수 있습니다. 특히 M3는 시드에 따른 변동이 큽니다.

## 설정

`common.py` 상단에서 바꿉니다.

| 변수 | 의미 | 기본값 |
|---|---|---|
| `EPOCHS` | 학습 반복 횟수 | 30 |
| `MASK_RATIO` | 평균 마스킹 비율 | 0.3 |
| `LAMBDA` | 마스킹 전후 특징을 같게 만드는 손실의 비중 | 0.5 |
| `SEEDS` | 반복 실험 시드 | [0, 1, 2] |

## 폴더 구조

```
finalProject/
├── README.md
├── common.py              센서 정의, 전처리, 모델, 운영 규칙 평가
├── 01_prepare_data.py     원본 txt → data/hyd.npz, data/split.csv
├── 02_train.py            입력 8 × 방법 3 × 시드 3 = 72회 학습
├── 03_evaluate.py         운영안 12개 비교, 구성 선정, 시험 평가
├── data/raw/              UCI 원본 파일 (저장소에 없음, 직접 준비)
└── results/               점수, 비교표, summary.txt, run_info.json
```
