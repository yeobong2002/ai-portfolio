# 🎓 AI Graduate Portfolio

충북대학교 대학원 산업인공지능학과 여인봉의 프로젝트·과제 저장소입니다.

---

## 🗂 프로젝트 목록

### 2026-2학기

| 프로젝트 | 내용 | 주요 결과 | 기술 스택 |
|---|---|---|---|
| [유압 설비 밸브 이상탐지](./coursework/2026-2/course_mkai/finalProject) | 주파수 마스킹 자기지도학습으로 밸브 이상 탐지 (UCI Hydraulic Systems) | 시험 AUROC 0.856, 오경보율 17.8% | PyTorch, Scikit-learn |
| [TEP 화학공정 이상탐지](./coursework/2026-2/course_ap/project4) | 정상 데이터만 학습한 Transformer 오토인코더로 21종 결함 탐지 | 오경보율 26.3% → 0.1%, F1 0.901 | PyTorch, Scikit-learn |
| [SKAB 펌프 이상탐지](./coursework/2026-2/course_ap/project3) | 가우시안 혼합 모델과 LSTM 오토인코더 비교 | 가우시안 혼합 모델 ROC-AUC 0.789 → 0.848 | PyTorch, Scikit-learn |
| [ETT 오일 온도 예측](./coursework/2026-2/course_ap/project2) | 변압기 오일 온도 24시간 예측에서 RNN·LSTM·GRU 비교 | GRU MAE 1.319°C (Naive 대비 8.6% 개선) | PyTorch, Pandas |
| [산업단지 입주업체 수 예측](./coursework/2026-2/course_ap/project1) | 공공데이터 회귀, 의사결정나무와 KNN 비교 | KNN 검증 RMSE 302.78 (기준선 327.24) | Scikit-learn, Pandas |

### 2026-1학기

| 프로젝트 | 내용 | 기술 스택 |
|---|---|---|
| [실시간 이상행동 탐지](./coursework/2026-1/Anomaly-Detection) | Optical Flow와 배경 차분으로 이상 움직임 탐지, UCSD Ped2로 평가 | OpenCV, NumPy |
| [아기 모니터링 시스템](./coursework/2026-1/Baby-Monitoring-System) | 홈캠 영상의 침대 구역 움직임 감지, 얼굴 구역 가림 처리 | OpenCV, Pillow |
| [미세먼지 농도 예측](./coursework/2026-1/Fine-Dust-Prediction) | 에어코리아 PM2.5·PM10 예측, 선형 회귀·Ridge·Lasso·Random Forest 비교 | Scikit-learn, Pandas |

---

## 📚 과제 목록

### 컴퓨터비전 (2026-1)

| # | 과제 | 핵심 내용 |
|---|---|---|
| 01 | [Harris Corner Detection](./coursework/2026-1/course_cv/01_Harris-Corner-Detection) | Harris·FAST 코너 검출 |
| 02 | [SIFT Feature Matching](./coursework/2026-1/course_cv/02_SIFT-Feature-Matching) | 원본과 회전 영상의 SIFT 특징점 검출 |
| 03 | [Optical Flow](./coursework/2026-1/course_cv/03_Optical-folw) | Lucas-Kanade 움직임 추적 |

### 제조AI실제 (2026-2)

| 주차 | 실습 | 핵심 내용 |
|---|---|---|
| 2주차 | [특징과 제약 조건](./coursework/2026-2/course_mkai/week02) | 클래스 분리성, 데이터·모델·작업 제약 |
| 3주차 | [신경망 기초](./coursework/2026-2/course_mkai/week03) | 선형 회귀, 로지스틱 회귀, MNIST 분류 |
| 4주차 | [지도학습](./coursework/2026-2/course_mkai/week04) | 출력층·손실 함수, 기울기 소실, 과적합, 클래스 불균형 |
| 5주차 | [생성 모델](./coursework/2026-2/course_mkai/week05) | Autoencoder, VAE, GAN, Diffusion |
| 7주차 | [CNN](./coursework/2026-2/course_mkai/week07) | LeNet-5, VGG16, InceptionV3, ResNet50, 전이학습 |
| 11주차 | [Anomalib](./coursework/2026-2/course_mkai/week11) | PatchCore, MVTec AD |

---

## 🛠 기술 스택

### 대학원 연구
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)

### 실무 개발
![Java](https://img.shields.io/badge/Java-007396?style=flat&logo=java&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?style=flat&logo=react&logoColor=white)
![eGovFramework](https://img.shields.io/badge/eGovFramework-003087?style=flat)

---

## 📁 저장소 구조

```
ai-portfolio/
└── coursework/
    ├── 2026-1/
    │   ├── Anomaly-Detection/         실시간 이상행동 탐지
    │   ├── Baby-Monitoring-System/    아기 모니터링 시스템
    │   ├── Fine-Dust-Prediction/      미세먼지 농도 예측
    │   └── course_cv/                 컴퓨터비전 과제 01~03
    └── 2026-2/
        ├── course_ap/                 어프렌티스 프로젝트
        │   ├── project1/              산업단지 입주업체 수 예측
        │   ├── project2/              ETT 오일 온도 예측
        │   ├── project3/              SKAB 펌프 이상탐지
        │   └── project4/              TEP 화학공정 이상탐지
        └── course_mkai/               제조AI실제
            ├── week02/ ~ week11/      주차별 실습
            └── finalProject/          유압 설비 밸브 이상탐지
```

---

## 📬 Contact

[![GitHub](https://img.shields.io/badge/GitHub-yeobong2002-181717?style=flat&logo=github)](https://github.com/yeobong2002)
