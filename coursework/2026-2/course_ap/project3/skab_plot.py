"""
그래프 공통 설정
  - 운영체제에 설치된 한글 폰트를 하나만 골라 사용한다.
    (없는 폰트를 후보로 나열하면 matplotlib이 'findfont: ... not found' 경고를 출력하기 때문)
  - 그래프에 표시할 한글 이름(모델·센서)을 한곳에서 관리한다.
    코드와 CSV 안에서는 짧은 영문 키(GMM, LSTM-AE, Thermocouple …)를 그대로 쓰고,
    그래프에 그릴 때만 아래 표로 한글 이름으로 바꾼다.
"""
import logging

from matplotlib import font_manager, rcParams

KOREAN_FONTS = ["Malgun Gothic",      # Windows
                "AppleGothic",        # macOS
                "NanumGothic",        # 나눔고딕 설치 시
                "Noto Sans CJK KR"]   # Linux

# 모델 표시 이름
MODEL_KO = {"GMM": "가우시안 혼합 모델", "LSTM-AE": "LSTM 오토인코더"}
MODEL_SHORT = {"GMM": "가우시안", "LSTM-AE": "LSTM"}   # 좁은 눈금 라벨용

# 센서 표시 이름 (SKAB 데이터 설명 기준)
SENSOR_KO = {
    "Accelerometer1RMS": "진동 1",
    "Accelerometer2RMS": "진동 2",
    "Current": "모터 전류",
    "Pressure": "압력",
    "Temperature": "모터 온도",
    "Thermocouple": "순환수 온도",
    "Voltage": "전압",
    "Volume Flow RateRMS": "유량",
}


def set_korean_font():
    """설치된 한글 폰트 중 첫 번째를 기본 폰트로 지정하고, 그 이름을 반환한다."""
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # 폰트 탐색 경고 숨김
    installed = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in KOREAN_FONTS if name in installed), None)
    if chosen:
        rcParams["font.family"] = chosen
    else:
        print("[경고] 한글 폰트를 찾지 못했습니다. 그래프의 한글이 깨질 수 있습니다.")
    rcParams["axes.unicode_minus"] = False   # 한글 폰트에서 마이너스(−) 기호 깨짐 방지
    return chosen
