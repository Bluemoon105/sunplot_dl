import pandas as pd
import numpy as np
import streamlit as st
import requests, json
from tensorflow.keras.models import load_model
import joblib
from pathlib import Path
import matplotlib.pyplot as plt

# ------------------------------------------------------
# 기본 설정
# ------------------------------------------------------
st.set_page_config(page_title="태양 흑점 실시간 예측 (7일)", layout="wide")
st.title("🌞 실시간 태양 흑점 예측 대시보드 (GRU + NOAA 7일 데이터)")
st.caption("NOAA 7일 실시간 데이터 기반 GRU 예측 및 Feature 분석")

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

MODEL_PATH = Path("models/gru_model.keras")
SCALER_X_PATH = Path("models/scaler_x.keras")
SCALER_Y_PATH = Path("models/scaler_y.keras")
DATA_PATH = Path("dataset/OMNI2_H0_MRG1HR_3569831.csv")

assert MODEL_PATH.exists(), f"❌ 모델이 없습니다: {MODEL_PATH}"
assert SCALER_X_PATH.exists(), f"❌ scaler_x 누락: {SCALER_X_PATH}"
assert SCALER_Y_PATH.exists(), f"❌ scaler_y 누락: {SCALER_Y_PATH}"

# ======================================================
# NOAA JSON 파서 (문자열→숫자 변환 포함)
# ======================================================
def parse_noaa_json(url: str) -> pd.DataFrame:
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = json.loads(r.text)
        if len(data) < 2:
            print(f"⚠️ NOAA 데이터 비어 있음: {url}")
            return pd.DataFrame()
        header = data[0]
        rows = data[1:]
        df = pd.DataFrame(rows, columns=header)

        # 🔹 문자열 → 숫자 변환
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="ignore")
        return df
    except Exception as e:
        print(f"NOAA 파싱 실패 ({url}): {e}")
        return pd.DataFrame()

# ======================================================
# NOAA 7일 실시간 데이터 로드
# ======================================================
@st.cache_data(ttl=900)
def load_noaa_data():
    base = "https://services.swpc.noaa.gov/products/solar-wind"
    mag = parse_noaa_json(f"{base}/mag-7-day.json")
    plasma = parse_noaa_json(f"{base}/plasma-7-day.json")

    if not mag.empty and not plasma.empty:
        mag["time_tag"] = pd.to_datetime(mag["time_tag"], utc=True, errors="coerce")
        plasma["time_tag"] = pd.to_datetime(plasma["time_tag"], utc=True, errors="coerce")

        df = pd.merge_asof(
            mag.sort_values("time_tag"),
            plasma.sort_values("time_tag"),
            on="time_tag",
            direction="nearest",
            tolerance=pd.Timedelta("5min")
        ).set_index("time_tag")

        def safe_col(df, names):
            for n in names:
                if n in df.columns:
                    return pd.to_numeric(df[n], errors="coerce")
            return np.nan

        df["Bz_GSM"] = safe_col(df, ["bz_gsm", "bz"])
        df["V_kms"] = safe_col(df, ["speed", "flow_speed"])
        df["Density_cc"] = safe_col(df, ["density", "proton_density"])
        df["Temp_K"] = safe_col(df, ["temperature", "proton_temperature"])
        df["Pressure_nPa"] = 1.67e-6 * df["Density_cc"] * (df["V_kms"] ** 2)
        df["F10_7"], df["Kp10"], df["Dst_nT"] = 140, 20, 0

        df = df[["Bz_GSM","V_kms","Density_cc",
                 "Pressure_nPa","Temp_K","F10_7","Kp10","Dst_nT"]].dropna()
        return df

    st.error("❌ NOAA 7일 데이터 로드 실패. 확인 필요.")
    return pd.DataFrame()

# ======================================================
# NOAA 흑점 관측
# ======================================================
@st.cache_data(ttl=900)
def load_sunspot_observation():
    try:
        url = "https://services.swpc.noaa.gov/json/sunspot_report.json"
        data = requests.get(url, timeout=10).json()
        df = pd.DataFrame(data)
        df["Obsdate"] = pd.to_datetime(df["Obsdate"], errors="coerce")
        df = df.groupby("Obsdate")["Numspot"].sum().to_frame()
        return df.tail(7)
    except Exception:
        return pd.DataFrame(columns=["Numspot"])

# ======================================================
# 모델 및 스케일러 로드
# ======================================================
model = load_model(MODEL_PATH)
scaler_x = joblib.load(SCALER_X_PATH)
scaler_y = joblib.load(SCALER_Y_PATH)
SEQ_LEN = 60

FEATURES = ["Bz_GSM","V_kms","Density_cc",
            "Pressure_nPa","Temp_K","F10_7","Kp10","Dst_nT"]

# ======================================================
# Streamlit 탭 구성
# ======================================================
tab1, tab2 = st.tabs(["⚡ 실시간 예측 (7일 데이터)", "📘 Feature 설명 및 예측 그래프"])

# ======================================================
# 탭 1️⃣ — 실시간 예측
# ======================================================
with tab1:
    st.subheader("⚡ NOAA 최근 7일 실시간 데이터 기반 GRU 예측")

    with st.spinner("NOAA 7일 데이터 로드 중..."):
        df = load_noaa_data()
        sunspot_obs = load_sunspot_observation()

    if df.empty:
        st.error("❌ NOAA 데이터 비어 있음. 확인 필요.")
        st.stop()

    # 입력 데이터 스케일링 및 예측
    data_scaled = scaler_x.transform(df.values.astype(np.float32))
    recent_seq = np.expand_dims(data_scaled[-SEQ_LEN:], axis=0)
    future_pred = model.predict(recent_seq)
    pred_value = float(max(scaler_y.inverse_transform(future_pred)[0][0], 0))

    # 시각화
    st.subheader("🌌 최근 7일간 NOAA 태양풍 변수 변화")
    st.line_chart(df[["Bz_GSM", "V_kms", "Density_cc"]])

    st.subheader("🎯 GRU 모델 예측 결과")
    st.metric("예측된 다음날 태양 흑점 수", f"{pred_value:.2f}")

    if not sunspot_obs.empty:
        st.subheader("🔭 실제 NOAA 흑점 관측")
        st.line_chart(sunspot_obs["Numspot"])
        st.write(f"최근 관측일({sunspot_obs.index[-1].date()}) 흑점 수: {int(sunspot_obs.iloc[-1]['Numspot'])}")

# ======================================================
# 탭 2️⃣ — Feature 설명 및 모델 테스트 시각화
# ======================================================
with tab2:
    st.header("👀 Feature 설명 및 GRU 예측 시각화")
    st.markdown("""
    **주요 Feature 설명**
    - **Bz_GSM**: 태양풍 자기장의 남북 성분 (지자기 폭풍 핵심 변수)  
    - **V_kms**: 태양풍 속도 (Km/s)  
    - **Density_cc**: 플라즈마 밀도 (cm⁻³)  
    - **Pressure_nPa**: 태양풍 동압력 (nPa)  
    - **Temp_K**: 태양풍 온도 (K)  
    - **F10_7**: 10.7cm 파장 라디오 플럭스  
    - **Kp10**: 지자기 교란 지수  
    - **Dst_nT**: 지자기 폭풍 지수
    """)

    try:
        hist = pd.read_csv(DATA_PATH, engine="python", comment="#")
        hist = hist.rename(columns={
            "TIME_AT_CENTER_OF_HOUR_yyyy-mm-ddThh:mm:ss.sssZ": "time",
            "1AU_IP_BZ__GSM_nT": "Bz_GSM",
            "1AU_IP_PLASMA_TEMP_Deg_K": "Temp_K",
            "1AU_IP_N_(ION)_Per_cc": "Density_cc",
            "1AU_IP_PLASMA_SPEED_Km/s": "V_kms",
            "1AU_IP_FLOW_PRESSURE_nPa": "Pressure_nPa",
            "DAILY_F10.7_": "F10_7",
            "3-H_KP*10_": "Kp10",
            "1-H_DST_nT": "Dst_nT",
            "DAILY_SUNSPOT_NO_": "Sunspot",
        })
        hist["time"] = pd.to_datetime(hist["time"], utc=True, errors="coerce")
        hist = hist.dropna(subset=["time"]).set_index("time").resample("1D").mean().interpolate("time")
        X_raw, y_raw = hist[FEATURES].values.astype(np.float32), hist[["Sunspot"]].values.astype(np.float32)
        X_scaled, y_scaled = scaler_x.transform(X_raw), scaler_y.transform(y_raw)

        def make_sequences(X, y, seq_len=60):
            Xs, ys = [], []
            for i in range(len(X) - seq_len):
                Xs.append(X[i:i+seq_len])
                ys.append(y[i+seq_len])
            return np.array(Xs), np.array(ys)

        X_seq, y_seq = make_sequences(X_scaled, y_scaled)
        X_test, y_test = X_seq[-1000:], y_seq[-1000:]
        y_pred = model.predict(X_test)
        y_test_inv, y_pred_inv = scaler_y.inverse_transform(y_test), scaler_y.inverse_transform(y_pred)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(y_test_inv[-400:], label="Actual Sunspot", color="skyblue")
        ax.plot(y_pred_inv[-400:], label="Predicted (GRU)", color="orange")
        ax.set_title("GRU 모델 예측 vs 실제 태양 흑점 수")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)
    except Exception as e:
        st.warning(f"그래프 표시 실패: {e}")

st.divider()
st.markdown("© 2025 Solar Activity Prediction — GRU + NOAA 7-Day 모델")
