import streamlit as st
import joblib
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# تنظیمات صفحه (عریض و عنوان‌دار)
st.set_page_config(
    page_title="Predictive Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# بارگذاری مدل
@st.cache_resource
def load_models():
    model = joblib.load('model/predictive_maintenance_model.pkl')
    scaler = joblib.load('model/scaler.pkl')
    return model, scaler


try:
    model, scaler = load_models()
except Exception as e:
    st.error("خطا در بارگذاری مدل. لطفاً مطمئن شوید پوشه model وجود دارد.")

# ==========================================
# منوی کناری (Sidebar) - پنل کنترل سنسورها
# ==========================================
st.sidebar.markdown("### 🎛️ CONTROL PANEL")
st.sidebar.markdown("تنظیم پارامترهای دستگاه")

machine_type = st.sidebar.selectbox("Machine Type", ["L (Light)", "M (Medium)", "H (Heavy)"])
air_temp = st.sidebar.slider("Air Temp [K]", 290.0, 310.0, 298.1)
process_temp = st.sidebar.slider("Process Temp [K]", 300.0, 320.0, 308.6)
rotational_speed = st.sidebar.slider("Rotational Speed [rpm]", 1100.0, 2900.0, 1551.0)
torque = st.sidebar.slider("Torque [Nm]", 10.0, 80.0, 42.8)
tool_wear = st.sidebar.slider("Tool Wear [min]", 0.0, 260.0, 0.0)

# ==========================================
# پردازش داده‌ها در پس‌زمینه
# ==========================================
type_L = 1 if machine_type.startswith("L") else 0
type_M = 1 if machine_type.startswith("M") else 0

power = rotational_speed * torque
power_wear = power * tool_wear
temp_diff = process_temp - air_temp
temp_power = temp_diff / (power + 1e-5)

features = np.array([[
    air_temp, process_temp, rotational_speed,
    torque, tool_wear, power, power_wear,
    temp_diff, temp_power, type_L, type_M
]])

features_scaled = scaler.transform(features)
prediction = int(model.predict(features_scaled)[0])

# ==========================================
# رابط کاربری اصلی داشبورد (Main Dashboard)
# ==========================================
st.markdown("## 📊 SYSTEM MONITORING & AI DIAGNOSTICS")
st.markdown("---")

# ۱. ردیف اول: کارت‌های شاخص (KPIs)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rotational Speed", f"{rotational_speed} RPM", "Optimal" if rotational_speed < 2000 else "High Load",
            delta_color="inverse")
col2.metric("Torque Status", f"{torque} Nm", "Normal")
col3.metric("System Temp Diff", f"{temp_diff:.1f} K", "Cooling OK" if temp_diff < 15 else "Overheating Alert!",
            delta_color="inverse")
col4.metric("Tool Wear Level", f"{tool_wear} Min", f"{int((tool_wear / 250) * 100)}% Used", delta_color="off")

st.markdown("<br>", unsafe_allow_html=True)

# ۲. ردیف دوم: نمودار عقربه‌ای (سلامت دستگاه) و پنل هشدار
col_chart, col_status = st.columns([1, 1])

# شبیه‌سازی یک امتیاز سلامت برای جذابیت بصری نمودار
health_score = 98 if prediction == 0 else np.random.randint(12, 35)
gauge_color = "#00ff7f" if prediction == 0 else "#ff003c"  # سبز نئونی یا قرمز خطری

with col_chart:
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=health_score,
        title={'text': "OVERALL HEALTH SCORE (%)", 'font': {'size': 20}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': gauge_color},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 40], 'color': "rgba(255, 0, 60, 0.2)"},
                {'range': [40, 80], 'color': "rgba(255, 165, 0, 0.2)"},
                {'range': [80, 100], 'color': "rgba(0, 255, 127, 0.2)"}],
        }
    ))
    fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)",
                            font={'color': "white"})
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_status:
    st.markdown("### 🤖 AI Prediction Result")
    classes = {
        0: "✅ System is running smoothly (No Failure)",
        1: "⚠️ Tool Wear Failure (TWF) Detected",
        2: "🔥 Heat Dissipation Failure (HDF) Detected",
        3: "⚡ Power Failure (PWF) Detected",
        4: "💥 Overstrain Failure (OSF) Detected"
    }

    if prediction == 0:
        st.success(classes[prediction], icon="🟢")
        st.info("تمام پارامترها در محدوده مجاز قرار دارند. ریسک خرابی تجهیزات در ۲۴ ساعت آینده نزدیک به صفر است.")
    else:
        st.error(classes[prediction], icon="🚨")
        st.warning("هشدار سیستم: توقف خط تولید پیشنهاد می‌شود. پارامترهای وارد شده نشان‌دهنده الگوی خرابی قطعی است.")

# ۳. ردیف سوم: نمودار میله‌ای ویژگی‌های استخراج شده
st.markdown("---")
st.markdown("#### 📈 Engineered Features Analytics")

# ایجاد یک دیتافریم کوچک برای نمایش نمودار
df_features = pd.DataFrame({
    "Feature": ["Calculated Power", "Temp Difference", "Power-Wear Index", "Thermal Load Index"],
    "Value": [power, temp_diff, power_wear / 1000, temp_power * 10000]  # مقیاس‌دهی حدودی برای نمایش بهتر در یک نمودار
})

fig_bar = px.bar(
    df_features,
    x="Value",
    y="Feature",
    orientation='h',
    color="Value",
    color_continuous_scale="Viridis",
    title="Real-time Calculated Parameters"
)
fig_bar.update_layout(height=250, margin=dict(l=0, r=0, t=30, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font={'color': "white"})
st.plotly_chart(fig_bar, use_container_width=True)
