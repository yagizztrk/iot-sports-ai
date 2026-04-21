import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path

# ==========================================================
# 1) SAYFA AYARLARI VE VİZYON
# ==========================================================
st.set_page_config(page_title="IoT & AI Spor Analitiği", page_icon="🏃‍♂️", layout="wide")
plt.style.use('seaborn-v0_8-whitegrid')

st.title("🏃‍♂️ IoT & Yapay Zeka: Profesyonel Performans Monitörü")
st.markdown("---")

# ==========================================================
# 2) VERİ VE MODEL HAZIRLIĞI
# ==========================================================
@st.cache_resource
def veriyi_ve_modeli_yukle():
    csv_yolu = Path(__file__).parent / "sensor_data_mock.csv"
    df = pd.read_csv(csv_yolu)
    df['dakika'] = df['elapsed_s'] / 60
    
    # AI Modelini Eğit
    X = df[['heart_rate_bpm', 'hrv_rmssd_ms', 'ground_contact_time_ms', 'vertical_oscillation_cm', 'ambient_temp_c']]
    y = df['fatigue_score']
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X, y)
    return df, model

df, ai_modeli = veriyi_ve_modeli_yukle()

# ==========================================================
# 3) SOL PANEL (SIDEBAR): CANLI SENSÖR KONTROLÜ
# ==========================================================
st.sidebar.header("🎛️ Canlı Sensör Simülatörü")
st.sidebar.info("Sürgülerle oynayarak Yapay Zeka'nın (AI) anlık tepkisini test edin.")

s_hr = st.sidebar.slider("❤️ Nabız (BPM)", 60, 195, 165)
s_hrv = st.sidebar.slider("🫀 HRV Stresi (ms)", 5, 60, 12)
s_gct = st.sidebar.slider("⏱️ Yer Temas (ms)", 200, 250, 230)
s_vo = st.sidebar.slider("↕️ Dikey Salınım (cm)", 5.0, 10.0, 7.8)
s_temp = st.sidebar.slider("🌡️ Ortam Sıcaklığı (°C)", 15.0, 30.0, 19.5)

# ==========================================================
# 4) ANA PANEL: SEKMELİ ANALİZ YAPISI
# ==========================================================
tab_live, tab_bio, tab_cardio, tab_env = st.tabs([
    "🎯 Canlı Takip & AI", 
    "👟 Biyomekanik Detay", 
    "❤️ Kardiyovasküler Detay", 
    "🌡️ Çevresel Etki"
])

# --- YARDIMCI FONKSİYON: CLAUDE OKUNABİLİRLİK STANDARDI ---
def cizgi_grafik_ciz(ax, kolon, baslik, ylabel, renk):
    ax.axvspan(0, 5, alpha=0.1, color='green')  # Isınma
    ax.axvspan(5, 25, alpha=0.1, color='blue')  # Tempo
    ax.axvspan(25, 30, alpha=0.1, color='red')   # Final
    ax.axvline(5, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(25, color='gray', linestyle='--', alpha=0.5)
    
    ax.plot(df['dakika'], df[kolon], color=renk, alpha=0.2, linewidth=0.5)
    rolling = df[kolon].rolling(30, min_periods=1).mean()
    ax.plot(df['dakika'], rolling, color=renk, linewidth=3)
    
    ax.set_title(baslik, fontweight='bold', fontsize=12)
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 30)

# ----------------------------------------------------------
# TAB 1: CANLI TAKİP VE AI ANTRENÖR
# ----------------------------------------------------------
with tab_live:
    col_kpi, col_ai = st.columns([2, 1])
    
    # AI Tahmini
    anlik_input = pd.DataFrame([[s_hr, s_hrv, s_gct, s_vo, s_temp]], 
                               columns=['heart_rate_bpm', 'hrv_rmssd_ms', 'ground_contact_time_ms', 'vertical_oscillation_cm', 'ambient_temp_c'])
    yorgunluk_skoru = ai_modeli.predict(anlik_input)[0]
    
    with col_kpi:
        st.subheader("📡 Anlık Göstergeler")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Nabız", f"{s_hr} BPM", delta="Normal" if s_hr < 155 else "Yüksek", delta_color="inverse")
        c2.metric("HRV", f"{s_hrv} ms", delta="İyi" if s_hrv > 30 else "Düşük", delta_color="normal")
        c3.metric("Yer Temas", f"{s_gct} ms", delta="Stabil" if s_gct < 225 else "Bozuluyor", delta_color="inverse")
        c4.metric("Sıcaklık", f"{s_temp} °C")
        
        # Trend Grafiği (Senin istediğin o okunaklı grafik)
        fig_trend, ax1 = plt.subplots(figsize=(12, 5))
        ax1.axvspan(0, 5, alpha=0.05, color='green')
        ax1.axvspan(5, 25, alpha=0.05, color='blue')
        ax1.axvspan(25, 30, alpha=0.05, color='red')
        
        y_trend = df['fatigue_score'].rolling(30).mean()
        ax1.plot(df['dakika'], y_trend, color='black', linewidth=3, label='AI Yorgunluk Skoru')
        ax1.set_ylabel('Yorgunluk Skoru (0-100)', fontweight='bold')
        ax1.set_ylim(0, 100)
        
        ax2 = ax1.twinx()
        hr_trend = df['heart_rate_bpm'].rolling(30).mean()
        ax2.plot(df['dakika'], hr_trend, color='#D90429', linewidth=2, linestyle='--', label='Nabız (BPM)')
        ax2.set_ylabel('Nabız (BPM)', color='#D90429', fontweight='bold')
        ax2.grid(False)
        
        fig_trend.legend(loc='upper left', bbox_to_anchor=(0.12, 0.88), frameon=True)
        st.pyplot(fig_trend)

    with col_ai:
        st.subheader("🤖 AI Yorgunluk Analizi")
        if yorgunluk_skoru < 40:
            st.success(f"### %{yorgunluk_skoru:.1f}\n**DURUM: OPTİMAL**\nSporcu formunu koruyor.")
        elif yorgunluk_skoru < 75:
            st.warning(f"### %{yorgunluk_skoru:.1f}\n**DURUM: YORGUNLUK BİRİKİYOR**\nAdım formunda bozulmalar başladı.")
        else:
            st.error(f"### %{yorgunluk_skoru:.1f}\n**DURUM: KRİTİK TÜKENİŞ!**\nSakatlık riski yüksek.")

    # 3 SÜTUNLU AI FEEDBACK PANELİ
    st.markdown("---")
    st.subheader("🧠 AI Antrenör (Pace İyileştirme Geri Bildirimleri)")
    fb1, fb2, fb3 = st.columns(3)
    
    with fb1:
        if s_temp > 22.0:
            st.warning(f"🌡️ **Termal Baskı ({s_temp}°C):** Sıcaklık yüksek. Vücut soğumak için kalbi zorluyor.\n\n**Tavsiye:** Pace düşürün veya serin saatleri tercih edin.")
        else:
            st.success("🌡️ **Termal Baskı:** İdeal hava koşulları. Rekor kırmak için uygun ortam.")
            
    with fb2:
        if s_gct > 225:
            st.error(f"👟 **Biyomekanik Form:** Yer temas süresi ({s_gct}ms) çok yüksek. Ayaklar yerde fazla kalıyor.\n\n**Tavsiye:** Plyometric antrenmanlarla sıçrama gücünü artırın.")
        else:
            st.success("👟 **Biyomekanik Form:** Ayaklarınız yerden jilet gibi kesiliyor. Pace artırmak için formunuz harika.")

    with fb3:
        if s_hrv < 20:
            st.error(f"🫀 **Sinir Sistemi:** HRV ({s_hrv}ms) kritik seviyede. Vücut toparlanamamış.\n\n**Tavsiye:** Bugün yüksek yoğunluklu (pace) antrenmanı yapmayın.")
        else:
            st.info("🫀 **Sinir Sistemi:** Stres seviyesi düşük. Vücut yeni rekorlar ve interval antrenmanları için hazır.")

# ----------------------------------------------------------
# DİĞER SEKMELER (DETAYLI ANALİZLER)
# ----------------------------------------------------------
with tab_bio:
    st.subheader("👟 MPU6050 Biyomekanik Detayları")
    fig_bio, axes_bio = plt.subplots(2, 1, figsize=(12, 8))
    cizgi_grafik_ciz(axes_bio[0], 'cadence_spm', "Kadans (Adım/Dk)", "SPM", "#0077B6")
    cizgi_grafik_ciz(axes_bio[1], 'ground_contact_time_ms', "Yer Temas Süresi (ms)", "ms", "#D90429")
    plt.tight_layout()
    st.pyplot(fig_bio)

with tab_cardio:
    st.subheader("❤️ MAX30102 Kardiyovasküler Röntgen")
    fig_card, axes_card = plt.subplots(2, 1, figsize=(12, 8))
    cizgi_grafik_ciz(axes_card[0], 'heart_rate_bpm', "Kardiyak Drift (Nabız)", "BPM", "#9B2226")
    cizgi_grafik_ciz(axes_card[1], 'hrv_rmssd_ms', "HRV (Stres Metresi)", "ms", "#1B4332")
    plt.tight_layout()
    st.pyplot(fig_card)

with tab_env:
    st.subheader("🌡️ DS18B20 Çevresel Analiz")
    fig_env, axes_env = plt.subplots(2, 1, figsize=(12, 8))
    cizgi_grafik_ciz(axes_env[0], 'ambient_temp_c', "Ortam Sıcaklığı (°C)", "°C", "#FB8500")
    cizgi_grafik_ciz(axes_env[1], 'heart_rate_bpm', "Sıcaklık/Nabız Korelasyonu", "BPM", "#D90429")
    plt.tight_layout()
    st.pyplot(fig_env)