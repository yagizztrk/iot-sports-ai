"""
============================================================
  IoT SPOR ANALİTİĞİ - CANLI İŞ ZEKASI (BI) DASHBOARD'U
============================================================
Bu arayüz, arka planda eğitilen Yapay Zeka modelini 
gerçek zamanlı sensör verileriyle buluşturur.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path

# ==========================================================
# 1) SAYFA VİZYONU VE TASARIMI
# ==========================================================
st.set_page_config(page_title="Giyilebilir IoT Analitiği", page_icon="🏃‍♂️", layout="wide")

st.title("🏃‍♂️ IoT & Yapay Zeka: Gerçek Zamanlı Performans Monitörü")
st.markdown("---")

# ==========================================================
# 2) VERİ YÜKLEME VE YAPAY ZEKA EĞİTİMİ (Arka Plan)
# ==========================================================
@st.cache_resource # Modeli her saniye baştan eğitmemek için hafızaya alır
def modeli_hazirla():
    csv_yolu = Path(__file__).parent / "sensor_data_mock.csv"
    df = pd.read_csv(csv_yolu)
    
    # AI için Sensör Girdileri
    X = df[['heart_rate_bpm', 'hrv_rmssd_ms', 'ground_contact_time_ms', 'vertical_oscillation_cm', 'ambient_temp_c']]
    y = df['fatigue_score']
    
    # Modeli Eğit
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X, y)
    return model, df

ai_modeli, gecmis_veri = modeli_hazirla()

# ==========================================================
# 3) SOL PANEL: CANLI SENSÖR SİMÜLATÖRÜ (Hoca için Şov Kısmı)
# ==========================================================
st.sidebar.header("🎛️ Canlı Sensör Kontrolü")
st.sidebar.markdown("Anlık sensör verilerini değiştirerek **Yapay Zekanın** tepkisini canlı test edin:")

# Sürgüler (Değerler ortalama bir insanın 20. dakikadaki eforuna göre başlatıldı)
anlik_nabiz = st.sidebar.slider("❤️ Nabız [MAX30102]", 60, 195, 165)
anlik_hrv = st.sidebar.slider("🫀 HRV Stresi [MAX30102]", 5, 60, 12)
anlik_gct = st.sidebar.slider("⏱️ Yer Temas (ms) [MPU6050]", 200, 250, 230)
anlik_vo = st.sidebar.slider("↕️ Dikey Salınım (cm) [MPU6050]", 5.0, 10.0, 7.8)
anlik_sicaklik = st.sidebar.slider("🌡️ Ortam Sıcaklığı (°C) [DS18B20]", 15.0, 30.0, 19.5)

# ==========================================================
# 4) YAPAY ZEKA CANLI TAHMİNİ
# ==========================================================
# Sürgülerden gelen veriyi modele uygun formata sokuyoruz
anlik_durum = pd.DataFrame([[anlik_nabiz, anlik_hrv, anlik_gct, anlik_vo, anlik_sicaklik]], 
                           columns=['heart_rate_bpm', 'hrv_rmssd_ms', 'ground_contact_time_ms', 'vertical_oscillation_cm', 'ambient_temp_c'])

# Model geleceği tahmin ediyor
anlik_yorgunluk = ai_modeli.predict(anlik_durum)[0]

# ==========================================================
# 5) ANA EKRAN: GÖSTERGELER (KPI - Key Performance Indicators)
# ==========================================================
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📡 Anlık Sensör Akışı")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kardiyo Yükü", f"{anlik_nabiz} BPM", delta="Normal" if anlik_nabiz < 150 else "Yüksek Efor", delta_color="inverse")
    c2.metric("Sinirsel Stres (HRV)", f"{anlik_hrv} ms", delta="İyi" if anlik_hrv > 30 else "Kritik Düşüş", delta_color="normal")
    c3.metric("Biyomekanik Form", f"{anlik_gct} ms", delta="Stabil" if anlik_gct < 220 else "Form Bozuluyor", delta_color="inverse")
    c4.metric("Termal Baskı", f"{anlik_sicaklik} °C")

with col2:
    st.subheader("🤖 AI Yorgunluk Analizi")
    if anlik_yorgunluk < 40:
        st.success(f"### %{anlik_yorgunluk:.1f}\n**DURUM: OPTİMAL**\nSporcu formunu koruyor.")
    elif anlik_yorgunluk < 75:
        st.warning(f"### %{anlik_yorgunluk:.1f}\n**DURUM: YORGUNLUK BİRİKİYOR**\nAdım formunda ve nabızda bozulmalar başladı.")
    else:
        st.error(f"### %{anlik_yorgunluk:.1f}\n**DURUM: KRİTİK TÜKENİŞ!**\nSakatlık riski yüksek. Antrenmanı sonlandırın.")

st.markdown("---")

# ==========================================================
# 6) ALT EKRAN: GEÇMİŞ VERİ TRENDLERİ (BI Okunabilirliği)
# ==========================================================
st.subheader("📈 30 Dakikalık Antrenman Trendi (Sensör Füzyonu)")

# Matplotlib ile jilet gibi BI standartlarında grafik çizimi
fig, ax1 = plt.subplots(figsize=(12, 4))
plt.style.use('seaborn-v0_8-whitegrid')

# Arka plan faz renkleri (Isınma, Tempo, Final)
ax1.axvspan(0, 5, alpha=0.1, color='green')
ax1.axvspan(5, 25, alpha=0.1, color='blue')
ax1.axvspan(25, 30, alpha=0.1, color='red')
ax1.axvline(5, color='gray', linestyle='--', alpha=0.5)
ax1.axvline(25, color='gray', linestyle='--', alpha=0.5)

gecmis_veri['dakika'] = gecmis_veri['elapsed_s'] / 60

# 1. Y Ekseni: Yorgunluk (Kalın Siyah)
yorgunluk_trend = gecmis_veri['fatigue_score'].rolling(30, min_periods=1).mean()
ax1.plot(gecmis_veri['dakika'], yorgunluk_trend, color='black', linewidth=3, label='Yorgunluk Skoru (AI)')
ax1.set_xlabel('Koşu Süresi (Dakika)', fontweight='bold')
ax1.set_ylabel('Yorgunluk Skoru', color='black', fontweight='bold')
ax1.set_ylim(0, 100)
ax1.set_xlim(0, 30)

# 2. Y Ekseni: Nabız (Kalın Kırmızı) - Çift Eksen (Twinx)
# Nabız ve Yorgunluk birbirini ezmesin diye nabzı sağdaki eksene alıyoruz
ax2 = ax1.twinx()
nabiz_trend = gecmis_veri['heart_rate_bpm'].rolling(30, min_periods=1).mean()
ax2.plot(gecmis_veri['dakika'], nabiz_trend, color='#D90429', linewidth=2.5, linestyle='--', label='Nabız (BPM)')
ax2.set_ylabel('Nabız (BPM)', color='#D90429', fontweight='bold')
ax2.grid(False) # İkinci ızgara çizgilerini kapatıp karmaşayı önlüyoruz

# Başlık ve Okunabilir Bilgi Kutusu
fig.legend(loc='upper left', bbox_to_anchor=(0.12, 0.88), frameon=True, facecolor='white', edgecolor='gray')
plt.title("Zaman Çizelgesinde Yorgunluk ve Nabız İlişkisi (30sn Trend)", fontweight='bold', pad=15)

# Çizdiğimiz efsanevi grafiği Streamlit arayüzüne bas
st.pyplot(fig)

# ==========================================================
# 7) AI ANTRENÖR: VERİYE DAYALI GERİ BİLDİRİM VE TAVSİYELER
# ==========================================================
st.markdown("---")
st.subheader("🧠 AI Antrenör (Pace İyileştirme ve Optimizasyon)")
st.markdown("Sensör verilerinizden elde edilen anlık biyomekanik ve çevresel içgörüler:")

# 3 Sütunlu geri bildirim kartları
fb1, fb2, fb3 = st.columns(3)

# 1. Çevresel Stres Geri Bildirimi (DS18B20)
with fb1:
    if anlik_sicaklik > 22.0:
        st.warning("**🌡️ Termal Baskı (DS18B20):** Hava sıcaklığı yüksek. Vücut kendini soğutmak için deriye fazladan kan pompalıyor, bu da kaslara giden oksijeni azaltarak nabzı fırlatıyor.\n\n**🏃‍♂️ Pace Tavsiyesi:** Bu hava şartlarında hız (pace) zorlamak kalbi tüketir. Daha iyi dereceler için antrenmanları sabah erken veya akşam serinliğine kaydırmalısınız.")
    else:
        st.success("**🌡️ Termal Baskı (DS18B20):** Hava sıcaklığı optimal seviyede (Termal stres düşük). Vücudun soğuma maliyeti minimumda. Hızlanmak (Pace artırmak) ve rekor kırmak için en uygun hava koşullarındasınız.")

# 2. Biyomekanik Form Geri Bildirimi (MPU6050)
with fb2:
    if anlik_gct > 225:
        st.error("**👟 Biyomekanik (MPU6050):** Yer Temas Süresi (GCT) çok yüksek! Ayaklarınız yerde fazla kalıyor, esneklik enerjisi toprağa sızıyor ve pace'iniz düşüyor.\n\n**🏃‍♂️ Pace Tavsiyesi:** Hızlanmak için ayakları yerden çabuk kesmelisiniz. Antrenman programınıza 'Plyometric' (sıçrama) hareketleri ve yüksek kadans (hızlı adım) matkapları ekleyin.")
    else:
        st.success("**👟 Biyomekanik (MPU6050):** Yer temas süreniz jilet gibi! Aşil tendonunun yaylanma enerjisini (Elastic Recoil) harika kullanıyorsunuz. Bu biyomekanik form, yüksek pace (hız) için kusursuzdur.")

# 3. Kardiyovasküler Durum (MAX30102)
with fb3:
    if anlik_hrv < 20:
        st.error("**🫀 Sinir Sistemi (MAX30102):** HRV (Kalp Hızı Değişkenliği) çok düşük. Otonom sinir sisteminiz yoğun stres altında ve vücut tam toparlanamamış.\n\n**🏃‍♂️ Pace Tavsiyesi:** Bugün kesinlikle hız (pace) antrenmanı yapmamalısınız. Sakatlanma riski yüksek. Sadece 'Zone 2' (düşük nabız) yağ yakım koşusu veya aktif dinlenme yapın.")
    else:
        st.info("**🫀 Sinir Sistemi (MAX30102):** HRV seviyesi sağlıklı. Vücudunuz strese karşı dirençli, sinir sisteminiz dinç.\n\n**🏃‍♂️ Pace Tavsiyesi:** Vücut yeni rekorlar kırmaya, sınırları zorlamaya ve interval (sprint) antrenmanlarına tamamen hazır!")