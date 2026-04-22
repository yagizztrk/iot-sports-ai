import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

# ==========================================================
# 1) SAYFA AYARLARI VE VİZYON
# ==========================================================
st.set_page_config(
    page_title="IoT & AI Spor Analitiği", 
    page_icon="🏃‍♂️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# RENK PALETİ (Profesyonel spor teması)
COLORS = {
    'primary': '#2E86AB',      # Mavi (nabız, kadans)
    'danger': '#E63946',       # Kırmızı (yorgunluk, GCT)
    'warning': '#F77F00',      # Turuncu (VO, sıcaklık)
    'success': '#06A77D',      # Yeşil (SpO2, iyi değerler)
    'purple': '#6A4C93',       # Mor (asimetri)
    'dark': '#1E1E1E',         # Koyu arka plan
    'grid': '#2D2D2D',         # Grid çizgileri
}

st.title("🏃‍♂️ Sporcu Performans Monitörü")
st.markdown("**MPU6050(İvme/Jiroskop Sensörü) • MAX30102(Nabız Sensörü) • DS18B20(Sıcaklık Sensörü)** — 30 Dakikalık Koşu Analizi")
st.markdown("---")

# ==========================================================
# 2) VERİ VE MODEL HAZIRLIĞI
# ==========================================================
@st.cache_data
def veriyi_ve_modeli_yukle():
    csv_yolu = Path(__file__).parent / "sensor_data_mock.csv"
    df = pd.read_csv(csv_yolu)
    df['dakika'] = df['elapsed_s'] / 60
    
    # AI Modelini Eğit
    X = df[['heart_rate_bpm', 'hrv_rmssd_ms', 'ground_contact_time_ms', 'vertical_oscillation_cm', 'ambient_temp_c']]
    y = df['fatigue_score']
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X, y)
    
    # Feature importance hesapla ve Türkçeleştir
    turkish_feature_names = {
        'heart_rate_bpm': 'Nabız (BPM)',
        'hrv_rmssd_ms': 'Kalp Hızı Değişkenliği (ms)',
        'ground_contact_time_ms': 'Yer Temas (ms)',
        'vertical_oscillation_cm': 'Dikey Salınım (cm)',
        'ambient_temp_c': 'Ortam Sıcaklığı (°C)'
    }
    
    feature_imp = pd.DataFrame({
        'feature': [turkish_feature_names[f] for f in X.columns],
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return df, model, feature_imp

df, ai_modeli, feature_importance = veriyi_ve_modeli_yukle()

# ==========================================================
# 3) SOL PANEL (SIDEBAR): CANLI SENSÖR KONTROLÜ
# ==========================================================
st.sidebar.markdown("# 🎛️ Canlı Sensör Simülatörü")
st.sidebar.info("💡 Sürgülerle oynayarak AI'nın anlık tepkisini test edin.")

s_hr = st.sidebar.slider("❤️ Nabız (BPM)", 60, 195, 165)
s_hrv = st.sidebar.slider("🫀 HRV Stresi (ms)", 5, 60, 12)
s_gct = st.sidebar.slider("⏱️ Yer Temas (ms)", 200, 250, 230)
s_vo = st.sidebar.slider("↕️ Dikey Salınım (cm)", 5.0, 10.0, 7.8)
s_temp = st.sidebar.slider("🌡️ Ortam Sıcaklığı (°C)", 15.0, 30.0, 19.5)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Koşu Özeti")
st.sidebar.metric("Toplam Süre", "30 dakika")
st.sidebar.metric("Ortalama Nabız", f"{df['heart_rate_bpm'].mean():.0f} bpm")
st.sidebar.metric("Maksimum Nabız", f"{df['heart_rate_bpm'].max():.0f} bpm")
st.sidebar.metric("Ortalama Kadans", f"{df['cadence_spm'].mean():.0f} spm")

# ==========================================================
# 4) ANA PANEL: SEKMELİ ANALİZ YAPISI
# ==========================================================
tab_overview, tab_live, tab_bio, tab_cardio, tab_env, tab_ml = st.tabs([
    "📊 Genel Bakış",
    "🎯 Canlı Takip & AI", 
    "👟 Biyomekanik Detay", 
    "❤️ Kardiyovasküler Detay", 
    "🌡️ Çevresel Etki",
    "🤖 ML Detay & Korelasyon"
])

# ==========================================================
# TAB 0: GENEL BAKIŞ (YENİ)
# ==========================================================
with tab_overview:
    st.header("📊 30 Dakikalık Koşu - Genel Bakış")
    
    # KPI KARTLARI (4'lü)
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    
    ilk_dk = df.iloc[:60]
    son_dk = df.iloc[-60:]
    
    with kpi1:
        avg_hr = df['heart_rate_bpm'].mean()
        delta_hr = son_dk['heart_rate_bpm'].mean() - ilk_dk['heart_rate_bpm'].mean()
        st.metric(
            label="⚡ Ortalama Nabız",
            value=f"{avg_hr:.0f} bpm",
            delta=f"{delta_hr:+.0f} bpm (kardiyak drift)",
            delta_color="inverse"
        )
    
    with kpi2:
        max_hr_pct = (df['heart_rate_bpm'].max() / 197) * 100  # 197 = max HR (220-23)
        st.metric(
            label="🔥 Maksimum Nabız",
            value=f"{df['heart_rate_bpm'].max():.0f} bpm",
            delta=f"%{max_hr_pct:.0f} MaxHR"
        )
    
    with kpi3:
        avg_cad = df['cadence_spm'].mean()
        std_cad = df['cadence_spm'].std()
        st.metric(
            label="🦿 Ortalama Kadans",
            value=f"{avg_cad:.0f} spm",
            delta=f"±{std_cad:.1f} std (stabil)" if std_cad < 3 else f"±{std_cad:.1f} std"
        )
    
    with kpi4:
        final_fatigue = df['fatigue_score'].iloc[-1]
        delta_fatigue = final_fatigue - df['fatigue_score'].iloc[0]
        st.metric(
            label="😓 Final Yorgunluk",
            value=f"{final_fatigue:.0f} / 100",
            delta=f"+{delta_fatigue:.0f}",
            delta_color="inverse"
        )
    
    st.markdown("---")
    
    # HIZLI İSTATİSTİKLER
    col_stat1, col_stat2 = st.columns(2)
    
    with col_stat1:
        st.markdown("#### 📈 Fazlara Göre Ortalamalar")
        faz_ozet = df.groupby(pd.cut(df['elapsed_s'], bins=[0, 300, 1500, 1800], labels=['🟢 Isınma', '🔵 Sabit Tempo', '🔴 Final Push']))[
            ['heart_rate_bpm', 'cadence_spm', 'ground_contact_time_ms', 'fatigue_score']
        ].mean().round(1)
        
        # Sütun isimlerini Türkçeleştir
        faz_ozet.columns = ['Nabız (BPM)', 'Kadans (Adım/dk)', 'Yer Temas (ms)', 'Yorgunluk Skoru']
        # Index ismini temizle
        faz_ozet.index.name = 'Faz'
        
        st.dataframe(faz_ozet, use_container_width=True)
    
    with col_stat2:
        st.markdown("#### 🔄 İlk vs Son Dakika Karşılaştırması")
        karsilastirma = pd.DataFrame({
            'Metrik': ['Nabız (BPM)', 'Kadans (Adım/dk)', 'Yer Temas (ms)', 'Yorgunluk Skoru'],
            'İlk 1 dk': [
                ilk_dk['heart_rate_bpm'].mean(),
                ilk_dk['cadence_spm'].mean(),
                ilk_dk['ground_contact_time_ms'].mean(),
                ilk_dk['fatigue_score'].mean()
            ],
            'Son 1 dk': [
                son_dk['heart_rate_bpm'].mean(),
                son_dk['cadence_spm'].mean(),
                son_dk['ground_contact_time_ms'].mean(),
                son_dk['fatigue_score'].mean()
            ]
        })
        karsilastirma['Δ'] = (karsilastirma['Son 1 dk'] - karsilastirma['İlk 1 dk']).round(1)
        st.dataframe(karsilastirma, use_container_width=True, hide_index=True)

# ==========================================================
# TAB 1: CANLI TAKİP VE AI ANTRENÖR
# ==========================================================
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
        
        # PLOTLY İNTERAKTİF TREND GRAFİĞİ
        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        
        # Yorgunluk skoru
        y_smooth = df['fatigue_score'].rolling(30, min_periods=1).mean()
        fig_trend.add_trace(
            go.Scatter(
                x=df['dakika'],
                y=y_smooth,
                name='AI Yorgunluk Skoru',
                line=dict(color='black', width=3),
                fill='tozeroy',
                fillcolor='rgba(0,0,0,0.1)',
                hovertemplate='<b>Yorgunluk Skoru:</b> %{y:.1f}<extra></extra>'
            ),
            secondary_y=False
        )
        
        # Nabız
        hr_smooth = df['heart_rate_bpm'].rolling(30, min_periods=1).mean()
        fig_trend.add_trace(
            go.Scatter(
                x=df['dakika'],
                y=hr_smooth,
                name='Nabız (BPM)',
                line=dict(color=COLORS['danger'], width=2, dash='dash'),
                hovertemplate='<b>Nabız:</b> %{y:.0f} bpm<extra></extra>'
            ),
            secondary_y=True
        )
        
        # Faz bölgeleri
        fig_trend.add_vrect(x0=0, x1=5, fillcolor="green", opacity=0.08, layer="below", line_width=0)
        fig_trend.add_vrect(x0=5, x1=25, fillcolor="blue", opacity=0.05, layer="below", line_width=0)
        fig_trend.add_vrect(x0=25, x1=30, fillcolor="red", opacity=0.08, layer="below", line_width=0)
        
        fig_trend.update_layout(
            template='plotly_white',
            height=400,
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
        )
        
        fig_trend.update_xaxes(title_text="Zaman (dakika)")
        fig_trend.update_yaxes(title_text="<b>Yorgunluk Skoru</b>", secondary_y=False)
        fig_trend.update_yaxes(title_text="<b>Nabız (BPM)</b>", secondary_y=True)
        
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_ai:
        st.subheader("🤖 AI Yorgunluk Analizi")
        
        # Gauge chart (dairesel gösterge)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=yorgunluk_skoru,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Yorgunluk Skoru", 'font': {'size': 20}},
            delta={'reference': 50, 'increasing': {'color': COLORS['danger']}},
            gauge={
                'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkgray"},
                'bar': {'color': COLORS['danger'] if yorgunluk_skoru > 75 else COLORS['warning'] if yorgunluk_skoru > 40 else COLORS['success']},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 40], 'color': 'rgba(6, 167, 125, 0.2)'},
                    {'range': [40, 75], 'color': 'rgba(247, 127, 0, 0.2)'},
                    {'range': [75, 100], 'color': 'rgba(230, 57, 70, 0.2)'}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        if yorgunluk_skoru < 40:
            st.success("**✅ DURUM: OPTİMAL**\n\nSporcu formunu koruyor.")
        elif yorgunluk_skoru < 75:
            st.warning("**⚠️ DURUM: YORGUNLUK BİRİKİYOR**\n\nAdım formunda bozulmalar başladı.")
        else:
            st.error("**🚨 DURUM: KRİTİK TÜKENİŞ!**\n\nSakatlık riski yüksek.")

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

# ==========================================================
# TAB 2: BİYOMEKANİK DETAY (PLOTLY)
# ==========================================================
with tab_bio:
    st.header("👟 MPU6050 Biyomekanik Detayları")
    
    # 4'lü panel (2x2)
    fig_bio = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Kadans (Adım/dk)', 'Yer Temas Süresi (ms)', 
                       'Dikey Salınım (cm)', 'Sol-Sağ Asimetri (%)'),
        vertical_spacing=0.12,
        horizontal_spacing=0.10
    )
    
    bio_metrics = [
        ('cadence_spm', COLORS['primary'], 1, 1),
        ('ground_contact_time_ms', COLORS['danger'], 1, 2),
        ('vertical_oscillation_cm', COLORS['warning'], 2, 1),
        ('left_right_asymmetry_pct', COLORS['purple'], 2, 2)
    ]
    
    for metric, color, row, col in bio_metrics:
        # Ham veri (şeffaf)
        fig_bio.add_trace(
            go.Scatter(
                x=df['dakika'],
                y=df[metric],
                mode='lines',
                line=dict(color=color, width=0.5),
                opacity=0.2,
                showlegend=False,
                hoverinfo='skip'
            ),
            row=row, col=col
        )
        
        # Smooth (30s rolling)
        smooth = df[metric].rolling(30, min_periods=1).mean()
        fig_bio.add_trace(
            go.Scatter(
                x=df['dakika'],
                y=smooth,
                mode='lines',
                line=dict(color=color, width=3),
                name=metric.replace('_', ' ').title(),
                showlegend=False,
                hovertemplate='<b>%{y:.2f}</b><extra></extra>'
            ),
            row=row, col=col
        )
    
    # Faz bölgeleri (tüm subplotlara)
    for row in [1, 2]:
        for col in [1, 2]:
            fig_bio.add_vrect(x0=0, x1=5, fillcolor="green", opacity=0.08, layer="below", line_width=0, row=row, col=col)
            fig_bio.add_vrect(x0=5, x1=25, fillcolor="blue", opacity=0.05, layer="below", line_width=0, row=row, col=col)
            fig_bio.add_vrect(x0=25, x1=30, fillcolor="red", opacity=0.08, layer="below", line_width=0, row=row, col=col)
    
    fig_bio.update_layout(
        template='plotly_white',
        height=700,
        showlegend=False,
        hovermode='x unified'
    )
    
    fig_bio.update_xaxes(title_text="Zaman (dk)", showgrid=True)
    fig_bio.update_yaxes(showgrid=True)
    
    st.plotly_chart(fig_bio, use_container_width=True)
    
    # AÇIKLAMA KUTUSU
    with st.expander("ℹ️ Biyomekanik Metriklerin Anlamı"):
        st.markdown("""
        - **Kadans (Adım/dk):** Dakikadaki adım sayısı. Elit koşucularda 180+ spm idealdir. Yorgunlukla düşebilir.
        - **Yer Temas Süresi (ms):** Ayağın yere temas süresi. Düşük = reaktif kaslar. Yüksek = yorgunluk.
        - **Dikey Salınım (cm):** Koşarken yukarı-aşağı hareket. Az = verimli. Çok = enerji israfı.
        - **Sol-Sağ Asimetri (%):** Bacaklar arası denge farkı. %0-3 ideal, %5+ yorgunluk/sakatlık belirtisi.
        """)

# ==========================================================
# TAB 3: KARDİYOVASKÜLER DETAY (PLOTLY)
# ==========================================================
with tab_cardio:
    st.header("❤️ MAX30102 Kardiyovasküler Röntgen")
    
    fig_cardio = make_subplots(
        rows=3, cols=1,
        subplot_titles=('Nabız (BPM) - Kardiyak Drift', 'Kalp Hızı Değişkenliği (ms)', 'Oksijen Saturasyonu (%)'),
        vertical_spacing=0.08,
        row_heights=[0.4, 0.3, 0.3]
    )
    
    # Nabız
    fig_cardio.add_trace(
        go.Scatter(
            x=df['dakika'],
            y=df['heart_rate_bpm'],
            mode='lines',
            line=dict(color=COLORS['danger'], width=0.5),
            opacity=0.2,
            showlegend=False,
            hoverinfo='skip'
        ),
        row=1, col=1
    )
    
    hr_smooth = df['heart_rate_bpm'].rolling(30, min_periods=1).mean()
    fig_cardio.add_trace(
        go.Scatter(
            x=df['dakika'],
            y=hr_smooth,
            mode='lines',
            name='Nabız',
            line=dict(color=COLORS['danger'], width=3),
            fill='tozeroy',
            fillcolor=f'rgba(230, 57, 70, 0.1)',
            hovertemplate='<b>Nabız:</b> %{y:.0f} bpm<extra></extra>'
        ),
        row=1, col=1
    )
    
    # HRV
    hrv_smooth = df['hrv_rmssd_ms'].rolling(30, min_periods=1).mean()
    fig_cardio.add_trace(
        go.Scatter(
            x=df['dakika'],
            y=hrv_smooth,
            mode='lines',
            name='Kalp Hızı Değişkenliği',
            line=dict(color=COLORS['success'], width=3),
            hovertemplate='<b>Kalp Hızı Değişkenliği:</b> %{y:.1f} ms<extra></extra>'
        ),
        row=2, col=1
    )
    
    # SpO2
    spo2_smooth = df['spo2_pct'].rolling(30, min_periods=1).mean()
    fig_cardio.add_trace(
        go.Scatter(
            x=df['dakika'],
            y=spo2_smooth,
            mode='lines',
            name='SpO2',
            line=dict(color=COLORS['primary'], width=3),
            fill='tozeroy',
            fillcolor=f'rgba(46, 134, 171, 0.1)',
            hovertemplate='<b>SpO2:</b> %{y:.1f}%<extra></extra>'
        ),
        row=3, col=1
    )
    
    # Faz bölgeleri
    for row in [1, 2, 3]:
        fig_cardio.add_vrect(x0=0, x1=5, fillcolor="green", opacity=0.08, layer="below", line_width=0, row=row, col=1)
        fig_cardio.add_vrect(x0=5, x1=25, fillcolor="blue", opacity=0.05, layer="below", line_width=0, row=row, col=1)
        fig_cardio.add_vrect(x0=25, x1=30, fillcolor="red", opacity=0.08, layer="below", line_width=0, row=row, col=1)
    
    fig_cardio.update_layout(
        template='plotly_white',
        height=800,
        showlegend=False,
        hovermode='x unified'
    )
    
    fig_cardio.update_xaxes(title_text="Zaman (dk)", row=3, col=1)
    fig_cardio.update_yaxes(title_text="BPM", row=1, col=1)
    fig_cardio.update_yaxes(title_text="ms", row=2, col=1)
    fig_cardio.update_yaxes(title_text="%", row=3, col=1)
    
    st.plotly_chart(fig_cardio, use_container_width=True)
    
    with st.expander("ℹ️ Kardiyovasküler Metriklerin Anlamı"):
        st.markdown("""
        - **Nabız (BPM):** Kalp atış hızı. Sabit tempoda bile artış = kardiyak drift (normal).
        - **Kalp Hızı Değişkenliği (ms):** Kalp atışları arası değişkenlik. Düşük = stresli/yorgun. Yüksek = dinlenmiş.
        - **SpO2 (%):** Kandaki oksijen saturasyonu. %95+ normal, altında hipoksi riski.
        """)

# ==========================================================
# TAB 4: ÇEVRESEL ETKİ (PLOTLY + 3D SCATTER)
# ==========================================================
with tab_env:
    st.header("🌡️ DS18B20 Çevresel Analiz")
    
    col_env1, col_env2 = st.columns(2)
    
    with col_env1:
        # Sıcaklık trendi
        fig_temp = go.Figure()
        
        fig_temp.add_trace(go.Scatter(
            x=df['dakika'],
            y=df['ambient_temp_c'],
            mode='lines',
            line=dict(color=COLORS['warning'], width=3),
            fill='tozeroy',
            fillcolor='rgba(247, 127, 0, 0.1)',
            name='Ortam Sıcaklığı',
            hovertemplate='<b>Ortam Sıcaklığı:</b> %{y:.1f}°C<extra></extra>'
        ))
        
        # Faz bölgeleri
        fig_temp.add_vrect(x0=0, x1=5, fillcolor="green", opacity=0.08, layer="below", line_width=0)
        fig_temp.add_vrect(x0=5, x1=25, fillcolor="blue", opacity=0.05, layer="below", line_width=0)
        fig_temp.add_vrect(x0=25, x1=30, fillcolor="red", opacity=0.08, layer="below", line_width=0)
        
        fig_temp.update_layout(
            title="Ortam Sıcaklığı Trendi",
            template='plotly_white',
            height=400,
            xaxis_title="Zaman (dk)",
            yaxis_title="Sıcaklık (°C)",
            hovermode='x'
        )
        
        st.plotly_chart(fig_temp, use_container_width=True)
    
    with col_env2:
        # Sıcaklık vs Nabız (scatter)
        fig_scatter = px.scatter(
            df,
            x='ambient_temp_c',
            y='heart_rate_bpm',
            color='fatigue_score',
            size='cadence_spm',
            color_continuous_scale='Reds',
            labels={
                'ambient_temp_c': 'Ortam Sıcaklığı (°C)',
                'heart_rate_bpm': 'Nabız (BPM)',
                'fatigue_score': 'Yorgunluk Skoru',
                'cadence_spm': 'Kadans (Adım/dk)'
            },
            title="Ortam Sıcaklığı × Nabız İlişkisi",
            hover_data={'dakika': ':.1f'}
        )
        
        fig_scatter.update_layout(
            template='plotly_white',
            height=400
        )
        
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    st.markdown("---")
    
    with st.expander("📊 Korelasyon İstatistikleri"):
        corr_temp_hr = df['ambient_temp_c'].corr(df['heart_rate_bpm'])
        corr_temp_fatigue = df['ambient_temp_c'].corr(df['fatigue_score'])
        
        st.metric("Ortam Sıcaklığı ↔ Nabız Korelasyonu", f"{corr_temp_hr:.3f}")
        st.metric("Ortam Sıcaklığı ↔ Yorgunluk Skoru Korelasyonu", f"{corr_temp_fatigue:.3f}")
        
        st.info("""
        **Pozitif korelasyon:** Ortam sıcaklığı arttıkça nabız ve yorgunluk da artıyor.
        Termal stres vücudu soğutmak için kalbi zorluyor.
        """)

# ==========================================================
# TAB 5: ML DETAY & KORELASYON (YENİ)
# ==========================================================
with tab_ml:
    st.header("🤖 Makine Öğrenmesi Detayları & Korelasyon Analizi")
    
    col_ml1, col_ml2 = st.columns(2)
    
    with col_ml1:
        st.subheader("🎯 Feature Importance")
        st.caption("Yorgunluk skorunu tahmin ederken hangi sensörler en önemli?")
        
        fig_imp = px.bar(
            feature_importance,
            x='importance',
            y='feature',
            orientation='h',
            color='importance',
            color_continuous_scale='Viridis',
            labels={'importance': 'Önem Skoru', 'feature': 'Sensör Özelliği'}
        )
        
        fig_imp.update_layout(
            template='plotly_white',
            height=400,
            showlegend=False
        )
        
        st.plotly_chart(fig_imp, use_container_width=True)
        
        st.info(f"""
        **En önemli özellik:** {feature_importance.iloc[0]['feature']}
        
        Bu sensör yorgunluk tahmini için en kritik veri kaynağı.
        """)
    
    with col_ml2:
        st.subheader("🔥 Korelasyon Isı Haritası")
        st.caption("Sensörler birbirleriyle nasıl ilişkili?")
        
        corr_cols = ['heart_rate_bpm', 'hrv_rmssd_ms', 'cadence_spm', 
                     'ground_contact_time_ms', 'vertical_oscillation_cm', 
                     'ambient_temp_c', 'fatigue_score']
        
        # Türkçe etiketler için mapping
        turkish_labels = {
            'heart_rate_bpm': 'Nabız (BPM)',
            'hrv_rmssd_ms': 'Kalp Hızı Değişkenliği (ms)',
            'cadence_spm': 'Kadans (Adım/dk)',
            'ground_contact_time_ms': 'Yer Temas (ms)',
            'vertical_oscillation_cm': 'Dikey Salınım (cm)',
            'ambient_temp_c': 'Ortam Sıcaklığı (°C)',
            'fatigue_score': 'Yorgunluk Skoru'
        }
        
        corr_matrix = df[corr_cols].corr()
        
        # Index ve column'ları Türkçeleştir
        corr_matrix.index = [turkish_labels[col] for col in corr_matrix.index]
        corr_matrix.columns = [turkish_labels[col] for col in corr_matrix.columns]
        
        fig_heatmap = px.imshow(
            corr_matrix,
            text_auto='.2f',
            color_continuous_scale='RdBu_r',
            zmin=-1, zmax=1,
            labels=dict(color="Korelasyon"),
            aspect='auto'
        )
        
        fig_heatmap.update_layout(
            template='plotly_white',
            height=400
        )
        
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    st.markdown("---")
    
    # Model Performance
    st.subheader("📊 Model Performansı")
    
    # Gerçek vs Tahmin
    y_pred = ai_modeli.predict(df[['heart_rate_bpm', 'hrv_rmssd_ms', 'ground_contact_time_ms', 
                                     'vertical_oscillation_cm', 'ambient_temp_c']])
    
    fig_pred = go.Figure()
    
    fig_pred.add_trace(go.Scatter(
        x=df['dakika'],
        y=df['fatigue_score'],
        mode='lines',
        name='Gerçek Yorgunluk Skoru',
        line=dict(color=COLORS['danger'], width=2),
        hovertemplate='<b>Gerçek Yorgunluk Skoru:</b> %{y:.1f}<extra></extra>'
    ))
    
    fig_pred.add_trace(go.Scatter(
        x=df['dakika'],
        y=y_pred,
        mode='lines',
        name='AI Tahmini',
        line=dict(color=COLORS['primary'], width=2, dash='dash'),
        hovertemplate='<b>AI Tahmini:</b> %{y:.1f}<extra></extra>'
    ))
    
    # Faz bölgeleri
    fig_pred.add_vrect(x0=0, x1=5, fillcolor="green", opacity=0.08, layer="below", line_width=0)
    fig_pred.add_vrect(x0=5, x1=25, fillcolor="blue", opacity=0.05, layer="below", line_width=0)
    fig_pred.add_vrect(x0=25, x1=30, fillcolor="red", opacity=0.08, layer="below", line_width=0)
    
    fig_pred.update_layout(
        title="Gerçek Yorgunluk Skoru vs AI Tahmini",
        template='plotly_white',
        height=400,
        xaxis_title="Zaman (dk)",
        yaxis_title="Yorgunluk Skoru",
        hovermode='x unified'
    )
    
    st.plotly_chart(fig_pred, use_container_width=True)
    
    # Model metrikleri
    from sklearn.metrics import mean_absolute_error, r2_score
    
    mae = mean_absolute_error(df['fatigue_score'], y_pred)
    r2 = r2_score(df['fatigue_score'], y_pred)
    
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    
    with metric_col1:
        st.metric("Model Tipi", "Random Forest")
    
    with metric_col2:
        st.metric("MAE (Ortalama Hata)", f"{mae:.2f}")
    
    with metric_col3:
        st.metric("R² Score (Açıklama Gücü)", f"{r2:.3f}")
    
    with st.expander("ℹ️ Model Metriklerinin Anlamı"):
        st.markdown("""
        - **MAE (Mean Absolute Error):** Ortalama tahmin hatası. Düşük = iyi.
        - **R² Score:** Modelin veriyi ne kadar iyi açıkladığı. 1.0 = mükemmel, 0 = rastgele.
        - **Random Forest:** 100 karar ağacının ortalamasını alarak tahmin yapıyor.
        """)

# ==========================================================
# FOOTER
# ==========================================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p><b>IoT Sensör Paketi:</b> MPU6050 (6-axis IMU) • MAX30102 (HR + SpO2) • DS18B20 (Temp)</p>
    <p><b>AI Model:</b> Random Forest Regressor (100 trees) | <b>Dataset:</b> 1800 saniye @ 1 Hz</p>
    <p>🏃‍♂️ Profesyonel Spor Performans Analitik Sistemi</p>
</div>
""", unsafe_allow_html=True)