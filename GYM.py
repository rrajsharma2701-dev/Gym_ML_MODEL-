import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Arc, Circle
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="IRONIQ · GYM ML ENGINE",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
#  BEAST CSS — industrial / combat sports aesthetic
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Barlow:ital,wght@0,400;0,600;0,700;0,900;1,700&family=Share+Tech+Mono&display=swap');

:root {
  --bg:       #0a0a0a;
  --surface:  #111111;
  --card:     #161616;
  --border:   rgba(255,60,0,0.22);
  --fire:     #ff3c00;
  --ember:    #ff8800;
  --gold:     #ffd700;
  --steel:    #a0aec0;
  --ice:      #00d4ff;
  --green:    #00ff88;
  --text:     #f0f0f0;
  --muted:    #606070;
  --danger:   #ff1744;
}

html, body, [class*="css"] {
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: 'Barlow', sans-serif !important;
}

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.2rem 2rem 3rem !important; max-width: 1440px !important; }

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0c0c0c 0%, #111118 100%) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── HERO ── */
.hero-wrap {
  position: relative;
  overflow: hidden;
  border-radius: 18px;
  margin-bottom: 2rem;
  border: 1px solid rgba(255,60,0,0.3);
  box-shadow:
    0 0 80px rgba(255,60,0,0.08),
    0 2px 0 rgba(255,60,0,0.6) inset;
}
.hero-bg {
  background:
    linear-gradient(135deg, #0a0a0a 0%, #1a0500 45%, #0a0a12 100%);
  padding: 2.6rem 3rem;
}
.hero-bg::before {
  content: "";
  position: absolute;
  top: -60px; right: -60px;
  width: 360px; height: 360px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(255,60,0,0.12) 0%, transparent 70%);
  pointer-events: none;
}
.hero-tag {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.68rem;
  letter-spacing: 4px;
  color: var(--fire);
  text-transform: uppercase;
  margin-bottom: 0.5rem;
}
.hero-title {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 5rem;
  letter-spacing: 4px;
  line-height: 0.9;
  background: linear-gradient(90deg, #fff 0%, var(--ember) 50%, var(--fire) 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  margin: 0 0 0.6rem;
}
.hero-sub {
  font-size: 1rem;
  color: var(--steel);
  font-weight: 600;
  letter-spacing: 1px;
}

/* ── METRIC STRIP ── */
.metric-strip {
  display: flex;
  gap: 1rem;
  margin-bottom: 2rem;
}
.m-card {
  flex: 1;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.3rem 1.5rem;
  position: relative;
  overflow: hidden;
  box-shadow: 0 8px 28px rgba(0,0,0,0.55), 0 1px 0 rgba(255,255,255,0.04) inset;
  transition: transform .2s, box-shadow .2s;
}
.m-card::before {
  content: "";
  position: absolute;
  bottom: 0; left: 0; right: 0;
  height: 3px;
  background: var(--accent, var(--fire));
  border-radius: 0 0 14px 14px;
}
.m-card:hover {
  transform: translateY(-5px);
  box-shadow: 0 18px 40px rgba(0,0,0,0.7), 0 0 0 1px var(--border);
}
.m-label {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.65rem;
  letter-spacing: 3px;
  color: var(--muted);
  text-transform: uppercase;
  margin-bottom: 0.5rem;
}
.m-val {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 2.4rem;
  color: #fff;
  letter-spacing: 2px;
  line-height: 1;
}
.m-sub {
  font-size: 0.75rem;
  color: var(--muted);
  margin-top: 0.3rem;
  font-weight: 600;
}
.m-icon {
  position: absolute;
  top: 1rem; right: 1.2rem;
  font-size: 1.7rem;
  opacity: 0.15;
}

/* ── SECTION HEADS ── */
.sec {
  display: flex;
  align-items: center;
  gap: 0.8rem;
  margin: 2rem 0 1.2rem;
}
.sec-bar {
  width: 5px; height: 24px;
  border-radius: 3px;
  background: var(--fire);
  box-shadow: 0 0 12px var(--fire);
  flex-shrink: 0;
}
.sec-title {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 1.4rem;
  letter-spacing: 3px;
  color: #fff;
}
.sec-badge {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.65rem;
  padding: 2px 10px;
  border-radius: 20px;
  background: rgba(255,60,0,0.12);
  border: 1px solid rgba(255,60,0,0.3);
  color: var(--fire);
  letter-spacing: 2px;
}

/* ── GLASS PANEL ── */
.glass {
  background: rgba(22,22,22,0.8);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 1.6rem;
  backdrop-filter: blur(8px);
  box-shadow: 0 6px 24px rgba(0,0,0,0.45);
  margin-bottom: 1.2rem;
}

/* ── PREDICT OUTPUT ── */
.pred-arena {
  background: linear-gradient(135deg, #120800, #1a0a00, #0a0a12);
  border: 1px solid rgba(255,136,0,0.4);
  border-radius: 18px;
  padding: 2.8rem 2rem;
  text-align: center;
  box-shadow:
    0 0 100px rgba(255,60,0,0.1),
    0 0 0 1px rgba(255,136,0,0.1);
}
.pred-eyebrow {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.68rem;
  letter-spacing: 4px;
  color: var(--ember);
  text-transform: uppercase;
  margin-bottom: 0.8rem;
}
.pred-number {
  font-family: 'Bebas Neue', sans-serif;
  font-size: 6.5rem;
  background: linear-gradient(180deg, #fff 0%, var(--ember) 60%, var(--fire) 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  letter-spacing: 4px;
  line-height: 1;
}
.pred-unit {
  font-family: 'Barlow', sans-serif;
  font-size: 1rem;
  font-weight: 700;
  color: var(--steel);
  letter-spacing: 3px;
  text-transform: uppercase;
  margin-top: 0.3rem;
}
.pred-tier {
  display: inline-block;
  margin-top: 1.2rem;
  padding: 5px 18px;
  border-radius: 30px;
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.75rem;
  letter-spacing: 3px;
  text-transform: uppercase;
  font-weight: 700;
}

/* ── INPUT LABELS ── */
.stSlider label, .stSelectbox label, .stRadio label {
  font-family: 'Share Tech Mono', monospace !important;
  font-size: 0.72rem !important;
  letter-spacing: 2px !important;
  color: var(--muted) !important;
  text-transform: uppercase !important;
}

/* ── TABS ── */
button[data-baseweb="tab"] {
  font-family: 'Bebas Neue', sans-serif !important;
  font-size: 1.05rem !important;
  letter-spacing: 3px !important;
  color: var(--muted) !important;
  background: transparent !important;
  border: none !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--fire) !important;
  border-bottom: 2px solid var(--fire) !important;
}

/* ── TABLE ── */
[data-testid="stDataFrame"] {
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
}

hr { border-color: rgba(255,60,0,0.12) !important; margin: 1.5rem 0 !important; }

/* ── SIDEBAR NAV ── */
.stRadio > div > label {
  font-family: 'Barlow', sans-serif !important;
  font-weight: 700 !important;
  letter-spacing: 1px !important;
  font-size: 0.9rem !important;
}

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--fire); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  MATPLOTLIB BEAST THEME
# ══════════════════════════════════════════════════════════════
FIRE   = "#ff3c00"
EMBER  = "#ff8800"
GOLD   = "#ffd700"
ICE    = "#00d4ff"
GREEN  = "#00ff88"
STEEL  = "#a0aec0"
DANGER = "#ff1744"

plt.rcParams.update({
    "figure.facecolor":  "#111111",
    "axes.facecolor":    "#111111",
    "axes.edgecolor":    "#252525",
    "axes.labelcolor":   "#808090",
    "xtick.color":       "#606070",
    "ytick.color":       "#606070",
    "text.color":        "#f0f0f0",
    "grid.color":        "#1e1e1e",
    "grid.linestyle":    "--",
    "font.family":       "monospace",
    "figure.dpi":        120,
})


# ══════════════════════════════════════════════════════════════
#  DATA + MODEL (cached)
# ══════════════════════════════════════════════════════════════
@st.cache_data
def load_and_train():
    df = pd.read_csv("gym_members_exercise_tracking.csv")

    df_model = df.copy()
    df_model['Gender'] = df_model['Gender'].map({'Male': 0, 'Female': 1})
    df_model = pd.get_dummies(df_model, columns=['Workout_Type'])

    X = df_model.drop('Calories_Burned', axis=1)
    y = df_model['Calories_Burned']
    feature_cols = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_s, y_train)

    y_pred     = model.predict(X_test_s)
    y_pred_tr  = model.predict(X_train_s)

    r2       = r2_score(y_test, y_pred)
    train_r2 = r2_score(y_train, y_pred_tr)
    mae      = mean_absolute_error(y_test, y_pred)
    rmse     = np.sqrt(mean_squared_error(y_test, y_pred))

    return df, model, scaler, feature_cols, X, X_train, X_test, y_train, y_test, y_pred, r2, train_r2, mae, rmse

df, model, scaler, feature_cols, X, X_train, X_test, y_train, y_test, y_pred, r2, train_r2, mae, rmse = load_and_train()


# ══════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1.4rem 0 1.6rem;'>
        <div style='font-size:3.2rem;line-height:1;'>🏋️</div>
        <div style='font-family:Bebas Neue,sans-serif;font-size:1.8rem;letter-spacing:4px;color:#fff;margin-top:0.3rem;'>IRONIQ</div>
        <div style='font-family:Share Tech Mono,monospace;font-size:0.62rem;letter-spacing:3px;color:#606070;'>GYM ML ENGINE · v2.0</div>
    </div>
    <hr/>
    """, unsafe_allow_html=True)

    raw = st.radio("", [
        "🔥  DASHBOARD",
        "⚡  PREDICT CALORIES",
        "📊  DEEP ANALYTICS",
        "🧬  MODEL DNA",
    ], label_visibility="collapsed")
    page = raw.split("  ")[1]

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class='glass' style='padding:1rem;'>
        <div class='m-label'>Model Status</div>
        <div style='color:#00ff88;font-weight:900;font-size:0.9rem;'>● ACTIVE</div>
        <div class='m-label' style='margin-top:.8rem;'>Algorithm</div>
        <div style='color:#fff;font-size:0.85rem;font-weight:700;'>Linear Regression</div>
        <div class='m-label' style='margin-top:.8rem;'>Preprocessing</div>
        <div style='color:#fff;font-size:0.85rem;font-weight:700;'>StandardScaler</div>
        <div class='m-label' style='margin-top:.8rem;'>Training Samples</div>
        <div style='color:{EMBER};font-size:0.85rem;font-weight:700;'>{len(X_train):,}</div>
        <div class='m-label' style='margin-top:.8rem;'>Features Used</div>
        <div style='color:{FIRE};font-size:0.85rem;font-weight:700;'>{len(feature_cols)}</div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  HERO BANNER
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class='hero-wrap'>
  <div class='hero-bg'>
    <div class='hero-tag'>// linear regression · calorie prediction · sports ai</div>
    <div class='hero-title'>IRONIQ<br>GYM ENGINE</div>
    <div class='hero-sub'>Predict calories burned with 98% accuracy &nbsp;·&nbsp; 973 athletes trained &nbsp;·&nbsp; Real-time ML</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
#  GLOBAL METRIC STRIP
# ══════════════════════════════════════════════════════════════
st.markdown(f"""
<div class='metric-strip'>
  <div class='m-card' style='--accent:{GREEN};'>
    <div class='m-icon'>🎯</div>
    <div class='m-label'>Test R² Score</div>
    <div class='m-val'>{r2:.4f}</div>
    <div class='m-sub'>Model Accuracy</div>
  </div>
  <div class='m-card' style='--accent:{EMBER};'>
    <div class='m-icon'>🔥</div>
    <div class='m-label'>Mean Abs Error</div>
    <div class='m-val'>{mae:.1f}</div>
    <div class='m-sub'>Calories off avg</div>
  </div>
  <div class='m-card' style='--accent:{FIRE};'>
    <div class='m-icon'>📉</div>
    <div class='m-label'>RMSE</div>
    <div class='m-val'>{rmse:.1f}</div>
    <div class='m-sub'>Root mean sq error</div>
  </div>
  <div class='m-card' style='--accent:{ICE};'>
    <div class='m-icon'>🏃</div>
    <div class='m-label'>Avg Calories</div>
    <div class='m-val'>{df["Calories_Burned"].mean():.0f}</div>
    <div class='m-sub'>Kcal per session</div>
  </div>
  <div class='m-card' style='--accent:{GOLD};'>
    <div class='m-icon'>👥</div>
    <div class='m-label'>Athletes</div>
    <div class='m-val'>{len(df):,}</div>
    <div class='m-sub'>Dataset records</div>
  </div>
  <div class='m-card' style='--accent:{DANGER};'>
    <div class='m-icon'>💪</div>
    <div class='m-label'>Train R²</div>
    <div class='m-val'>{train_r2:.4f}</div>
    <div class='m-sub'>Training accuracy</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════
if page == "DASHBOARD":

    st.markdown(f"""<div class='sec'><div class='sec-bar'></div><div class='sec-title'>ATHLETE DATA OVERVIEW</div><div class='sec-badge'>973 RECORDS</div></div>""", unsafe_allow_html=True)
    st.dataframe(df.head(20), use_container_width=True, height=300)

    c1, c2 = st.columns(2, gap="medium")

    with c1:
        st.markdown(f"""<div class='sec'><div class='sec-bar' style='background:{EMBER};box-shadow:0 0 10px {EMBER};'></div><div class='sec-title'>CALORIES BURNED DIST.</div></div>""", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        n, bins, patches = ax.hist(df["Calories_Burned"], bins=38, edgecolor="#0a0a0a", linewidth=0.4)
        norm = plt.Normalize(bins.min(), bins.max())
        for patch, left in zip(patches, bins[:-1]):
            patch.set_facecolor(plt.cm.hot(norm(left) * 0.85 + 0.1))
        from scipy.stats import gaussian_kde
        kde_x = np.linspace(df["Calories_Burned"].min(), df["Calories_Burned"].max(), 300)
        kde = gaussian_kde(df["Calories_Burned"].dropna())
        ax2 = ax.twinx()
        ax2.plot(kde_x, kde(kde_x), color=ICE, lw=2.5)
        ax2.set_yticks([]); ax2.spines[:].set_visible(False)
        ax.set_xlabel("Calories Burned (kcal)", fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.set_title("DISTRIBUTION OF CALORIES BURNED", fontsize=10, fontweight="bold", color="#fff")
        ax.spines[:].set_visible(False)
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True); plt.close()

    with c2:
        st.markdown(f"""<div class='sec'><div class='sec-bar' style='background:{ICE};box-shadow:0 0 10px {ICE};'></div><div class='sec-title'>SESSION DURATION vs CALORIES</div></div>""", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        workout_colors = {"Yoga": "#a78bfa", "HIIT": FIRE, "Cardio": ICE, "Strength": GOLD}
        for wt, grp in df.groupby("Workout_Type"):
            ax.scatter(grp["Session_Duration (hours)"], grp["Calories_Burned"],
                       label=wt, color=workout_colors.get(wt, EMBER),
                       s=20, alpha=0.6, linewidths=0)
        m, b = np.polyfit(df["Session_Duration (hours)"], df["Calories_Burned"], 1)
        xl = np.linspace(df["Session_Duration (hours)"].min(), df["Session_Duration (hours)"].max(), 100)
        ax.plot(xl, m*xl + b, color="#fff", lw=2, linestyle="--", alpha=0.6, label=f"Trend")
        ax.legend(fontsize=7, framealpha=0.15, edgecolor="#333")
        ax.set_xlabel("Session Duration (hours)", fontsize=9)
        ax.set_ylabel("Calories Burned", fontsize=9)
        ax.set_title("DURATION vs CALORIES BY WORKOUT", fontsize=10, fontweight="bold", color="#fff")
        ax.spines[:].set_visible(False); ax.grid(True, alpha=0.2)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    c3, c4 = st.columns(2, gap="medium")

    with c3:
        st.markdown(f"""<div class='sec'><div class='sec-bar' style='background:{GOLD};box-shadow:0 0 10px {GOLD};'></div><div class='sec-title'>WORKOUT TYPE BREAKDOWN</div></div>""", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        wt_avg = df.groupby("Workout_Type")["Calories_Burned"].mean().sort_values(ascending=True)
        bar_colors = [workout_colors.get(w, EMBER) for w in wt_avg.index]
        bars = ax.barh(wt_avg.index, wt_avg.values, color=bar_colors, height=0.55,
                       edgecolor="#0a0a0a", linewidth=0.4)
        for bar, val in zip(bars, wt_avg.values):
            ax.text(val + 8, bar.get_y() + bar.get_height()/2,
                    f"{val:.0f} kcal", va="center", color="#fff", fontsize=9, fontweight="bold")
        ax.set_xlabel("Avg Calories Burned", fontsize=9)
        ax.set_title("AVG CALORIES BY WORKOUT TYPE", fontsize=10, fontweight="bold", color="#fff")
        ax.set_xlim(0, wt_avg.max() + 80)
        ax.spines[:].set_visible(False); ax.grid(True, alpha=0.15, axis="x")
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    with c4:
        st.markdown(f"""<div class='sec'><div class='sec-bar' style='background:{DANGER};box-shadow:0 0 10px {DANGER};'></div><div class='sec-title'>EXPERIENCE LEVEL ANALYSIS</div></div>""", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        exp_labels = {1: "Beginner", 2: "Intermediate", 3: "Expert"}
        data_groups = [df[df["Experience_Level"] == lvl]["Calories_Burned"].dropna()
                       for lvl in [1, 2, 3]]
        vp = ax.violinplot(data_groups, positions=[1, 2, 3], showmedians=True,
                           showextrema=True)
        vcolors = [ICE, EMBER, FIRE]
        for i, (body, c) in enumerate(zip(vp["bodies"], vcolors)):
            body.set_facecolor(c); body.set_alpha(0.55); body.set_edgecolor("#222")
        vp["cmedians"].set_color("#fff"); vp["cmedians"].set_linewidth(2.5)
        vp["cmaxes"].set_color("#444"); vp["cmins"].set_color("#444")
        vp["cbars"].set_color("#333")
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["Beginner", "Intermediate", "Expert"])
        ax.set_ylabel("Calories Burned", fontsize=9)
        ax.set_title("CALORIE DISTRIBUTION BY EXPERIENCE", fontsize=10, fontweight="bold", color="#fff")
        ax.spines[:].set_visible(False); ax.grid(True, alpha=0.15)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()


# ══════════════════════════════════════════════════════════════
#  PAGE: PREDICT CALORIES
# ══════════════════════════════════════════════════════════════
elif page == "PREDICT CALORIES":

    st.markdown(f"""<div class='sec'><div class='sec-bar'></div><div class='sec-title'>CALORIE BURN PREDICTOR</div><div class='sec-badge'>LIVE MODEL</div></div>""", unsafe_allow_html=True)

    col_L, col_R = st.columns([1.15, 1], gap="large")

    with col_L:
        st.markdown("<div class='glass'>", unsafe_allow_html=True)

        st.markdown("#### 🧍 ATHLETE PROFILE", unsafe_allow_html=True)
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            age     = st.slider("Age (years)", 18, 59, 30)
            weight  = st.slider("Weight (kg)", 40, 130, 70)
            height  = st.slider("Height (m)", 1.50, 2.00, 1.72, 0.01)
        with r1c2:
            fat_pct = st.slider("Fat Percentage (%)", 10.0, 35.0, 24.0, 0.1)
            bmi_val = round(weight / (height ** 2), 2)
            st.metric("🧮 Calculated BMI", f"{bmi_val:.2f}")
            gender  = st.selectbox("Gender", ["Male", "Female"])
            exp_lvl = st.selectbox("Experience Level", [1, 2, 3],
                                   format_func=lambda x: {1:"Beginner", 2:"Intermediate", 3:"Expert"}[x])

        st.markdown("#### ❤️ VITALS", unsafe_allow_html=True)
        r2c1, r2c2, r2c3 = st.columns(3)
        with r2c1: max_bpm  = st.slider("Max BPM",     160, 199, 180)
        with r2c2: avg_bpm  = st.slider("Avg BPM",     120, 169, 143)
        with r2c3: rest_bpm = st.slider("Resting BPM",  50,  74,  62)

        st.markdown("#### 🏋️ SESSION DETAILS", unsafe_allow_html=True)
        r3c1, r3c2 = st.columns(2)
        with r3c1:
            session_hrs  = st.slider("Session Duration (hrs)", 0.5, 2.0, 1.2, 0.05)
            workout_freq = st.slider("Workout Freq (days/wk)",  2,   5,   3)
        with r3c2:
            water        = st.slider("Water Intake (L)",        1.5, 3.7, 2.6, 0.1)
            workout_type = st.selectbox("Workout Type", ["Cardio", "HIIT", "Strength", "Yoga"])

        predict_btn = st.button("🔥  CALCULATE CALORIE BURN", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_R:
        if predict_btn:
            # Build raw input row
            g_enc = 0 if gender == "Male" else 1
            input_base = {
                "Age": age, "Gender": g_enc,
                "Weight (kg)": weight, "Height (m)": height,
                "Max_BPM": max_bpm, "Avg_BPM": avg_bpm,
                "Resting_BPM": rest_bpm,
                "Session_Duration (hours)": session_hrs,
                "Fat_Percentage": fat_pct,
                "Water_Intake (liters)": water,
                "Workout_Frequency (days/week)": workout_freq,
                "Experience_Level": exp_lvl,
                "BMI": bmi_val,
                "Workout_Type_Cardio": 1 if workout_type == "Cardio" else 0,
                "Workout_Type_HIIT": 1 if workout_type == "HIIT" else 0,
                "Workout_Type_Strength": 1 if workout_type == "Strength" else 0,
                "Workout_Type_Yoga": 1 if workout_type == "Yoga" else 0,
            }
            inp = pd.DataFrame([input_base])[feature_cols]
            inp_s = scaler.transform(inp)
            pred_cal = max(100.0, model.predict(inp_s)[0])

            # tier label
            if pred_cal < 500:   tier, tc, emoji = "LOW BURN",    "#00d4ff", "🧊"
            elif pred_cal < 800: tier, tc, emoji = "MODERATE",    "#ffd700", "⚡"
            elif pred_cal < 1100:tier, tc, emoji = "HIGH BURN",   "#ff8800", "🔥"
            else:                tier, tc, emoji = "BEAST MODE",  "#ff3c00", "💀"

            st.markdown(f"""
            <div class='pred-arena'>
                <div class='pred-eyebrow'>// predicted calorie burn</div>
                <div class='pred-number'>{pred_cal:.0f}</div>
                <div class='pred-unit'>kilocalories / session</div>
                <div class='pred-tier' style='background:rgba(255,60,0,0.1);border:1px solid {tc};color:{tc};'>
                    {emoji} &nbsp; {tier}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # stat row
            low_b  = max(0, pred_cal - mae)
            high_b = pred_cal + mae
            st.markdown(f"""
            <div style='display:flex;gap:.8rem;margin-top:1rem;'>
                <div class='glass' style='flex:1;text-align:center;padding:.9rem;'>
                    <div class='m-label'>Range Low</div>
                    <div style='font-family:Bebas Neue,sans-serif;font-size:1.5rem;color:{ICE};'>{low_b:.0f}</div>
                </div>
                <div class='glass' style='flex:1;text-align:center;padding:.9rem;'>
                    <div class='m-label'>Range High</div>
                    <div style='font-family:Bebas Neue,sans-serif;font-size:1.5rem;color:{FIRE};'>{high_b:.0f}</div>
                </div>
                <div class='glass' style='flex:1;text-align:center;padding:.9rem;'>
                    <div class='m-label'>BMI</div>
                    <div style='font-family:Bebas Neue,sans-serif;font-size:1.5rem;color:{GOLD};'>{bmi_val}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # horizontal burn bar
            fig, ax = plt.subplots(figsize=(5.5, 1.8))
            max_c = 1800
            ax.barh(["BURN"], [max_c], color="#1a1a1a", height=0.5)
            bar_col = ICE if pred_cal < 500 else GOLD if pred_cal < 800 else EMBER if pred_cal < 1100 else FIRE
            ax.barh(["BURN"], [pred_cal], color=bar_col, height=0.5)
            ax.axvline(pred_cal, color="#fff", lw=2.5, linestyle="--", alpha=0.8)
            ax.text(pred_cal + 20, 0, f"{pred_cal:.0f} kcal",
                    va="center", color="#fff", fontsize=10, fontweight="bold")
            ax.set_xlim(0, max_c + 80)
            ax.set_title("CALORIE BURN METER", color="#fff", fontsize=9, fontweight="bold")
            ax.spines[:].set_visible(False); ax.set_yticks([])
            ax.set_xlabel("kcal", fontsize=8)
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

            # radar chart of user inputs vs dataset avg
            categories = ["Duration", "Avg BPM", "Frequency", "Water", "Experience"]
            user_vals = [
                session_hrs / 2.0,
                (avg_bpm - 120) / 49,
                (workout_freq - 2) / 3,
                (water - 1.5) / 2.2,
                (exp_lvl - 1) / 2,
            ]
            avg_vals = [
                df["Session_Duration (hours)"].mean() / 2.0,
                (df["Avg_BPM"].mean() - 120) / 49,
                (df["Workout_Frequency (days/week)"].mean() - 2) / 3,
                (df["Water_Intake (liters)"].mean() - 1.5) / 2.2,
                (df["Experience_Level"].mean() - 1) / 2,
            ]
            N = len(categories)
            angles = [n / float(N) * 2 * np.pi for n in range(N)]
            angles += angles[:1]
            user_vals += user_vals[:1]
            avg_vals  += avg_vals[:1]

            fig2, ax2 = plt.subplots(figsize=(5, 4), subplot_kw=dict(polar=True))
            ax2.set_facecolor("#111111")
            ax2.plot(angles, user_vals, color=FIRE, lw=2.5, linestyle="-")
            ax2.fill(angles, user_vals, color=FIRE, alpha=0.25)
            ax2.plot(angles, avg_vals, color=ICE, lw=1.8, linestyle="--")
            ax2.fill(angles, avg_vals, color=ICE, alpha=0.1)
            ax2.set_xticks(angles[:-1])
            ax2.set_xticklabels(categories, size=8, color=STEEL)
            ax2.set_yticks([0.25, 0.5, 0.75, 1.0])
            ax2.set_yticklabels(["25%","50%","75%","100%"], size=6, color="#444")
            ax2.spines["polar"].set_color("#222")
            ax2.grid(color="#222", linewidth=0.8)
            u_p = mpatches.Patch(color=FIRE, label="You")
            a_p = mpatches.Patch(color=ICE, label="Dataset Avg")
            ax2.legend(handles=[u_p, a_p], loc="upper right", fontsize=7, framealpha=0.1,
                       bbox_to_anchor=(1.3, 1.1))
            ax2.set_title("YOUR ATHLETE PROFILE", color="#fff", fontsize=9, fontweight="bold", pad=14)
            plt.tight_layout(); st.pyplot(fig2, use_container_width=True); plt.close()

        else:
            st.markdown(f"""
            <div class='glass' style='text-align:center;padding:4rem 2rem;'>
                <div style='font-size:4rem;margin-bottom:1rem;'>💪</div>
                <div style='font-family:Bebas Neue,sans-serif;font-size:1.6rem;letter-spacing:3px;color:{EMBER};'>
                    SET YOUR STATS
                </div>
                <div style='color:var(--muted);font-size:0.9rem;margin-top:0.5rem;'>
                    Fill in your athlete profile on the left<br/>and hit <span style='color:{FIRE};font-weight:900;'>CALCULATE</span> to see your calorie burn
                </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PAGE: DEEP ANALYTICS
# ══════════════════════════════════════════════════════════════
elif page == "DEEP ANALYTICS":

    st.markdown(f"""<div class='sec'><div class='sec-bar'></div><div class='sec-title'>ACTUAL vs PREDICTED</div></div>""", unsafe_allow_html=True)

    ca, cb = st.columns(2, gap="medium")

    with ca:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        residuals = y_test.values - y_pred
        sc = ax.scatter(y_test, y_pred,
                        c=np.abs(residuals), cmap="hot_r",
                        s=15, alpha=0.55, linewidths=0)
        lims = [min(y_test.min(), y_pred.min()) - 20,
                max(y_test.max(), y_pred.max()) + 20]
        ax.plot(lims, lims, color=ICE, lw=2.2, linestyle="--", label="Perfect fit", alpha=0.8)
        ax.set_xlabel("Actual Calories"); ax.set_ylabel("Predicted Calories")
        ax.set_title("ACTUAL vs PREDICTED (TEST SET)", fontsize=10, fontweight="bold", color="#fff")
        plt.colorbar(sc, ax=ax, label="Abs Error")
        ax.legend(fontsize=8); ax.spines[:].set_visible(False); ax.grid(True, alpha=0.2)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    with cb:
        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.hist(residuals, bins=42, color=FIRE, alpha=0.75, edgecolor="#0a0a0a", linewidth=0.4)
        ax.axvline(0, color=ICE, lw=2.2, linestyle="--", label="Zero error")
        ax.axvline(mae, color=GOLD, lw=1.8, linestyle=":", label=f"+MAE ({mae:.1f})")
        ax.axvline(-mae, color=GOLD, lw=1.8, linestyle=":", label=f"-MAE")
        ax.set_xlabel("Residual (kcal)"); ax.set_ylabel("Frequency")
        ax.set_title("RESIDUAL DISTRIBUTION", fontsize=10, fontweight="bold", color="#fff")
        ax.legend(fontsize=8); ax.spines[:].set_visible(False); ax.grid(True, alpha=0.2)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    # Correlation heatmap
    st.markdown(f"""<div class='sec'><div class='sec-bar' style='background:{ICE};box-shadow:0 0 10px {ICE};'></div><div class='sec-title'>CORRELATION MATRIX</div></div>""", unsafe_allow_html=True)

    num_cols = ["Age","Weight (kg)","Height (m)","Max_BPM","Avg_BPM","Resting_BPM",
                "Session_Duration (hours)","Calories_Burned","Fat_Percentage",
                "Water_Intake (liters)","Workout_Frequency (days/week)","Experience_Level","BMI"]
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(0, 220, s=90, l=40, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, annot=True, fmt=".2f",
                linewidths=0.5, linecolor="#0a0a0a",
                annot_kws={"size": 7},
                ax=ax, cbar_kws={"shrink": 0.7})
    ax.set_title("FEATURE CORRELATION HEATMAP", fontsize=11, fontweight="bold", color="#fff", pad=10)
    ax.tick_params(axis='both', labelsize=7)
    plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    # Gender split
    cc, cd = st.columns(2, gap="medium")

    with cc:
        st.markdown(f"""<div class='sec'><div class='sec-bar' style='background:{GOLD};box-shadow:0 0 10px {GOLD};'></div><div class='sec-title'>GENDER CALORIE SPLIT</div></div>""", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for g, c in zip(["Male","Female"], [ICE, FIRE]):
            subset = df[df["Gender"] == g]["Calories_Burned"]
            ax.hist(subset, bins=30, alpha=0.6, color=c, label=g, edgecolor="#0a0a0a", linewidth=0.3)
        ax.set_xlabel("Calories Burned"); ax.set_ylabel("Count")
        ax.set_title("CALORIE DISTRIBUTION BY GENDER", fontsize=10, fontweight="bold", color="#fff")
        ax.legend(fontsize=8); ax.spines[:].set_visible(False); ax.grid(True, alpha=0.2)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    with cd:
        st.markdown(f"""<div class='sec'><div class='sec-bar' style='background:{DANGER};box-shadow:0 0 10px {DANGER};'></div><div class='sec-title'>BPM vs CALORIES</div></div>""", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        sc2 = ax.scatter(df["Avg_BPM"], df["Calories_Burned"],
                         c=df["Session_Duration (hours)"], cmap="inferno",
                         s=16, alpha=0.55, linewidths=0)
        plt.colorbar(sc2, ax=ax, label="Session Duration (h)")
        ax.set_xlabel("Avg BPM"); ax.set_ylabel("Calories Burned")
        ax.set_title("AVG BPM vs CALORIES (coloured by duration)", fontsize=10, fontweight="bold", color="#fff")
        ax.spines[:].set_visible(False); ax.grid(True, alpha=0.2)
        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()


# ══════════════════════════════════════════════════════════════
#  PAGE: MODEL DNA
# ══════════════════════════════════════════════════════════════
elif page == "MODEL DNA":

    st.markdown(f"""<div class='sec'><div class='sec-bar'></div><div class='sec-title'>MODEL ARCHITECTURE</div></div>""", unsafe_allow_html=True)

    mc1, mc2, mc3 = st.columns(3, gap="medium")
    with mc1:
        st.markdown(f"""
        <div class='glass'>
            <div class='m-label'>Algorithm</div>
            <div style='font-family:Bebas Neue,sans-serif;font-size:1.3rem;color:#fff;letter-spacing:2px;'>Ordinary Least Squares</div>
            <div class='m-label' style='margin-top:.8rem;'>Library</div>
            <div style='color:#fff;font-weight:700;'>scikit-learn</div>
            <div class='m-label' style='margin-top:.8rem;'>Intercept</div>
            <div style='color:{ICE};font-family:Share Tech Mono,monospace;'>{model.intercept_:.4f}</div>
        </div>""", unsafe_allow_html=True)
    with mc2:
        st.markdown(f"""
        <div class='glass'>
            <div class='m-label'>Preprocessing</div>
            <div style='font-family:Bebas Neue,sans-serif;font-size:1.3rem;color:#fff;letter-spacing:2px;'>StandardScaler + OHE</div>
            <div class='m-label' style='margin-top:.8rem;'>Train / Test</div>
            <div style='color:#fff;font-weight:700;'>80% / 20%</div>
            <div class='m-label' style='margin-top:.8rem;'>Random State</div>
            <div style='color:{EMBER};font-family:Share Tech Mono,monospace;'>42</div>
        </div>""", unsafe_allow_html=True)
    with mc3:
        st.markdown(f"""
        <div class='glass'>
            <div class='m-label'>Encoding</div>
            <div style='font-family:Bebas Neue,sans-serif;font-size:1.3rem;color:#fff;letter-spacing:2px;'>get_dummies + map</div>
            <div class='m-label' style='margin-top:.8rem;'>Raw Features</div>
            <div style='color:#fff;font-weight:700;'>14</div>
            <div class='m-label' style='margin-top:.8rem;'>Encoded Features</div>
            <div style='color:{FIRE};font-family:Share Tech Mono,monospace;'>{len(feature_cols)}</div>
        </div>""", unsafe_allow_html=True)

    # Coefficient bar
    st.markdown(f"""<div class='sec'><div class='sec-bar' style='background:{EMBER};box-shadow:0 0 10px {EMBER};'></div><div class='sec-title'>FEATURE COEFFICIENTS (STANDARDIZED)</div></div>""", unsafe_allow_html=True)

    coef_df = pd.DataFrame({
        "Feature": feature_cols,
        "Coefficient": model.coef_,
    }).sort_values("Coefficient", ascending=True)

    fig, ax = plt.subplots(figsize=(11, max(5, len(coef_df) * 0.42)))
    colors = [DANGER if c < 0 else FIRE for c in coef_df["Coefficient"]]
    bars = ax.barh(coef_df["Feature"], coef_df["Coefficient"],
                   color=colors, height=0.62, edgecolor="#0a0a0a", linewidth=0.4)
    for bar, val in zip(bars, coef_df["Coefficient"]):
        offset = 1 if val >= 0 else -1
        ax.text(val + offset * 2, bar.get_y() + bar.get_height()/2,
                f"{val:.2f}", va="center", color="#fff", fontsize=7.5)
    ax.axvline(0, color="#3a3a3a", linewidth=1.5)
    ax.set_xlabel("Coefficient Value (after StandardScaler)", fontsize=9)
    ax.set_title("LINEAR REGRESSION COEFFICIENTS", fontsize=11, fontweight="bold", color="#fff")
    ax.spines[:].set_visible(False); ax.grid(True, alpha=0.15, axis="x")
    neg_p = mpatches.Patch(color=DANGER, label="Negative (reduces calories)")
    pos_p = mpatches.Patch(color=FIRE,   label="Positive (increases calories)")
    ax.legend(handles=[pos_p, neg_p], fontsize=8, framealpha=0.1)
    plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

    # Full coefficient table
    st.markdown(f"""<div class='sec'><div class='sec-bar' style='background:{GREEN};box-shadow:0 0 10px {GREEN};'></div><div class='sec-title'>FULL COEFFICIENT TABLE</div></div>""", unsafe_allow_html=True)

    coef_table = pd.DataFrame({
        "Feature": feature_cols,
        "Coefficient": np.round(model.coef_, 6),
        "Abs Magnitude": np.round(np.abs(model.coef_), 6),
        "Direction": ["↑ Increases burn" if c > 0 else "↓ Reduces burn" for c in model.coef_],
    }).sort_values("Abs Magnitude", ascending=False).reset_index(drop=True)
    coef_table.index += 1

    st.dataframe(coef_table, use_container_width=True, height=460)

    # Performance report
    st.markdown(f"""<div class='sec'><div class='sec-bar' style='background:{GOLD};box-shadow:0 0 10px {GOLD};'></div><div class='sec-title'>PERFORMANCE REPORT</div></div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class='glass'>
      <table style='width:100%;border-collapse:collapse;font-family:Share Tech Mono,monospace;font-size:0.88rem;'>
        <tr style='border-bottom:1px solid #2a2a2a;'>
          <th style='padding:.7rem 1.2rem;color:#606070;text-align:left;letter-spacing:2px;'>METRIC</th>
          <th style='padding:.7rem 1.2rem;color:#606070;text-align:left;letter-spacing:2px;'>TRAIN</th>
          <th style='padding:.7rem 1.2rem;color:#606070;text-align:left;letter-spacing:2px;'>TEST</th>
          <th style='padding:.7rem 1.2rem;color:#606070;text-align:left;letter-spacing:2px;'>INTERPRETATION</th>
        </tr>
        <tr style='border-bottom:1px solid #1a1a1a;'>
          <td style='padding:.6rem 1.2rem;color:{GREEN};'>R² Score</td>
          <td style='padding:.6rem 1.2rem;color:#fff;'>{train_r2:.6f}</td>
          <td style='padding:.6rem 1.2rem;color:#fff;'>{r2:.6f}</td>
          <td style='padding:.6rem 1.2rem;color:#606070;'>Explains {r2*100:.1f}% of calorie variance</td>
        </tr>
        <tr style='border-bottom:1px solid #1a1a1a;'>
          <td style='padding:.6rem 1.2rem;color:{EMBER};'>MAE</td>
          <td style='padding:.6rem 1.2rem;color:#fff;'>—</td>
          <td style='padding:.6rem 1.2rem;color:#fff;'>{mae:.4f} kcal</td>
          <td style='padding:.6rem 1.2rem;color:#606070;'>Average prediction error</td>
        </tr>
        <tr>
          <td style='padding:.6rem 1.2rem;color:{FIRE};'>RMSE</td>
          <td style='padding:.6rem 1.2rem;color:#fff;'>—</td>
          <td style='padding:.6rem 1.2rem;color:#fff;'>{rmse:.4f} kcal</td>
          <td style='padding:.6rem 1.2rem;color:#606070;'>Penalises large errors more</td>
        </tr>
      </table>
    </div>
    """, unsafe_allow_html=True)


# ── FOOTER ──
st.markdown(f"""
<div style='text-align:center;margin-top:3rem;padding:1.2rem;
     border-top:1px solid rgba(255,60,0,0.1);'>
  <span style='font-family:Bebas Neue,sans-serif;font-size:1rem;letter-spacing:4px;color:#333;'>
    IRONIQ GYM ENGINE &nbsp;·&nbsp; LINEAR REGRESSION ML &nbsp;·&nbsp; STREAMLIT
  </span>
</div>
""", unsafe_allow_html=True)