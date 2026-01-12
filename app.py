# ==============================================================================
# PROFESSIONAL STATS DASHBOARD | DARK THEME
# DEVELOPED BY: Ahmad Sid
# VERSION: FINAL (EXAM READY)
# ==============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
import os

# ==============================================================================
# PAGE CONFIG
# ==============================================================================
st.set_page_config(
    page_title="Professional Stats Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# DARK THEME (NO BLUE)
# ==============================================================================
st.markdown("""
<style>
body { background:#0E1117; color:#E5E7EB; }
h1,h2,h3 { color:#FFFFFF; }
.stButton>button {
    background:#1F2937;
    color:#E5E7EB;
    border-radius:8px;
}
div[data-testid="stMetric"] {
    background:#1F2937;
    padding:15px;
    border-radius:12px;
}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# SESSION STATE
# ==============================================================================
if "df" not in st.session_state:
    st.session_state.df = pd.DataFrame()

# ==============================================================================
# SIDEBAR
# ==============================================================================
st.sidebar.title("📌 Navigation")
pages = [
    "Overview",
    "Data Transformation",
    "Data Visualization",
    "Professional Insights",
    "Forecasting & Trends",
    "My CV"
]
page = st.sidebar.radio("Select Page", pages)

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def load_dataset(file):
    df = pd.read_csv(file)
    st.session_state.df = df
    return df

def kpi_metrics(df):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", df.isnull().sum().sum())
    c4.metric("Numeric Columns", df.select_dtypes(include=np.number).shape[1])

# ==============================================================================
# OVERVIEW
# ==============================================================================
if page == "Overview":
    st.title("📊 Dataset Overview")

    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])
    if uploaded_file:
        df = load_dataset(uploaded_file)
        st.success("Dataset Loaded Successfully")
        st.dataframe(df.head())
        kpi_metrics(df)

# ==============================================================================
# DATA TRANSFORMATION
# ==============================================================================
elif page == "Data Transformation":
    st.title("🔄 Data Transformation")
    df = st.session_state.df

    if df.empty:
        st.warning("Upload dataset first")
    else:
        num_cols = df.select_dtypes(include=np.number).columns
        col = st.selectbox("Select Column", num_cols)
        transform = st.selectbox(
            "Transformation",
            ["None", "Log", "Square Root", "Standardization", "Normalization"]
        )

        df_t = df.copy()
        if transform == "Log":
            df_t[col] = np.log1p(df_t[col])
        elif transform == "Square Root":
            df_t[col] = np.sqrt(df_t[col])
        elif transform == "Standardization":
            df_t[col] = (df_t[col]-df_t[col].mean())/df_t[col].std()
        elif transform == "Normalization":
            df_t[col] = (df_t[col]-df_t[col].min())/(df_t[col].max()-df_t[col].min())

        st.dataframe(df_t.head())
        fig = px.histogram(df_t, x=col)
        st.plotly_chart(fig, use_container_width=True)

# ==============================================================================
# DATA VISUALIZATION
# ==============================================================================
elif page == "Data Visualization":
    st.title("📈 Data Visualization")
    df = st.session_state.df

    if df.empty:
        st.warning("Upload dataset first")
    else:
        num_cols = df.select_dtypes(include=np.number).columns
        chart = st.selectbox("Chart Type", ["Correlation", "Box", "Scatter"])

        if chart == "Correlation":
            fig = px.imshow(df[num_cols].corr(), text_auto=True)
            st.plotly_chart(fig, use_container_width=True)

        elif chart == "Box":
            col = st.selectbox("Select Column", num_cols)
            fig = px.box(df, y=col)
            st.plotly_chart(fig, use_container_width=True)

        elif chart == "Scatter":
            x = st.selectbox("X", num_cols)
            y = st.selectbox("Y", num_cols)
            fig = px.scatter(df, x=x, y=y)
            st.plotly_chart(fig, use_container_width=True)

# ==============================================================================
# PROFESSIONAL INSIGHTS
# ==============================================================================
elif page == "Professional Insights":
    st.title("💡 Professional Insights")
    df = st.session_state.df

    if df.empty:
        st.warning("Upload dataset first")
    else:
        col = st.selectbox("Outlier Column", df.select_dtypes(include=np.number).columns)
        model = IsolationForest(contamination=0.05)
        outliers = model.fit_predict(df[[col]].fillna(0))
        st.metric("Outliers Detected", list(outliers).count(-1))
        st.plotly_chart(px.box(df, y=col, points="all"))

# ==============================================================================
# FORECASTING
# ==============================================================================
elif page == "Forecasting & Trends":
    st.title("🔮 Forecasting & Trends")
    df = st.session_state.df

    if df.empty:
        st.warning("Upload dataset first")
    else:
        col = st.selectbox("Select Column", df.select_dtypes(include=np.number).columns)
        window = st.slider("Moving Average Window", 2, 15, 3)

        ma = df[col].rolling(window).mean()
        x = np.arange(len(df[col]))
        slope, intercept = np.polyfit(x, df[col], 1)
        trend = slope*x + intercept

        fig = go.Figure()
        fig.add_trace(go.Scatter(y=df[col], name="Original"))
        fig.add_trace(go.Scatter(y=ma, name="Moving Average"))
        fig.add_trace(go.Scatter(y=trend, name="Trend Line"))
        st.plotly_chart(fig, use_container_width=True)

# ==============================================================================
# MY CV (IMAGE FROM www FOLDER)
# ==============================================================================
elif page == "My CV":
    st.title("👤 Professional CV")

    PHOTO_PATH = "www/profile.jpg"
    ALT_PHOTO_PATH = "www/profile.jpeg"

    col1, col2 = st.columns([1, 3])

    with col1:
        if os.path.exists(PHOTO_PATH):
            st.image(PHOTO_PATH, width=160)
        elif os.path.exists(ALT_PHOTO_PATH):
            st.image(ALT_PHOTO_PATH, width=160)
        else:
            st.warning("Profile image not found in www folder")

    with col2:
        st.markdown("""
        <div style="background:#111827;padding:15px;border-radius:12px">
            <h2>Ahmad Sid</h2>
            <p><b>BS Statistics (Data Science)</b></p>
            <p>📧 ahmad@example.com</p>
            <p>📞 +92-XXX-XXXXXXX</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Skills")
    st.markdown("- Python\n- Statistical Analysis\n- Data Visualization\n- Streamlit")

    st.markdown("### Projects")
    st.markdown("- Professional Statistics Dashboard\n- Forecasting & Trend Analysis")
