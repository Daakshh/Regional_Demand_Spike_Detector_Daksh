# app.py - Regional Demand Spike Detector (Final dashboard: State -> District -> Month)
import streamlit as st
import pandas as pd
import numpy as np
import random
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
import plotly.express as px
import plotly.graph_objects as go
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
import io, zipfile

# ---------------- Config ----------------
st.set_page_config(layout="wide", page_title="Regional Demand Spike Detector", initial_sidebar_state="expanded")
DATA_DEFAULT = Path("data/pan_india_district_agri_4yrs.csv")   # if you used the large CSV provided earlier
DATA_FALLBACK = Path("data/regional_agri_4yrs.csv")            # older name fallback
SPIKE_MODEL = Path("models/spike_model.pkl")
DEMAND_MODEL = Path("models/demand_model.pkl")
Path("data").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

# ---------- small CSS for nicer look ----------
st.markdown("""
    <style>
    .stApp { font-family: "Segoe UI", Roboto, Arial, sans-serif; background-color: #0f1720; color: #e6eef8; }
    .block-title { font-size:22px; font-weight:600; margin:8px 0px; }
    .card { background:#0b1420; border-radius:8px; padding:12px; box-shadow: 0 2px 6px rgba(0,0,0,0.4); }
    .metric-box { background:#081018; padding:10px; border-radius:8px; }
    </style>
""", unsafe_allow_html=True)

# ---------- Helper: safe predict_proba ----------
def safe_proba(model, X):
    """Return probability of class 1 (spike). If class 1 missing, return 0."""
    probs = model.predict_proba(X)[0]
    classes = list(model.classes_)
    if 1 in classes:
        return float(probs[classes.index(1)])
    else:
        return 0.0

# ---------- Load or ask upload ----------
st.sidebar.header("Data options")
uploaded = st.sidebar.file_uploader("Upload CSV (date,state,district,crop,demand)", type=["csv","zip"])
use_default = st.sidebar.checkbox("Use default large dataset if available", value=True)

# handle zip upload containing csv
if uploaded is not None and uploaded.name.lower().endswith(".zip"):
    with zipfile.ZipFile(io.BytesIO(uploaded.read())) as z:
        # try to find a csv inside
        csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if csv_names:
            csv_bytes = z.read(csv_names[0])
            df = pd.read_csv(io.BytesIO(csv_bytes), parse_dates=["date"])
        else:
            st.sidebar.error("ZIP does not contain a CSV.")
            st.stop()
elif uploaded is not None:
    # direct CSV upload
    df = pd.read_csv(io.BytesIO(uploaded.read()), parse_dates=["date"])
else:
    # try default file paths
    if use_default and DATA_DEFAULT.exists():
        df = pd.read_csv(DATA_DEFAULT, parse_dates=["date"])
    elif use_default and DATA_FALLBACK.exists():
        df = pd.read_csv(DATA_FALLBACK, parse_dates=["date"])
    else:
        # dataset not provided: ask to generate small synthetic sample (not huge)
        st.sidebar.info("No dataset found. You can upload a CSV, or place the large CSV at data/ folder.")
        # create a small sample so UI doesn't break (only if nothing exists)
        sample_rows = [
            ("2024-01-01","Uttar Pradesh","UttarPradesh_Dist1","Wheat",120),
            ("2024-02-01","Uttar Pradesh","UttarPradesh_Dist1","Wheat",150),
            ("2024-03-01","Uttar Pradesh","UttarPradesh_Dist1","Rice",200),
            ("2024-04-01","Uttar Pradesh","UttarPradesh_Dist1","Rice",180),
            ("2024-01-01","Punjab","Punjab_Dist1","Wheat",110),
            ("2024-02-01","Punjab","Punjab_Dist1","Rice",130),
        ]
        df = pd.DataFrame(sample_rows, columns=["date","state","district","crop","demand"])
        df['date'] = pd.to_datetime(df['date'])

# ---------- Validate and normalize ----------
required = {"date","state","district","crop","demand"}
if not required.issubset(set(df.columns)):
    st.error(f"Uploaded/loaded CSV must contain columns: {required}. Found: {list(df.columns)}")
    st.stop()

df['state'] = df['state'].astype(str).str.strip()
df['district'] = df['district'].astype(str).str.strip()
df['crop'] = df['crop'].astype(str).str.strip()
df['demand'] = pd.to_numeric(df['demand'], errors='coerce')
df = df.dropna(subset=['date','state','district','crop','demand'])
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df = df.dropna(subset=['date'])

# ---------- Sidebar controls ----------
st.sidebar.markdown("---")
st.sidebar.header("Detection settings")
agg_choice = st.sidebar.selectbox("Aggregation period (for modeling)", ["M - monthly", "W - weekly"], index=0)
agg_freq = 'M' if agg_choice.startswith('M') else 'W'
z_thresh = st.sidebar.slider("Z-score threshold (rule-based)", 1.5, 5.0, 2.8, 0.1)
multiplier = st.sidebar.slider("Min multiplier vs mean (rule-based)", 1.0, 3.0, 1.2, 0.1)
st.sidebar.markdown("---")
st.sidebar.caption("Tip: use monthly aggregation for large datasets, lower z for demo visibility.")

# ---------- UI layout header ----------
st.markdown("<div class='block-title'>🌾 Regional Demand Spike Detector — Pro</div>", unsafe_allow_html=True)
st.markdown("Select **State → District → Month**. App ranks crops by predicted spike probability for the selected month and district.")

left_col, right_col = st.columns([1,1])

# ---------- selectors ----------
with left_col:
    states = sorted(df['state'].unique().tolist())
    state_sel = st.selectbox("Select State", ["(select)"] + states)
    if state_sel == "(select)":
        st.info("Choose a state to continue.")
        st.stop()
    districts = sorted(df[df['state']==state_sel]['district'].unique().tolist())
    district_sel = st.selectbox("Select District", ["(all)"] + districts)
    months = ["January","February","March","April","May","June","July","August","September","October","November","December"]
    month_sel = st.selectbox("Select Month (for prediction)", ["(select)"] + months)
    if month_sel == "(select)":
        st.info("Choose a month to see recommendations.")
        st.stop()

# convert month to integer
month_idx = months.index(month_sel) + 1

# ---------- Subset data for region/district ----------
if district_sel == "(all)":
    df_region = df[df['state']==state_sel].copy()
else:
    df_region = df[(df['state']==state_sel) & (df['district']==district_sel)].copy()

if df_region.empty:
    st.warning("No data for selected state/district. Try different selection or upload a dataset with more rows.")
    st.stop()

# ---------- Aggregate to period (monthly/weekly) ----------
grp = df_region.groupby(['state','district','crop', pd.Grouper(key='date', freq=agg_freq)])['demand'].sum().reset_index()
grp = grp.sort_values(['state','district','crop','date'])
# compute historical stats per series
grp['mean_hist'] = grp.groupby(['state','district','crop'])['demand'].transform('mean')
grp['std_hist'] = grp.groupby(['state','district','crop'])['demand'].transform('std').replace(0,1e-9)
grp['zscore'] = (grp['demand'] - grp['mean_hist'])/grp['std_hist']
# prepare lags/features
grp['lag1'] = grp.groupby(['state','district','crop'])['demand'].shift(1)
grp['lag3'] = grp.groupby(['state','district','crop'])['demand'].shift(3)
grp['rolling_mean3'] = grp.groupby(['state','district','crop'])['demand'].transform(lambda x: x.rolling(3, min_periods=1).mean())
grp['month'] = grp['date'].dt.month

# ---------- Label spikes rule-based (for training & fallback) ----------
grp['is_spike_rule'] = ((grp['zscore'] > z_thresh) & (grp['demand'] > multiplier * grp['mean_hist'])).astype(int)

# ---------- Train models if missing (small training on full dataset) ----------
def train_and_save_models(full_df):
    st.info("Training models (this may take 1-3 minutes depending on data size)...")
    # aggregate globally to chosen freq
    G = full_df.groupby(['state','district','crop', pd.Grouper(key='date', freq=agg_freq)])['demand'].sum().reset_index()
    G = G.sort_values(['state','district','crop','date'])
    G['lag1'] = G.groupby(['state','district','crop'])['demand'].shift(1)
    G['lag3'] = G.groupby(['state','district','crop'])['demand'].shift(3)
    G['rolling_mean3'] = G.groupby(['state','district','crop'])['demand'].transform(lambda x: x.rolling(3,1).mean())
    G['month'] = G['date'].dt.month
    G['mean_hist'] = G.groupby(['state','district','crop'])['demand'].transform('mean')
    G['std_hist'] = G.groupby(['state','district','crop'])['demand'].transform('std').replace(0,1e-9)
    G['zscore'] = (G['demand'] - G['mean_hist'])/G['std_hist']
    G['is_spike'] = ((G['zscore'] > z_thresh) & (G['demand'] > multiplier * G['mean_hist'])).astype(int)
    G = G.dropna()
    if G.empty:
        st.warning("Not enough aggregated rows to train models.")
        return None, None
    features = ['demand','lag1','lag3','rolling_mean3','month']
    X = G[features].fillna(0)
    y = G['is_spike']
    # classifier
    clf = RandomForestClassifier(n_estimators=150, class_weight='balanced', random_state=42, n_jobs=-1)
    clf.fit(X, y)
    joblib.dump(clf, SPIKE_MODEL)
    # regression (predict next period demand)
    G['target_next'] = G.groupby(['state','district','crop'])['demand'].shift(-1)
    Gr = G.dropna(subset=['target_next'])
    if Gr.shape[0] > 50:
        Xr = Gr[features].fillna(0)
        yr = Gr['target_next']
        rfr = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
        rfr.fit(Xr, yr)
        joblib.dump(rfr, DEMAND_MODEL)
    else:
        rfr = None
    st.success("Models trained and saved.")
    return clf, rfr

# Check models: load or train
clf_model = None
rfr_model = None
if SPIKE_MODEL.exists():
    try:
        clf_model = joblib.load(SPIKE_MODEL)
    except Exception:
        clf_model = None
if DEMAND_MODEL.exists():
    try:
        rfr_model = joblib.load(DEMAND_MODEL)
    except Exception:
        rfr_model = None

if clf_model is None:
    # train on the whole df (note: large data -> slow)
    clf_model, rfr_model = train_and_save_models(df)
    # try load again if saved
    if SPIKE_MODEL.exists() and clf_model is None:
        clf_model = joblib.load(SPIKE_MODEL)
    if DEMAND_MODEL.exists() and rfr_model is None:
        rfr_model = joblib.load(DEMAND_MODEL)

# ---------- Prepare per-crop prediction for selected month ----------
crops = sorted(grp['crop'].unique().tolist())
pred_rows = []
features = ['demand','lag1','lag3','rolling_mean3','month']
for c in crops:
    ser = grp[grp['crop']==c].sort_values('date')
    if ser.empty: 
        continue
    # take last available period for series to build features
    last = ser.dropna(subset=['lag1','lag3']).tail(1)
    if last.empty:
        # skip if not enough history
        continue
    last = last.iloc[0]
    Xvec = pd.DataFrame([[last['demand'], last['lag1'], last['lag3'], last['rolling_mean3'], month_idx]], columns=features).fillna(0)
    # predicted demand next period (if model exists)
    if rfr_model is not None:
        try:
            pred_d = float(rfr_model.predict(Xvec)[0])
        except Exception:
            pred_d = float(last['demand'])
    else:
        pred_d = float(last['demand'])
    # spike prob safe
    if clf_model is not None:
        try:
            prob = safe_proba(clf_model, Xvec)
        except Exception:
            prob = 0.0
    else:
        # fallback to rule-based: compute zscore for that month historically
        prob = float(1.0 if last['zscore'] > z_thresh and last['demand'] > multiplier*last['mean_hist'] else 0.0)
    pred_rows.append((c, pred_d, prob, last['mean_hist']))

if not pred_rows:
    st.warning("Not enough series with history to compute predictions for crops in this region/district.")
    st.stop()

pred_df = pd.DataFrame(pred_rows, columns=['crop','predicted_demand','spike_prob','mean_hist'])
pred_df['score'] = pred_df['spike_prob'] * (pred_df['predicted_demand'] / (pred_df['mean_hist'].replace(0,1)))
pred_df = pred_df.sort_values('score', ascending=False).reset_index(drop=True)

# ---------- Dashboard outputs ----------
with right_col:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader(f"Top crop recommendations for {month_sel} in {district_sel if district_sel!='(all)' else state_sel}")
    st.write("Ranked by spike probability × expected uplift")
    st.dataframe(pred_df[['crop','predicted_demand','spike_prob']].head(10).style.format({'predicted_demand':'{:.0f}','spike_prob':'{:.2f}'}))
    st.download_button("Download full predictions (CSV)", data=pred_df.to_csv(index=False).encode('utf-8'), file_name=f"predictions_{state_sel}_{district_sel}_{month_sel}.csv")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")

# Charts row
chart1, chart2 = st.columns([1,1.2])
with chart1:
    st.subheader("Spike probability by crop")
    fig_bar = px.bar(pred_df.sort_values('spike_prob', ascending=False), x='crop', y='spike_prob',
                     labels={'spike_prob':'Spike probability','crop':'Crop'}, height=420)
    fig_bar.update_layout(margin=dict(l=20,r=20,t=30,b=20), template='plotly_dark')
    st.plotly_chart(fig_bar, use_container_width=True)

with chart2:
    st.subheader("Top 2 crop demand history & predicted next")
    top2 = pred_df.head(2)['crop'].tolist()
    if top2:
        fig = go.Figure()
        for c in top2:
            s = grp[grp['crop']==c].sort_values('date')
            fig.add_trace(go.Scatter(x=s['date'], y=s['demand'], mode='lines+markers', name=f"{c} demand"))
        # predicted markers for month: place them at end-of-month date
        # approximate a date for the predicted month: pick last year's month-end or last available + offset
        last_date = grp['date'].max()
        # build a marker date roughly at last_date + 30 days
        marker_date = last_date + pd.Timedelta(days=30)
        for i,c in enumerate(top2):
            pred_val = pred_df.loc[pred_df['crop']==c,'predicted_demand'].values[0]
            fig.add_trace(go.Scatter(x=[marker_date], y=[pred_val], mode='markers+text', text=[f"Pred {c}"], textposition="top center",
                                     marker=dict(size=10)))
        fig.update_layout(height=420, template='plotly_dark', margin=dict(l=20,r=20,t=30,b=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No top crops to display history for.")

st.markdown("---")
st.subheader("Geographic view (heatmap of detected historical spikes in this state)")
# map all spikes in the entire dataset (rule-based)
# quick centroid mapping for states (approx)
STATE_CENTROIDS = {
 "Uttar Pradesh": (26.8,80.9),"Punjab": (30.9,75.8),"Haryana": (29.0,76.9),"Maharashtra": (19.8,75.3),
 "Bihar": (25.5,85.0),"Karnataka": (15.3,76.4),"Kerala": (10.8,76.6),"Gujarat": (22.3,71.6),
 "Rajasthan": (26.9,73.0),"Tamil Nadu": (11.0,78.7),"West Bengal": (22.7,88.4),"Odisha": (20.8,85.8),
 "Telangana": (18.0,79.5),"Madhya Pradesh": (22.8,78.1),"Assam": (26.2,92.9)
}

# build spikes in region (rule-based over grp)
spike_points=[]
spikes_all = grp[(grp['zscore']>z_thresh) & (grp['demand'] > multiplier * grp['mean_hist'])]
for _, r in spikes_all.iterrows():
    st_name = r['state']
    if st_name in STATE_CENTROIDS:
        lat, lon = STATE_CENTROIDS[st_name]
        spike_points.append([lat, lon, float(abs(r['zscore']))])

m = folium.Map(location=[23.0,78.0], zoom_start=5, tiles='Cartodb Positron')
if spike_points:
    HeatMap(spike_points, radius=18, blur=10).add_to(m)
# highlight chosen district/state centroid if known
if district_sel != "(all)":
    # district centroid not available; highlight state centroid
    if state_sel in STATE_CENTROIDS:
        lat, lon = STATE_CENTROIDS[state_sel]
        folium.CircleMarker(location=(lat, lon), radius=10, color='red', fill=True, popup=f"{state_sel} (selected)").add_to(m)
st_folium(m, width=1000, height=450)

st.markdown("---")
st.subheader("Final summary")
topk = pred_df.head(3)
summary_lines = []
for _, row in topk.iterrows():
    summary_lines.append(f"- {row['crop']}: predicted demand ≈ {row['predicted_demand']:.0f}, spike probability {row['spike_prob']:.2f}")
st.write(f"For **{district_sel if district_sel!='(all)' else state_sel}** in **{month_sel}** the top recommended crops are:")
st.write("\n".join(summary_lines))

st.markdown("**Notes & next steps:** Use a real dataset upload for best results. You can tune Z-score and multiplier in the sidebar. Models are trained automatically (can take time for huge datasets).")
