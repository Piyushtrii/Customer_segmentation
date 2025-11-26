# app_rastelli_segmentation.py
import streamlit as st
st.set_page_config(page_title="Rastelli Customer Segmentation", layout="wide", initial_sidebar_state="expanded")

import os
import io
import joblib
import numpy as np
import pandas as pd
from math import pi
from datetime import timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# Optional dimensionality reductions
try:
    import umap
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

try:
    from sklearn.manifold import TSNE
    HAS_TSNE = True
except Exception:
    HAS_TSNE = False

# ---------- CONFIG ----------
DEFAULT_DATA_PATH = "/mnt/data/rastelli_customer_segmentation_10000.csv"
# ---------- HELPERS ----------

def make_unique_columns(columns):
    counts = {}
    new_cols = []
    for c in columns:
        if c in counts:
            counts[c] += 1
            new_name = f"{c}_{counts[c]}"
            while new_name in counts:
                counts[c] += 1
                new_name = f"{c}_{counts[c]}"
            counts[new_name] = 0
            new_cols.append(new_name)
        else:
            counts[c] = 0
            new_cols.append(c)
    return new_cols

@st.cache_data(show_spinner=False)
def safe_read_csv_cached(path_or_file):
    """Read CSV from path or uploaded file-like; set low_memory=False to avoid dtype issues."""
    if hasattr(path_or_file, "read"):
        df = pd.read_csv(path_or_file, low_memory=False)
    else:
        df = pd.read_csv(path_or_file, low_memory=False)
    df.columns = make_unique_columns(list(df.columns))
    return df

@st.cache_data(show_spinner=False)
def feature_engineer(df):
    """Add a few commonly useful features for segmentation."""
    df = df.copy()
    # tenure in years
    if "tenure_days" in df.columns:
        df["tenure_years"] = df["tenure_days"] / 365.0
    # order density (kg per year)
    if "annual_order_kg" in df.columns:
        df["kg_per_tenure_year"] = df["annual_order_kg"] / (df.get("tenure_years", 1) + 1e-6)
    # avg value per kg if both present
    if "avg_order_value" in df.columns and "annual_order_kg" in df.columns:
        df["value_per_kg"] = df["avg_order_value"] / (df["annual_order_kg"] / (df.get("monthly_order_frequency", 1) + 1e-6) + 1e-6)
    # binary flags for high CLV / high returns
    if "customer_lifetime_value" in df.columns:
        df["high_clv_flag"] = (df["customer_lifetime_value"] > df["customer_lifetime_value"].median()).astype(int)
    if "return_rate" in df.columns:
        df["high_return_flag"] = (df["return_rate"] > df["return_rate"].median()).astype(int)
    df.columns = make_unique_columns(df.columns)
    return df

@st.cache_data(show_spinner=False)
def fit_scaler(X):
    s = StandardScaler()
    return s.fit(X)

@st.cache_data(show_spinner=False)
def fit_pca(X, n_comp):
    p = PCA(n_components=n_comp, random_state=42)
    return p.fit(X)

@st.cache_data(show_spinner=False)
def compute_kmeans(X, n_clusters, n_init=30):
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=n_init)
    km.fit(X)
    return km

def compute_cluster_centers(kmeans, scaler=None, pca=None, feature_cols=None):
    centers = kmeans.cluster_centers_
    centers_orig = centers
    if pca is not None:
        try:
            centers_orig = pca.inverse_transform(centers)
        except Exception:
            centers_orig = centers
    if scaler is not None:
        try:
            centers_unscaled = scaler.inverse_transform(centers_orig)
        except Exception:
            centers_unscaled = centers_orig
    else:
        centers_unscaled = centers_orig
    if feature_cols is not None:
        return pd.DataFrame(centers_unscaled, columns=feature_cols)
    return pd.DataFrame(centers_unscaled)

def radar_plot_row(center_row, feature_names, title="Cluster center (radar)"):
    N = len(feature_names)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]
    values = center_row.tolist()
    values += values[:1]
    fig = plt.figure(figsize=(5,5))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, values, linewidth=2)
    ax.fill(angles, values, alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(feature_names, fontsize=9)
    ax.set_title(title)
    plt.tight_layout()
    return fig

# ---------- UI - Sidebar ----------
st.title("Rastelli — Customer Segmentation Studio")
st.markdown("Interactive segmentation app: feature engineering, PCA/UMAP visualizations, clustering helpers, exports.")

st.sidebar.header("1) Data source")
use_default = st.sidebar.checkbox(f"Load default dataset ({os.path.basename(DEFAULT_DATA_PATH)})", value=True)
uploaded_file = st.sidebar.file_uploader("Or upload CSV (overrides default)", type=["csv"])
custom_path = st.sidebar.text_input("Or enter local CSV path (optional)", value="")

st.sidebar.markdown("---")
st.sidebar.header("2) Feature engineering & preprocessing")
do_feature_engineer = st.sidebar.checkbox("Add suggested derived features (tenure_years, kg_per_tenure_year etc.)", value=True)
impute_strategy = st.sidebar.selectbox("Numeric missing-value imputation", options=["median", "mean", "zero"], index=0)
scale_features = st.sidebar.checkbox("Scale numeric features (StandardScaler)", value=True)
apply_pca = st.sidebar.checkbox("Apply PCA before clustering (recommended)", value=True)
pca_components = st.sidebar.slider("PCA components (if applied)", 2, 8, 4)
include_dummies = st.sidebar.checkbox("Include one-hot encoded categorical variables in clustering", value=True)

st.sidebar.markdown("---")
st.sidebar.header("3) Clustering controls")
k_min, k_max = st.sidebar.slider("K range to try (Elbow + Silhouette)", 2, 12, (2,6))
sil_n_init = st.sidebar.slider("KMeans n_init (final)", 5, 50, 30)
run_button = st.sidebar.button("Run segmentation")

st.sidebar.markdown("---")
st.sidebar.header("4) Visualization options")
sample_size = st.sidebar.number_input("Max points for scatter/sample (for speed)", min_value=500, max_value=10000, value=5000, step=500)
show_parallel_coords = st.sidebar.checkbox("Show parallel coordinates (sampled)", value=True)
show_radar = st.sidebar.checkbox("Show radar plots for cluster centers", value=True)
st.sidebar.markdown("UMAP / t-SNE only if libraries are available.")
st.sidebar.caption("Tip: change selections and re-run segmentation to explore alternatives quickly.")

# ---------- LOAD DATA ----------
@st.cache_data(show_spinner=True)
def load_data(uploaded_file, use_default, default_path, custom_path):
    if uploaded_file is not None:
        df_local = safe_read_csv_cached(uploaded_file)
    elif custom_path:
        if os.path.exists(custom_path):
            df_local = safe_read_csv_cached(custom_path)
        else:
            raise FileNotFoundError("Custom path not found.")
    elif use_default and os.path.exists(default_path):
        df_local = safe_read_csv_cached(default_path)
    else:
        raise FileNotFoundError("No dataset found. Upload a CSV or enable the default dataset.")
    return df_local

try:
    df = load_data(uploaded_file, use_default, DEFAULT_DATA_PATH, custom_path)
except Exception as e:
    st.error(f"Could not load dataset: {e}")
    st.stop()

# ensure unique columns
df.columns = make_unique_columns(list(df.columns))

# show quick data snapshot
st.subheader("Dataset snapshot")
left, right = st.columns([2,1])
with left:
    st.write(f"Rows: {df.shape[0]:,} — Columns: {df.shape[1]}")
    st.dataframe(df.head(10))
with right:
    # basic categorical charts if present
    if "product_preference" in df.columns:
        vc = df["product_preference"].value_counts().reset_index()
        vc.columns = ["product_preference","count"]
        fig = px.pie(vc, names="product_preference", values="count", title="Product preference")
        st.plotly_chart(fig, use_container_width=True)
    if "customer_type" in df.columns:
        vc2 = df["customer_type"].value_counts().reset_index()
        vc2.columns = ["customer_type","count"]
        st.plotly_chart(px.bar(vc2, x="customer_type", y="count", title="Customer type counts"), use_container_width=True)

# ---------- FEATURE ENGINEERING ----------
if do_feature_engineer:
    df = feature_engineer(df)

# ---------- KPIs ----------
st.subheader("Executive KPIs")
col1, col2, col3, col4 = st.columns(4)
total_customers = df.shape[0]
avg_clv = df.get("customer_lifetime_value", pd.Series([np.nan])).mean()
avg_monthly = df.get("monthly_order_frequency", pd.Series([np.nan])).mean()
total_kg = df.get("annual_order_kg", pd.Series([0])).sum()

col1.metric("Total customers", f"{int(total_customers):,}")
col2.metric("Avg CLV", f"${avg_clv:,.0f}" if not np.isnan(avg_clv) else "N/A")
col3.metric("Avg monthly orders", f"{avg_monthly:.2f}" if not np.isnan(avg_monthly) else "N/A")
col4.metric("Total annual kg", f"{total_kg:,.0f}")

st.markdown("---")
st.subheader("Feature selection for clustering")

all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
if not all_numeric:
    st.error("No numeric columns found — at least one numeric column is required.")
    st.stop()

# suggested defaults tuned to your dataset
suggested = [c for c in ["tenure_days","tenure_years","recency_days","annual_order_kg","avg_order_value","monthly_order_frequency","return_rate","on_time_delivery_score","customer_lifetime_value","kg_per_tenure_year","value_per_kg"] if c in df.columns]
default_numeric = suggested if suggested else all_numeric[:6]
selected_numeric = st.multiselect("Numeric features to include (required)", options=all_numeric, default=default_numeric)

if len(selected_numeric) == 0:
    st.error("Select at least one numeric feature.")
    st.stop()

# categorical to one-hot
all_cats = df.select_dtypes(include=["object","category"]).columns.tolist()
selected_cats = st.multiselect("Categorical features to one-hot encode (optional)", options=all_cats, default=[c for c in ["customer_type","region","product_preference"] if c in all_cats])

# ---------- Preprocessing ----------
proc = df.copy()

# numeric imputation
for c in selected_numeric:
    if proc[c].isna().any():
        if impute_strategy == "median":
            proc[c] = proc[c].fillna(proc[c].median())
        elif impute_strategy == "mean":
            proc[c] = proc[c].fillna(proc[c].mean())
        else:
            proc[c] = proc[c].fillna(0)

# one-hot encode safely
dummies_df = None
if selected_cats:
    dummies_df = pd.get_dummies(proc[selected_cats].astype(str), prefix=selected_cats, drop_first=True)
    dummies_df.columns = make_unique_columns(list(dummies_df.columns))

# assemble feature matrix
if include_dummies and dummies_df is not None:
    feature_df = pd.concat([proc[selected_numeric].reset_index(drop=True), dummies_df.reset_index(drop=True)], axis=1)
else:
    feature_df = proc[selected_numeric].copy()
feature_df.columns = make_unique_columns(list(feature_df.columns))

# scale
scaler = None
if scale_features:
    with st.spinner("Fitting scaler..."):
        scaler = fit_scaler(feature_df.values)
        X_scaled = scaler.transform(feature_df.values)
else:
    X_scaled = feature_df.values.copy()

# PCA
pca = None
if apply_pca:
    n_comp = min(pca_components, X_scaled.shape[1])
    with st.spinner("Fitting PCA..."):
        pca = fit_pca(X_scaled, n_comp).transform
        # fit_pca returned fitted PCA object cached; retrieve it again properly
        pca_obj = PCA(n_components=n_comp, random_state=42)
        pca_obj.fit(X_scaled)
        X_reduced = pca_obj.transform(X_scaled)
        pca = pca_obj
else:
    X_reduced = X_scaled

st.markdown("---")

# ---------- RUN CLUSTERING & VISUALS ----------
if run_button:
    Ks = list(range(k_min, k_max + 1))
    inertias = []
    silhouettes = []
    with st.spinner("Evaluating K range..."):
        for k in Ks:
            km_tmp = KMeans(n_clusters=k, random_state=42, n_init=10)
            labs_tmp = km_tmp.fit_predict(X_reduced)
            inertias.append(km_tmp.inertia_)
            try:
                silhouettes.append(silhouette_score(X_reduced, labs_tmp))
            except Exception:
                silhouettes.append(float("nan"))

    st.subheader("K selection helpers")
    col_el1, col_el2 = st.columns(2)
    with col_el1:
        fig_el = px.line(x=Ks, y=inertias, markers=True, title="Elbow: inertia by K")
        fig_el.update_layout(xaxis_title="K", yaxis_title="Inertia")
        st.plotly_chart(fig_el, use_container_width=True)
    with col_el2:
        fig_sil = px.line(x=Ks, y=silhouettes, markers=True, title="Silhouette by K")
        fig_sil.update_layout(xaxis_title="K", yaxis_title="Silhouette score")
        st.plotly_chart(fig_sil, use_container_width=True)

    chosen_k = st.slider("Choose final K (from above)", min_value=k_min, max_value=k_max, value=max(3, k_min))
    with st.spinner(f"Fitting final KMeans (K={chosen_k})..."):
        final_km = compute_kmeans(X_reduced, chosen_k, n_init=sil_n_init)
        labels = final_km.predict(X_reduced)
        proc["segment"] = labels

    # Segment overview
    st.subheader("Segment overview & leaderboard")
    sizes = proc["segment"].value_counts().sort_index()
    lb = pd.DataFrame({"segment": sizes.index.astype(str), "count": sizes.values})
    lb["pct"] = (lb["count"] / lb["count"].sum() * 100).round(2)
    fig_lb = px.bar(lb, x="segment", y="count", text="pct", title="Segment sizes")
    st.plotly_chart(fig_lb, use_container_width=True)

    # composition sunburst if possible
    if "customer_type" in proc.columns and "region" in proc.columns:
        st.subheader("Segment composition")
        proc["segment_str"] = proc["segment"].astype(str)
        sun = px.sunburst(proc, path=["segment_str", "customer_type", "region"], title="Segment composition", maxdepth=3)
        st.plotly_chart(sun, use_container_width=True)

    # Reduced-space scatter
    st.subheader("Segment scatter (reduced space)")
    if X_reduced.shape[1] >= 2:
        scatter_df = pd.DataFrame(X_reduced[:, :2], columns=["dim1", "dim2"])
        scatter_df["segment"] = labels.astype(str)
        if "customer_id" in proc.columns:
            scatter_df["customer_id"] = proc["customer_id"].values
        sample_n = min(int(sample_size), scatter_df.shape[0])
        sample_df = scatter_df.sample(sample_n, random_state=42)
        fig_sc = px.scatter(sample_df, x="dim1", y="dim2", color="segment", hover_data=["customer_id"] if "customer_id" in sample_df.columns else None, title="Reduced-space scatter (sampled)")
        st.plotly_chart(fig_sc, use_container_width=True)
    else:
        st.info("Reduced space has <2 dims; cannot show 2D scatter.")

    # UMAP & t-SNE
    if HAS_UMAP:
        st.subheader("UMAP embedding")
        if "umap_emb" not in st.session_state:
            st.session_state.umap_emb = None
        if st.button("Compute UMAP embedding (sampled)"):
            with st.spinner("Computing UMAP..."):
                reducer = umap.UMAP(random_state=42)
                emb = reducer.fit_transform(X_reduced)
                st.session_state.umap_emb = emb
        if st.session_state.umap_emb is not None:
            emb_df = pd.DataFrame(st.session_state.umap_emb, columns=["u","v"])
            emb_df["segment"] = labels.astype(str)
            sample_emb = emb_df.sample(min(int(sample_size), emb_df.shape[0]), random_state=42)
            st.plotly_chart(px.scatter(sample_emb, x="u", y="v", color="segment", title="UMAP (sampled)"), use_container_width=True)

    if HAS_TSNE:
        st.subheader("t-SNE embedding")
        if "tsne_emb" not in st.session_state:
            st.session_state.tsne_emb = None
        if st.button("Compute t-SNE embedding (sampled)"):
            with st.spinner("Computing t-SNE..."):
                ts = TSNE(n_components=2, random_state=42, init="random", learning_rate="auto")
                emb2 = ts.fit_transform(X_reduced)
                st.session_state.tsne_emb = emb2
        if st.session_state.tsne_emb is not None:
            emb2_df = pd.DataFrame(st.session_state.tsne_emb, columns=["x","y"])
            emb2_df["segment"] = labels.astype(str)
            sample_emb2 = emb2_df.sample(min(int(sample_size), emb2_df.shape[0]), random_state=42)
            st.plotly_chart(px.scatter(sample_emb2, x="x", y="y", color="segment", title="t-SNE (sampled)"), use_container_width=True)

    # Profile heatmap
    st.subheader("Cluster profiles (heatmap of means)")
    profile = proc.groupby("segment")[selected_numeric].mean().T
    fig_heat = px.imshow(profile, labels=dict(x="segment", y="feature", color="mean"), aspect="auto", title="Feature means by segment")
    st.plotly_chart(fig_heat, use_container_width=True)

    # Cluster centers and radar
    st.subheader("Cluster centers (approx) & radar")
    centers_df = compute_cluster_centers(final_km, scaler=(scaler if scale_features else None), pca=(pca if apply_pca else None), feature_cols=feature_df.columns.tolist())
    centers_df.columns = make_unique_columns(list(centers_df.columns))
    st.dataframe(centers_df.round(3))

    if show_radar:
        centers_norm = centers_df.copy()
        if not centers_norm.empty:
            centers_norm = (centers_norm - centers_norm.min()) / (centers_norm.max() - centers_norm.min() + 1e-9)
            pick = st.multiselect("Pick segments to view radar", options=list(range(centers_norm.shape[0])), default=list(range(min(3, centers_norm.shape[0]))))
            for seg in pick:
                fig_rad = radar_plot_row(centers_norm.iloc[seg], list(centers_norm.columns), title=f"Segment {seg} (normalized)")
                st.pyplot(fig_rad)

    # Parallel coordinates
    if show_parallel_coords:
        st.subheader("Parallel coordinates (sampled)")
        try:
            sample_par = proc[[*selected_numeric, "segment"]].sample(min(int(sample_size), proc.shape[0]), random_state=42)
            sample_par["segment"] = sample_par["segment"].astype(str)
            fig_par = px.parallel_coordinates(sample_par, color="segment", labels={c: c for c in selected_numeric}, title="Parallel coordinates")
            st.plotly_chart(fig_par, use_container_width=True)
        except Exception as e:
            st.info(f"Parallel coordinates not available: {e}")

    # sample rows per segment and export
    st.subheader("Per-segment samples & exports")
    seg_choice = st.selectbox("Choose segment to inspect samples", options=sorted(proc["segment"].unique()))
    sample_rows = proc[proc["segment"]==seg_choice].sample(min(20, proc[proc["segment"]==seg_choice].shape[0]), random_state=42)
    st.dataframe(sample_rows.head(100))

    # Export clustered CSV (in-memory)
    st.subheader("Export")
    out_cols = [c for c in df.columns] + ["segment"]
    out_df = proc[out_cols]
    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download clustered CSV", data=csv_bytes, file_name="rastelli_clustered_customers.csv", mime="text/csv")

    # Save model (in-memory) - joblib dump to BytesIO
    model_bytes = io.BytesIO()
    joblib.dump(final_km, model_bytes)
    model_bytes.seek(0)
    st.download_button(
        label="Download KMeans model (joblib)",
        data=model_bytes,
        file_name=f"rastelli_kmeans_k{chosen_k}.joblib",
        mime="application/octet-stream"
    )

    st.success("Segmentation complete — visuals generated and exports ready.")

else:
    st.info("Configure controls (sidebar) and click 'Run segmentation' to produce outputs.")

st.markdown("---")
st.caption("App includes caching for speed, in-memory model downloads (no temp files), optional UMAP/t-SNE, and feature-engineering tailored to the Rastelli dataset.")
