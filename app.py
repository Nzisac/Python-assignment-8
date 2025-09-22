# app.py — CORD-19 Metadata Explorer (beginner-friendly)

import os
from urllib.parse import urlparse

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="CORD-19 Metadata Explorer", layout="wide")
sns.set_theme(context="notebook", style="whitegrid")

# -------------------------------
# 1) Data loading & cleaning
# -------------------------------

@st.cache_data(show_spinner=True)
def load_csv(path_or_buffer) -> pd.DataFrame:
    df = pd.read_csv(path_or_buffer, low_memory=False, on_bad_lines="skip")
    return df

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Trim text
    for c in out.select_dtypes(include="object").columns:
        out[c] = out[c].astype(str).str.strip()

    # Parse dates if present
    if "last_updated" in out.columns:
        out["last_updated"] = pd.to_datetime(out["last_updated"], errors="coerce")

    # Drop duplicates
    out = out.drop_duplicates()
    keys = [c for c in ["cord_uid", "dataset_url"] if c in out.columns]
    if keys:
        out = out.drop_duplicates(subset=keys, keep="first")

    # Keep non-empty dataset_url if present
    if "dataset_url" in out.columns:
        out["dataset_url"] = out["dataset_url"].astype(str).str.strip()
        out = out[out["dataset_url"].str.len() > 0]

    # Optional fills
    for c in ["description", "author_list", "license", "source_organization", "doi"]:
        if c in out.columns:
            out[c] = out[c].fillna("")

    return out

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Year-Month
    if "last_updated" in out.columns:
        out["year_month"] = out["last_updated"].dt.to_period("M").astype("string")
    else:
        out["year_month"] = pd.NA

    # Domain from URL
    if "dataset_url" in out.columns:
        out["domain"] = (out["dataset_url"]
                         .fillna("").astype(str)
                         .apply(lambda u: urlparse(u).netloc.lower().replace("www.", "", 1)))
        out.loc[out["domain"] == "", "domain"] = pd.NA
    else:
        out["domain"] = pd.NA

    # Author count
    if "author_list" in out.columns:
        out["author_count"] = (
            out["author_list"].fillna("").astype(str)
              .str.split(r"[;,]")
              .apply(lambda xs: len([x.strip() for x in xs if x and x.strip()]))
        )
    else:
        out["author_count"] = pd.NA

    # Description length
    if "description" in out.columns:
        out["desc_len"] = out["description"].fillna("").astype(str).str.len()
    else:
        out["desc_len"] = pd.NA

    return out

# -------------------------------
# 2) Sidebar controls
# -------------------------------

st.sidebar.header("Load data")
default_path = "cord19_metadata_clean.csv"  # change if yours is elsewhere
use_upload = st.sidebar.checkbox("Upload a CSV instead of using a path", value=False)

df = None
if use_upload:
    up = st.sidebar.file_uploader("Choose CSV", type=["csv"])
    if up:
        df = load_csv(up)
else:
    csv_path = st.sidebar.text_input("CSV path", value=default_path)
    if os.path.exists(csv_path):
        df = load_csv(csv_path)
    else:
        st.sidebar.info("Enter a valid path or tick 'Upload a CSV'.")

if df is None:
    st.stop()  # wait until user picks a file/path

df = basic_clean(df)
df = add_features(df)

# -------------------------------
# 3) Top summary
# -------------------------------

st.title("CORD-19 Metadata Explorer")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Unique orgs", df["source_organization"].nunique() if "source_organization" in df.columns else 0)
c3.metric("Unique domains", df["domain"].nunique() if "domain" in df.columns else 0)
if "last_updated" in df.columns and df["last_updated"].notna().any():
    c4.metric("Date range",
              f"{df['last_updated'].min().date()} → {df['last_updated'].max().date()}")
else:
    c4.metric("Date range", "n/a")

st.divider()

# -------------------------------
# 4) Filters
# -------------------------------
with st.sidebar:
    st.header("Filters")

    # Date filter
    if "last_updated" in df.columns and df["last_updated"].notna().any():
        min_d = df["last_updated"].min().date()
        max_d = df["last_updated"].max().date()
        date_range = st.date_input("last_updated range", (min_d, max_d))
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
            df = df[(df["last_updated"] >= start) & (df["last_updated"] <= end)]

    # Org/domain filters
    if "source_organization" in df.columns:
        orgs = st.multiselect("Source organizations", sorted(df["source_organization"].dropna().unique())[:200])
        if orgs:
            df = df[df["source_organization"].isin(orgs)]
    if "domain" in df.columns:
        doms = st.multiselect("Host domains", sorted(df["domain"].dropna().unique())[:200])
        if doms:
            df = df[df["domain"].isin(doms)]

    top_n = st.slider("Top N (bars)", min_value=5, max_value=30, value=15)
    heat_mode = st.selectbox("Heatmap mode", ["Count", "Log Count", "Row %"])

# -------------------------------
# 5) Visuals (simple & clear)
# -------------------------------

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Monthly trend", "Top orgs", "Top domains", "Licenses", "Authors", "Table"]
)

with tab1:
    st.subheader("Datasets per month")
    if "year_month" in df.columns and df["year_month"].notna().any():
        cnt = (df.dropna(subset=["year_month"])
                 .groupby("year_month").size().reset_index(name="count")
                 .sort_values("year_month"))
        fig, ax = plt.subplots(figsize=(9,4))
        ax.plot(cnt["year_month"], cnt["count"], marker="o")
        ax.set_title("Datasets added per month")
        ax.set_xlabel("Year-Month"); ax.set_ylabel("Count")
        plt.xticks(rotation=45, ha="right"); plt.tight_layout()
        st.pyplot(fig)
    else:
        st.info("No 'last_updated' to plot.")

with tab2:
    st.subheader("Top source organizations")
    if "source_organization" in df.columns:
        top = (df["source_organization"].dropna().astype(str).str.strip()
               .value_counts().head(top_n).sort_values())
        fig, ax = plt.subplots(figsize=(9,6))
        ax.barh(top.index, top.values)
        ax.set_title(f"Top {top_n} source organizations")
        ax.set_xlabel("Datasets")
        plt.tight_layout(); st.pyplot(fig)
    else:
        st.info("Column 'source_organization' not found.")

with tab3:
    st.subheader("Top host domains")
    if "domain" in df.columns:
        topd = (df["domain"].dropna().astype(str).str.strip()
                .value_counts().head(top_n).sort_values())
        fig, ax = plt.subplots(figsize=(9,6))
        ax.barh(topd.index, topd.values)
        ax.set_title(f"Top {top_n} dataset host domains")
        ax.set_xlabel("Datasets")
        plt.tight_layout(); st.pyplot(fig)
    else:
        st.info("No 'dataset_url' → no 'domain' derived.")

with tab4:
    st.subheader("License distribution")
    if "license" in df.columns:
        lic = df["license"].fillna("Unknown").astype(str).str.strip().value_counts().head(top_n)
        fig, ax = plt.subplots(figsize=(9,6))
        ax.barh(lic.index[::-1], lic.values[::-1])
        ax.set_title("Top licenses")
        ax.set_xlabel("Datasets")
        plt.tight_layout(); st.pyplot(fig)
    else:
        st.info("No 'license' column.")

with tab5:
    st.subheader("Author stats")
    if "author_count" in df.columns and df["author_count"].notna().any():
        fig, ax = plt.subplots(figsize=(8,4))
        ax.hist(df["author_count"].dropna(), bins=20)
        ax.set_title("Distribution of author counts")
        ax.set_xlabel("Authors per dataset"); ax.set_ylabel("Datasets")
        plt.tight_layout(); st.pyplot(fig)
    else:
        st.info("No 'author_list' → no author counts.")

with tab6:
    st.subheader("Preview data")
    st.dataframe(df.head(100))
    st.download_button("Download filtered CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="cord19_filtered.csv", mime="text/csv")
