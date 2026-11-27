
import streamlit as st
import pandas as pd
import subprocess
import sys
import json
from pathlib import Path

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="VASP Analytics | Wallet Intelligence",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "app_results"
UPLOAD_DIR = BASE_DIR / "app_uploads"

OUTPUT_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

# =====================================================
# WEBSITE DESIGN / CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f5f7ff;
}

.block-container {
    max-width: 1350px;
    padding: 1.5rem 3rem 4rem 3rem;
}

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

/* BRAND HEADER */

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #172554;
    padding: 12px 0;
}

.brand span {
    color: #6366f1;
}

/* NAVIGATION */

div[role="radiogroup"] {
    display: flex;
    gap: 10px;
    justify-content: flex-end;
}

div[role="radiogroup"] label {
    background: white;
    border: 1px solid #e0e7ff;
    padding: 10px 18px;
    border-radius: 10px;
    font-weight: 600;
}

div[role="radiogroup"] label:hover {
    border-color: #6366f1;
}

/* HERO */

.hero {
    background: linear-gradient(120deg, #172554, #4338ca, #7c3aed);
    padding: 65px 55px;
    border-radius: 24px;
    color: white;
    margin: 25px 0;
    box-shadow: 0 15px 40px rgba(79, 70, 229, 0.2);
}

.hero h1 {
    color: white;
    font-size: 43px;
    font-weight: 800;
    line-height: 1.2;
}

.hero p {
    color: #e0e7ff;
    font-size: 17px;
    line-height: 1.8;
}

.hero-tag {
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.3);
    padding: 8px 15px;
    border-radius: 30px;
    display: inline-block;
    color: white;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

/* SECTION HEADINGS */

.section-title {
    color: #172554;
    font-size: 28px;
    font-weight: 800;
    margin-top: 35px;
}

.section-subtitle {
    color: #64748b;
    font-size: 15px;
    margin-bottom: 22px;
}

/* METRICS */

div[data-testid="stMetric"] {
    background: white;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 5px 18px rgba(30,41,59,0.05);
}

div[data-testid="stMetricLabel"] {
    color: #64748b;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #3730a3;
    font-weight: 800;
}

/* CARDS */

.info-card {
    background: white;
    padding: 25px;
    border-radius: 17px;
    border: 1px solid #e2e8f0;
    height: 175px;
    box-shadow: 0 5px 18px rgba(30,41,59,0.04);
}

.info-card h3 {
    color: #312e81;
    font-size: 19px;
}

.info-card p {
    color: #64748b;
    line-height: 1.6;
    font-size: 14px;
}

/* WORKFLOW */

.workflow-card {
    background: white;
    border-left: 5px solid #6366f1;
    border-radius: 10px;
    padding: 17px 22px;
    margin-bottom: 12px;
    color: #334155;
    font-weight: 600;
}

/* BUTTONS */

.stButton > button {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 24px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #3730a3;
    color: white;
}

/* UPLOAD */

div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #818cf8;
    border-radius: 14px;
    padding: 18px;
}

/* DATA TABLE */

div[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
}

/* ALERTS */

div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* FOOTER */

.footer {
    background: #172554;
    color: #cbd5e1;
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 50px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# COMMON WEBSITE HEADER
# =====================================================

header_col, nav_col = st.columns([1, 2])

with header_col:
    st.markdown(
        '<div class="brand">🔗 VASP <span>ANALYTICS</span></div>',
        unsafe_allow_html=True
    )

with nav_col:
    page = st.radio(
        "Website Navigation",
        ["Home", "Run Analysis", "Results", "About Project"],
        horizontal=True,
        label_visibility="collapsed",
        key="website_navigation"
    )

st.markdown("---")


# =====================================================
# HOME PAGE
# =====================================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">CRYPTO INTELLIGENCE PLATFORM</div>
        <h1>Cryptocurrency Wallet<br>Behaviour Analysis</h1>
        <p>
        Discover hidden transaction patterns, analyse wallet behaviour
        and identify potential Virtual Asset Service Provider affiliations
        using unsupervised machine learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Our Platform</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Machine learning-powered cryptocurrency wallet intelligence.</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("ML Algorithm", "K-Means")
    c2.metric("Behavioural Features", "18")
    c3.metric("VASP Categories", "6")

    st.markdown(
        '<div class="section-title">What Does Our System Do?</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="info-card">
        <h3>📊 Transaction Analysis</h3>
        <p>Studies cryptocurrency transaction frequency,
        wallet activity and transaction flow patterns.</p>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="info-card">
        <h3>🧠 Machine Learning</h3>
        <p>Uses K-Means clustering to group wallets
        according to their behavioural similarities.</p>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="info-card">
        <h3>🔍 VASP Attribution</h3>
        <p>Analyses wallet clusters to associate
        behavioural patterns with potential VASP categories.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">System Workflow</div>',
        unsafe_allow_html=True
    )

    steps = [
        "01  Transaction Data Collection",
        "02  Wallet Feature Engineering",
        "03  Data Preprocessing and Scaling",
        "04  Optimal K Selection",
        "05  K-Means Clustering",
        "06  VASP Profile Attribution",
        "07  Performance Evaluation"
    ]

    for step in steps:
        st.markdown(
            f'<div class="workflow-card">{step}</div>',
            unsafe_allow_html=True
        )

    st.markdown("""
    <div class="footer">
        <b>VASP ANALYTICS</b><br>
        Cryptocurrency Wallet Behaviour Analysis using K-Means Clustering<br>
        Machine Learning Academic Project
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# RUN ANALYSIS PAGE
# =====================================================

elif page == "Run Analysis":

    st.markdown(
        '<div class="section-title">Wallet Behaviour Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Upload transaction data and execute the machine learning pipeline.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### 📁 Select Your Dataset")

    source = st.radio(
        "Dataset Source",
        [
            "Included Synthetic Demo Dataset",
            "Upload Transaction CSV"
        ],
        horizontal=True
    )

    transaction_file = None
    labels_file = None
    demo_mode = False

    if source == "Included Synthetic Demo Dataset":

        demo_path = BASE_DIR / "data" / "synthetic" / "transactions.csv"
        demo_labels = BASE_DIR / "data" / "synthetic" / "eval_labels.csv"

        if demo_path.exists():
            st.success("Synthetic demonstration dataset found.")
            st.info(
                "This dataset contains simulated blockchain transactions "
                "and is intended for demonstrating the system."
            )
            demo_mode = True
        else:
            st.error("Demo dataset not found in the project folder.")

    else:

        transaction_file = st.file_uploader(
            "Upload Transaction Dataset",
            type=["csv"]
        )

        labels_file = st.file_uploader(
            "Optional: Upload Confirmed VASP Labels CSV",
            type=["csv"],
            help="Required columns: wallet, vasp_type"
        )

    if transaction_file is not None:

        preview = pd.read_csv(transaction_file)

        st.markdown("### Dataset Preview")

        st.dataframe(
            preview.head(10),
            use_container_width=True
        )

        required_columns = {
            "timestamp", "from", "to", "value"
        }

        if not required_columns.issubset(preview.columns):
            st.error(
                "Required transaction columns: timestamp, from, to, value"
            )
        else:
            st.success("Required transaction columns detected.")

    st.markdown("---")

    if st.button("🚀 Run K-Means Analysis", type="primary"):

        if demo_mode:

            tx_path = BASE_DIR / "data" / "synthetic" / "transactions.csv"
            eval_path = BASE_DIR / "data" / "synthetic" / "eval_labels.csv"

        elif transaction_file is not None:

            preview = pd.read_csv(transaction_file)

            required_columns = {
                "timestamp", "from", "to", "value"
            }

            if not required_columns.issubset(preview.columns):
                st.error("Your CSV is missing required columns.")
                st.stop()

            tx_path = UPLOAD_DIR / "transactions.csv"
            preview.to_csv(tx_path, index=False)

            eval_path = None

            if labels_file is not None:

                label_df = pd.read_csv(labels_file)

                if not {"wallet", "vasp_type"}.issubset(label_df.columns):
                    st.error(
                        "Labels CSV must contain wallet and vasp_type."
                    )
                    st.stop()

                eval_path = UPLOAD_DIR / "eval_labels.csv"
                label_df.to_csv(eval_path, index=False)

        else:

            st.warning("Please select or upload a dataset.")
            st.stop()

        command = [
            sys.executable,
            str(BASE_DIR / "run_pipeline.py"),
            "--tx",
            str(tx_path),
            "--out",
            str(OUTPUT_DIR)
        ]

        if eval_path is not None:
            command.extend([
                "--eval-labels",
                str(eval_path)
            ])

        with st.spinner(
            "Processing transactions, engineering features and clustering wallets..."
        ):

            try:

                result = subprocess.run(
                    command,
                    cwd=BASE_DIR,
                    capture_output=True,
                    text=True,
                    timeout=600
                )

                if result.returncode != 0:
                    st.error("Analysis failed.")
                    st.code(result.stderr)
                    st.stop()

                st.success("Analysis completed successfully!")

                if demo_mode:
                    st.warning(
                        "These evaluation results use synthetic data. "
                        "They do not represent real-world VASP accuracy."
                    )

                metrics_path = OUTPUT_DIR / "metrics.json"

                if not metrics_path.exists():
                    st.error("Metrics file was not generated.")
                    st.stop()

                with open(metrics_path, "r") as file:
                    metrics = json.load(file)

                st.markdown("## 📈 Analysis Results")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Wallets Analysed",
                    f"{metrics['n_wallets']:,}"
                )

                c2.metric(
                    "Optimal K",
                    metrics["k"]
                )

                c3.metric(
                    "Features Used",
                    "18"
                )

                if "attribution" in metrics:

                    st.markdown("### 🎯 Evaluation Metrics")

                    score = metrics["attribution"]
                    quality = metrics["cluster_quality"]

                    c1, c2, c3, c4, c5 = st.columns(5)

                    c1.metric(
                        "Accuracy",
                        f"{score['accuracy']:.2%}"
                    )

                    c2.metric(
                        "Macro F1",
                        f"{score['macro_f1']:.3f}"
                    )

                    c3.metric(
                        "Cluster Purity",
                        f"{quality['purity']:.3f}"
                    )

                    c4.metric(
                        "ARI",
                        f"{quality['ARI']:.3f}"
                    )

                    c5.metric(
                        "NMI",
                        f"{quality['NMI']:.3f}"
                    )

                wallet_path = OUTPUT_DIR / "wallet_attribution.csv"

                if wallet_path.exists():

                    st.markdown("### 💼 Wallet Attribution Results")

                    wallet_df = pd.read_csv(wallet_path)

                    st.dataframe(
                        wallet_df,
                        use_container_width=True
                    )

                    st.download_button(
                        "⬇ Download Wallet Attribution",
                        wallet_df.to_csv(index=False).encode("utf-8"),
                        "wallet_attribution.csv",
                        "text/csv"
                    )

                cluster_path = OUTPUT_DIR / "cluster_attribution.csv"

                if cluster_path.exists():

                    st.markdown("### 🏦 VASP Cluster Profiles")

                    cluster_df = pd.read_csv(cluster_path)

                    st.dataframe(
                        cluster_df,
                        use_container_width=True
                    )

                st.markdown("### 📊 Machine Learning Visualizations")

                images = {
                    "k_selection.png": "Optimal K Selection",
                    "cluster_profiles.png": "Cluster Behaviour Profiles",
                    "clusters_pca.png": "PCA Cluster Visualization",
                    "confusion_matrix.png": "Confusion Matrix"
                }

                for filename, title in images.items():

                    image_path = OUTPUT_DIR / filename

                    if image_path.exists():

                        st.markdown(f"#### {title}")

                        st.image(
                            str(image_path),
                            use_container_width=True
                        )

                st.success(
                    "Your wallet behaviour analysis is complete. "
                    "Visit the Results page to view the saved results."
                )

            except subprocess.TimeoutExpired:

                st.error(
                    "Analysis took too long. Try a smaller dataset."
                )

            except Exception as error:

                st.error(f"Error: {error}")


# =====================================================
# RESULTS PAGE
# =====================================================

elif page == "Results":

    st.markdown(
        '<div class="section-title">Analysis Results</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">View your latest generated wallet clustering results.</div>',
        unsafe_allow_html=True
    )

    metrics_path = OUTPUT_DIR / "metrics.json"
    wallet_path = OUTPUT_DIR / "wallet_attribution.csv"
    cluster_path = OUTPUT_DIR / "cluster_attribution.csv"

    if metrics_path.exists():

        with open(metrics_path, "r") as file:
            metrics = json.load(file)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Wallets Analysed",
            f"{metrics['n_wallets']:,}"
        )

        c2.metric(
            "Optimal Clusters",
            metrics["k"]
        )

        c3.metric(
            "Features Used",
            "18"
        )

        if "attribution" in metrics:

            score = metrics["attribution"]
            quality = metrics["cluster_quality"]

            st.markdown("### Evaluation Performance")

            c1, c2, c3, c4, c5 = st.columns(5)

            c1.metric("Accuracy", f"{score['accuracy']:.2%}")
            c2.metric("Macro F1", f"{score['macro_f1']:.3f}")
            c3.metric("Purity", f"{quality['purity']:.3f}")
            c4.metric("ARI", f"{quality['ARI']:.3f}")
            c5.metric("NMI", f"{quality['NMI']:.3f}")

        if wallet_path.exists():

            st.markdown("### Wallet Attribution Table")

            wallet_df = pd.read_csv(wallet_path)

            st.dataframe(
                wallet_df,
                use_container_width=True
            )

            st.download_button(
                "⬇ Download CSV",
                wallet_df.to_csv(index=False).encode("utf-8"),
                "wallet_attribution.csv",
                "text/csv"
            )

        if cluster_path.exists():

            st.markdown("### VASP Cluster Profiles")

            cluster_df = pd.read_csv(cluster_path)

            st.dataframe(
                cluster_df,
                use_container_width=True
            )

        images = {
            "k_selection.png": "Optimal K Selection",
            "cluster_profiles.png": "Cluster Behaviour Profiles",
            "clusters_pca.png": "PCA Cluster Visualization",
            "confusion_matrix.png": "Confusion Matrix"
        }

        st.markdown("### Visual Analytics")

        for filename, title in images.items():

            image_path = OUTPUT_DIR / filename

            if image_path.exists():

                st.markdown(f"#### {title}")

                st.image(
                    str(image_path),
                    use_container_width=True
                )

    else:

        st.info(
            "No analysis results are available yet. "
            "Go to Run Analysis and execute the machine learning pipeline."
        )


# =====================================================
# ABOUT PROJECT PAGE
# =====================================================

elif page == "About Project":

    st.markdown(
        '<div class="section-title">About Our Project</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">ABOUT THE RESEARCH</div>
        <h1>Understanding Cryptocurrency Wallet Behaviour</h1>
        <p>
        An unsupervised machine learning approach for identifying
        behavioural patterns in cryptocurrency transactions and
        associating wallet clusters with potential VASP categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🎯 Project Objective")

    st.write("""
    The main objective of this project is to analyse cryptocurrency
    wallet transaction behaviour, extract meaningful behavioural
    features and group similar wallets using K-Means clustering.

    The resulting clusters are examined to identify potential
    associations with Virtual Asset Service Provider categories.
    """)

    st.markdown("### ⚙️ Technologies Used")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="info-card">
        <h3>🐍 Python</h3>
        <p>Core programming language used for data processing
        and machine learning.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
        <h3>📊 Pandas</h3>
        <p>Transaction data processing, cleaning and
        feature engineering.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="info-card">
        <h3>🧠 Scikit-learn</h3>
        <p>Feature scaling, K-Means clustering and
        performance evaluation.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### 🔬 Behavioural Feature Categories")

    c1, c2, c3 = st.columns(3)

    c1.info("Transaction Frequency")
    c2.info("Counterparty Behaviour")
    c3.info("Transaction Flow Patterns")

    st.markdown("### 📌 Important Research Note")

    st.warning("""
    VASP attribution in this project represents a behavioural
    hypothesis based on transaction patterns. It does not establish
    verified wallet ownership or real-world identity.
    """)

    st.markdown("""
    <div class="footer">
        <b>VASP ANALYTICS</b><br>
        K-Means Clustering of Cryptocurrency Wallet Behavior<br>
        Machine Learning Academic Project
    </div>
    """, unsafe_allow_html=True)
