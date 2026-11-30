import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

st.set_page_config(
    page_title="Hotel Insight",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

df = pd.read_csv("hotel_cleaned.csv")

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, rgba(202,164,92,0.10), transparent 25%),
        radial-gradient(circle at 90% 20%, rgba(31,61,84,0.12), transparent 30%),
        linear-gradient(135deg, #f7f3eb 0%, #eef2f5 48%, #f8f5ef 100%);
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

[data-testid="stSidebar"] {
    background:
        linear-gradient(180deg, #071923 0%, #102d3d 55%, #071923 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
    padding-top: 20px;
}

[data-testid="stSidebar"] * {
    color: #f7f2e8 !important;
}

[data-testid="stSidebar"] h1 {
    font-family: 'Playfair Display', serif;
    font-size: 28px;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.15);
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 10px 12px;
    margin: 3px 0;
    border-radius: 10px;
    font-size: 16px !important;
    font-weight: 600;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(215,185,120,0.12);
}

[data-testid="stSidebar"] [role="radiogroup"] label p {
    font-size: 16px !important;
    font-weight: 600 !important;
}

.hero {
    min-height: 330px;
    padding: 55px;
    border-radius: 28px;
    position: relative;
    overflow: hidden;
    margin-bottom: 30px;
    background:
        radial-gradient(circle at 85% 20%, rgba(211,178,112,0.45), transparent 20%),
        radial-gradient(circle at 70% 90%, rgba(43,91,115,0.8), transparent 35%),
        linear-gradient(120deg, #071923 0%, #123448 55%, #254b5c 100%);
    box-shadow: 0 18px 45px rgba(7,25,35,0.20);
}

.hero:before {
    content: "";
    position: absolute;
    width: 420px;
    height: 420px;
    right: -100px;
    top: -180px;
    border-radius: 50%;
    border: 1px solid rgba(255,255,255,0.15);
}

.hero:after {
    content: "";
    position: absolute;
    width: 550px;
    height: 550px;
    right: -160px;
    top: -250px;
    border-radius: 50%;
    border: 1px solid rgba(255,255,255,0.08);
}

.hero-content {
    position: relative;
    z-index: 2;
    max-width: 750px;
}

.hero-small {
    color: #d7b978;
    font-size: 14px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero-title {
    color: white;
    font-family: 'Playfair Display', serif;
    font-size: 52px;
    line-height: 1.1;
    margin: 12px 0;
}

.hero-text {
    color: #d8e2e7;
    font-size: 17px;
    line-height: 1.7;
}

.gold-line {
    width: 70px;
    height: 3px;
    background: #d7b978;
    margin: 20px 0;
    border-radius: 5px;
}

.section-title {
    color: #102d3d;
    font-family: 'Playfair Display', serif;
    font-size: 30px;
    font-weight: 700;
    margin-top: 30px;
    margin-bottom: 15px;
}

.section-subtitle {
    color: #687781;
    font-size: 15px;
    margin-bottom: 20px;
}

.info-card {
    background: rgba(255,255,255,0.88);
    border: 1px solid rgba(16,45,61,0.08);
    border-radius: 20px;
    padding: 25px;
    min-height: 170px;
    box-shadow: 0 8px 25px rgba(16,45,61,0.07);
    transition: all 0.25s ease;
}

.info-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 16px 35px rgba(16,45,61,0.13);
}

.icon {
    font-size: 30px;
}

.card-title {
    color: #102d3d;
    font-size: 18px;
    font-weight: 700;
    margin-top: 12px;
}

.card-text {
    color: #687781;
    line-height: 1.6;
    font-size: 14px;
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.92);
    border: 1px solid rgba(16,45,61,0.08);
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 7px 22px rgba(16,45,61,0.07);
}

[data-testid="stMetricLabel"] {
    color: #687781 !important;
}

[data-testid="stMetricValue"] {
    color: #102d3d !important;
    font-weight: 700;
}

.prediction-box {
    background: linear-gradient(135deg, #102d3d, #1c5268);
    color: white;
    border-radius: 24px;
    padding: 35px;
    box-shadow: 0 15px 35px rgba(16,45,61,0.18);
}

.prediction-title {
    font-family: 'Playfair Display', serif;
    font-size: 30px;
}

.insight-box {
    background: #fffdf8;
    border-left: 5px solid #d7b978;
    padding: 20px 25px;
    border-radius: 12px;
    margin: 12px 0;
    color: #30434d;
}

.footer {
    margin-top: 50px;
    padding: 25px;
    text-align: center;
    color: #687781;
    border-top: 1px solid rgba(16,45,61,0.10);
}

.stApp p,
.stApp li,
.stApp span {
    color: #30434d;
}

[data-testid="stMarkdownContainer"] p {
    color: #30434d;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #102d3d;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# MACHINE LEARNING MODEL
# =========================================================

@st.cache_resource
def train_model(data):

    features = [
        "hotel",
        "lead_time",
        "adults",
        "children",
        "adr",
        "previous_cancellations",
        "customer_type",
        "deposit_type"
    ]

    X = data[features].copy()
    y = data["is_canceled"]

    numeric_features = [
        "lead_time",
        "adults",
        "children",
        "adr",
        "previous_cancellations"
    ]

    categorical_features = [
        "hotel",
        "customer_type",
        "deposit_type"
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("model", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        y_pred
    )

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    return (
        pipeline,
        X_test,
        y_test,
        y_pred,
        accuracy,
        precision,
        recall,
        f1,
        matrix,
        report
    )


(
    model,
    X_test,
    y_test,
    y_pred,
    accuracy,
    precision,
    recall,
    f1,
    cm,
    report
) = train_model(df)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown("""
<h1>🏨 Hotel Insight</h1>
<p style="color:#cdbb94 !important;">
Booking Analytics Platform
</p>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "EXPLORE",
    [
        "🏠 Home",
        "📊 Dashboard",
        "🧹 Data Preprocessing",
        "🔮 Prediction",
        "🌳 Actual ML Result",
        "🧠 Model Performance",
        "💡 Insights",
        "ℹ️ About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Hotel Booking Cancellation Analysis & Prediction"
)


# =========================================================
# HOME
# =========================================================

if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-content">
            <div class="hero-small">HOTEL ANALYTICS PLATFORM</div>
            <div class="hero-title">🏨 Hotel Insight</div>
            <div class="gold-line"></div>
            <div class="hero-text">
                Understand hotel booking behavior, discover cancellation
                patterns and use machine learning to predict booking
                cancellations.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">A Smarter View of Hotel Bookings</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Explore your hotel booking data through analytics, visualization and machine learning.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="icon">📊</div>
            <div class="card-title">Booking Analytics</div>
            <div class="card-text">
                Explore booking volumes, hotel types, countries,
                customer types and cancellation behavior.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="icon">📈</div>
            <div class="card-title">Interactive Visualization</div>
            <div class="card-text">
                Transform raw booking data into clear and interactive
                visual insights.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <div class="icon">❌</div>
            <div class="card-title">Cancellation Prediction</div>
            <div class="card-text">
                Use machine learning to estimate whether a booking
                is likely to be cancelled.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Project Snapshot</div>',
        unsafe_allow_html=True
    )

    total = len(df)
    cancelled = df["is_canceled"].sum()
    rate = df["is_canceled"].mean() * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "🏨 Total Bookings",
        f"{total:,}"
    )

    col2.metric(
        "❌ Cancelled Bookings",
        f"{cancelled:,}"
    )

    col3.metric(
        "📉 Cancellation Rate",
        f"{rate:.2f}%"
    )

    col4.metric(
        "🏢 Hotel Types",
        df["hotel"].nunique()
    )

    st.markdown("""
    <div class="footer">
        🏨 Hotel Insight &nbsp; | &nbsp;
        Hotel Booking Cancellation Analysis & Prediction
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# DASHBOARD
# =========================================================

elif page == "📊 Dashboard":

    st.markdown(
        '<div class="section-title">📊 Booking Analytics Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'A visual overview of hotel booking behavior.'
        '</div>',
        unsafe_allow_html=True
    )

    total = len(df)
    cancelled = df["is_canceled"].sum()
    cancellation_rate = df["is_canceled"].mean() * 100
    average_price = df["adr"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("🏨 Total Bookings", f"{total:,}")
    col2.metric("❌ Cancelled", f"{cancelled:,}")
    col3.metric("📉 Cancellation Rate", f"{cancellation_rate:.2f}%")
    col4.metric("💰 Average Daily Rate", f"{average_price:.2f}")

    st.markdown(
        '<div class="section-title">Booking Patterns</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        hotel_counts = (
            df["hotel"]
            .value_counts()
            .reset_index()
        )

        hotel_counts.columns = [
            "Hotel",
            "Bookings"
        ]

        fig = px.bar(
            hotel_counts,
            x="Hotel",
            y="Bookings",
            title="Bookings by Hotel Type",
            text_auto=True
        )

        fig.update_layout(
            template="plotly_white",
            title_font_size=20
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        cancellation_counts = df["is_canceled"].value_counts()

        labels = []

        for value in cancellation_counts.index:
            if value == 1:
                labels.append("Cancelled")
            else:
                labels.append("Not Cancelled")

        fig = px.pie(
            values=cancellation_counts.values,
            names=labels,
            title="Booking Cancellation Distribution",
            hole=0.48
        )

        fig.update_layout(
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    country_counts = (
        df["country"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    country_counts.columns = [
        "Country",
        "Bookings"
    ]

    fig = px.bar(
        country_counts,
        x="Bookings",
        y="Country",
        orientation="h",
        title="Top 10 Countries by Bookings",
        text_auto=True
    )

    fig.update_layout(
        template="plotly_white",
        yaxis={
            "categoryorder": "total ascending"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    monthly = (
        df.groupby("arrival_date_month")["is_canceled"]
        .mean()
        .reset_index()
    )

    monthly.columns = [
        "Month",
        "Cancellation Rate"
    ]

    monthly["Cancellation Rate"] *= 100

    fig = px.bar(
        monthly,
        x="Month",
        y="Cancellation Rate",
        title="Cancellation Rate by Arrival Month"
    )

    fig.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# DATA PREPROCESSING
# =========================================================

elif page == "🧹 Data Preprocessing":

    st.markdown(
        '<div class="section-title">🧹 Data Preprocessing</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Preparing the hotel booking dataset for analytics and machine learning.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("📋 Rows", f"{df.shape[0]:,}")
    col2.metric("📊 Columns", df.shape[1])
    col3.metric("♻️ Duplicate Rows", df.duplicated().sum())

    st.markdown(
        '<div class="section-title">Preprocessing Steps</div>',
        unsafe_allow_html=True
    )

    steps = [
        (
            "1",
            "Duplicate Removal",
            "Duplicate booking records were checked before model training."
        ),
        (
            "2",
            "Missing Values",
            "Missing values are automatically handled using imputation."
        ),
        (
            "3",
            "Data Validation",
            "Dataset columns and data types were checked."
        ),
        (
            "4",
            "Feature Preparation",
            "Numerical and categorical features are prepared for machine learning."
        ),
        (
            "5",
            "Encoding",
            "Categorical variables are converted into numerical representations."
        ),
        (
            "6",
            "Train/Test Split",
            "80% of the data is used for training and 20% for testing."
        )
    ]

    for number, title, text in steps:

        st.markdown(f"""
        <div class="insight-box">
            <b>{number}. {title}</b><br>
            {text}
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">📋 Dataset Preview</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.markdown(
        '<div class="section-title">🔍 Missing Values</div>',
        unsafe_allow_html=True
    )

    missing = (
        df.isnull()
        .sum()
        .reset_index()
    )

    missing.columns = [
        "Column",
        "Missing Values"
    ]

    st.dataframe(
        missing,
        use_container_width=True
    )


# =========================================================
# PREDICTION
# =========================================================

elif page == "🔮 Prediction":

    st.markdown(
        '<div class="section-title">🔮 Booking Cancellation Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Enter booking information and let the trained machine learning model predict the booking status.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        hotel = st.selectbox(
            "🏨 Hotel Type",
            df["hotel"].dropna().unique()
        )

        lead_time = st.number_input(
            "📅 Lead Time (Days)",
            min_value=0,
            max_value=1000,
            value=30
        )

        adults = st.number_input(
            "👥 Number of Adults",
            min_value=1,
            max_value=10,
            value=2
        )

        children = st.number_input(
            "👶 Number of Children",
            min_value=0,
            max_value=10,
            value=0
        )

    with col2:

        adr = st.number_input(
            "💰 Average Daily Rate",
            min_value=0.0,
            value=float(round(df["adr"].mean(), 2))
        )

        previous_cancel = st.number_input(
            "❌ Previous Cancellations",
            min_value=0,
            max_value=20,
            value=0
        )

        customer_type = st.selectbox(
            "👤 Customer Type",
            df["customer_type"].dropna().unique()
        )

        deposit_type = st.selectbox(
            "💳 Deposit Type",
            df["deposit_type"].dropna().unique()
        )

    st.markdown("---")

    if st.button(
        "🌳 Predict Using Actual ML Model",
        use_container_width=True
    ):

        input_data = pd.DataFrame({
            "hotel": [hotel],
            "lead_time": [lead_time],
            "adults": [adults],
            "children": [children],
            "adr": [adr],
            "previous_cancellations": [previous_cancel],
            "customer_type": [customer_type],
            "deposit_type": [deposit_type]
        })

        prediction = model.predict(input_data)[0]

        probability = model.predict_proba(input_data)[0]

        cancellation_probability = probability[1] * 100

        if prediction == 1:

            st.error(
                f"❌ Booking is predicted to be CANCELLED "
                f"({cancellation_probability:.2f}% probability)"
            )

        else:

            st.success(
                f"✅ Booking is predicted to be NOT CANCELLED "
                f"({probability[0] * 100:.2f}% probability)"
            )

        st.markdown(
            '<div class="section-title">Prediction Details</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Prediction",
            "Cancelled" if prediction == 1 else "Not Cancelled"
        )

        col2.metric(
            "Cancellation Probability",
            f"{cancellation_probability:.2f}%"
        )

        col3.metric(
            "Model",
            "Random Forest"
        )


# =========================================================
# ACTUAL ML RESULT
# =========================================================

elif page == "🌳 Actual ML Result":

    st.markdown(
        '<div class="section-title">🌳 Actual ML Result</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Actual results generated from the trained Random Forest classification model.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="prediction-box">
        <div class="prediction-title">
            🌳 Random Forest Classifier
        </div>
    </div>

    <div style="
        background: linear-gradient(135deg, #102d3d, #1c5268);
        color: #f5f7f8;
        padding: 0px 35px 30px 35px;
        margin-top: -30px;
        border-radius: 0px 0px 24px 24px;
        font-size: 16px;
        line-height: 1.8;
    ">
        The model is trained using historical hotel booking data
        and evaluated using unseen test data.
        It predicts whether a hotel booking is likely to be
        cancelled or not cancelled.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">📊 Evaluation Metrics</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "🎯 Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "🔎 Precision",
        f"{precision * 100:.2f}%"
    )

    col3.metric(
        "📌 Recall",
        f"{recall * 100:.2f}%"
    )

    col4.metric(
        "⚖️ F1 Score",
        f"{f1 * 100:.2f}%"
    )

    st.markdown(
        '<div class="section-title">📊 Confusion Matrix</div>',
        unsafe_allow_html=True
    )

    confusion_df = pd.DataFrame(
        cm,
        index=[
            "Actual Not Cancelled",
            "Actual Cancelled"
        ],
        columns=[
            "Predicted Not Cancelled",
            "Predicted Cancelled"
        ]
    )

    fig = px.imshow(
        confusion_df,
        text_auto=True,
        aspect="auto",
        title="Confusion Matrix"
    )

    fig.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown(
        '<div class="section-title">📋 Classification Report</div>',
        unsafe_allow_html=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

    st.markdown(
        '<div class="section-title">🌳 Feature Importance</div>',
        unsafe_allow_html=True
    )

    preprocessing = model.named_steps["preprocessing"]

    rf_model = model.named_steps["model"]

    feature_names = preprocessing.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": rf_model.feature_importances_
    })

    importance_df = (
        importance_df
        .sort_values(
            "Importance",
            ascending=False
        )
        .head(15)
    )

    fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top Features Influencing the Model"
    )

    fig.update_layout(
        template="plotly_white",
        yaxis={
            "categoryorder": "total ascending"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown(
        '<div class="section-title">💡 Insights & Conclusion</div>',
        unsafe_allow_html=True
    )

    st.markdown(f"""
    <div class="insight-box">
        <b>📌 Model Performance</b><br>
        The Random Forest model achieved an accuracy of
        <b>{accuracy * 100:.2f}%</b> on the test dataset.
    </div>

    <div class="insight-box">
        <b>🔎 Precision</b><br>
        The model achieved a precision of
        <b>{precision * 100:.2f}%</b>.
        This represents the proportion of predicted cancellations
        that were actually cancelled.
    </div>

    <div class="insight-box">
        <b>📌 Recall</b><br>
        The model achieved a recall of
        <b>{recall * 100:.2f}%</b>.
        This represents the proportion of actual cancellations
        identified by the model.
    </div>

    <div class="insight-box">
        <b>⚖️ F1 Score</b><br>
        The model achieved an F1 score of
        <b>{f1 * 100:.2f}%</b>.
        This combines precision and recall into one metric.
    </div>

    <div class="insight-box">
        <b>🏨 Business Insight</b><br>
        The prediction model can be used as a decision-support tool
        to identify bookings that may have a higher likelihood of
        cancellation.
    </div>

    <div class="insight-box">
        <b>✅ Conclusion</b><br>
        Hotel Insight combines data preprocessing, interactive
        visualization and machine learning to analyze historical
        hotel booking behavior and predict potential booking
        cancellations.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# MODEL PERFORMANCE
# =========================================================

elif page == "🧠 Model Performance":

    st.markdown(
        '<div class="section-title">🧠 Model Performance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">'
        'Actual performance metrics generated from the trained machine learning model.'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "🎯 Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "🔎 Precision",
        f"{precision * 100:.2f}%"
    )

    col3.metric(
        "📌 Recall",
        f"{recall * 100:.2f}%"
    )

    col4.metric(
        "⚖️ F1 Score",
        f"{f1 * 100:.2f}%"
    )

    st.markdown(
        '<div class="section-title">📊 Confusion Matrix</div>',
        unsafe_allow_html=True
    )

    confusion_df = pd.DataFrame(
        cm,
        index=[
            "Actual Not Cancelled",
            "Actual Cancelled"
        ],
        columns=[
            "Predicted Not Cancelled",
            "Predicted Cancelled"
        ]
    )

    fig = px.imshow(
        confusion_df,
        text_auto=True,
        aspect="auto",
        title="Actual vs Predicted Bookings"
    )

    fig.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown(
        '<div class="section-title">📋 Classification Report</div>',
        unsafe_allow_html=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

    st.markdown(
        '<div class="section-title">🌳 Model Used</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="insight-box">
        <b>Random Forest Classifier</b><br>
        The model combines multiple decision trees to classify
        hotel bookings into cancelled and not cancelled categories.
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# INSIGHTS
# =========================================================

elif page == "💡 Insights":

    st.markdown(
        '<div class="section-title">💡 Hotel Booking Insights</div>',
        unsafe_allow_html=True
    )

    cancellation_rate = df["is_canceled"].mean() * 100

    average_lead = df["lead_time"].mean()

    average_adr = df["adr"].mean()

    hotel_cancel = (
        df.groupby("hotel")["is_canceled"]
        .mean() * 100
    )

    highest_cancel_hotel = hotel_cancel.idxmax()

    highest_cancel_rate = hotel_cancel.max()

    st.markdown(f"""
    <div class="insight-box">
        <b>📌 Overall Cancellation</b><br>
        Approximately <b>{cancellation_rate:.2f}%</b> of bookings
        in the dataset are marked as cancelled.
    </div>

    <div class="insight-box">
        <b>📌 Booking Lead Time</b><br>
        The average booking lead time is approximately
        <b>{average_lead:.1f} days</b>.
    </div>

    <div class="insight-box">
        <b>📌 Average Daily Rate</b><br>
        The overall average daily rate is approximately
        <b>{average_adr:.2f}</b>.
    </div>

    <div class="insight-box">
        <b>📌 Hotel Comparison</b><br>
        <b>{highest_cancel_hotel}</b> has the highest cancellation
        rate in this dataset at approximately
        <b>{highest_cancel_rate:.2f}%</b>.
    </div>

    <div class="insight-box">
        <b>🤖 Machine Learning Insight</b><br>
        The Random Forest model uses booking characteristics
        to identify patterns associated with cancellation.
    </div>

    <div class="insight-box">
        <b>💡 Business Conclusion</b><br>
        Historical booking data can help hotel management identify
        cancellation patterns and use prediction results as an
        additional decision-support tool.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">📊 Cancellation by Hotel Type</div>',
        unsafe_allow_html=True
    )

    hotel_cancel_df = hotel_cancel.reset_index()

    hotel_cancel_df.columns = [
        "Hotel",
        "Cancellation Rate"
    ]

    fig = px.bar(
        hotel_cancel_df,
        x="Hotel",
        y="Cancellation Rate",
        title="Cancellation Rate by Hotel Type",
        text_auto=".2f"
    )

    fig.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ================= ABOUT =================
elif page == "ℹ️ About":

    st.markdown("""
    <div class="hero">
        <div class="hero-content">
            <div class="hero-small">DATA ANALYTICS • MACHINE LEARNING</div>
            <div class="hero-title">ℹ️ About Hotel Insight</div>
            <div class="gold-line"></div>
            <div class="hero-text">
                A data-driven application for understanding hotel booking
                behavior and predicting booking cancellations.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            '<div class="section-title">🎯 Project Objective</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="insight-box">
            The objective of <b>Hotel Insight</b> is to analyze historical
            hotel booking data, identify cancellation patterns and develop
            a machine learning model capable of predicting booking
            cancellations.
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown(
            '<div class="section-title">🛠️ Technology Stack</div>',
            unsafe_allow_html=True
        )

        st.markdown(""" <div class="insight-box"> <div class="tech-item"> <b>🐍 Python</b> — Programming language used for data analysis and machine learning. </div> <div class="tech-item"> <b>📊 Pandas</b> — Used for data manipulation, cleaning and preprocessing. </div> <div class="tech-item"> <b>📈 Plotly</b> — Used to create interactive charts and visualizations. </div> <div class="tech-item"> <b>🤖 Scikit-learn</b> — Used for preprocessing, model training and evaluation. </div> <div class="tech-item"> <b>🌳 Random Forest</b> — Machine learning algorithm used for cancellation classification. </div> <div class="tech-item"> <b>🌐 Streamlit</b> — Used to develop the interactive web application. </div> </div> """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">🔄 Project Workflow</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="insight-box">
        📂 Dataset
        →
        🧹 Preprocessing
        →
        📊 Exploratory Data Analysis
        →
        📈 Visualization
        →
        🤖 Machine Learning
        →
        🔮 Prediction
        →
        💡 Insights
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        🏨 Hotel Insight<br>
        Hotel Booking Cancellation Analysis & Prediction
    </div>
    """, unsafe_allow_html=True)