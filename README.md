# 🏨 HOTEL INSIGHT
### Hotel Booking Cancellation and Prediction System

An interactive Data Analytics, Data Visualization, and Machine Learning web application that analyzes historical hotel booking data and predicts the probability of booking cancellations using a **Random Forest Classifier**.

---

## 📌 Project Overview

Hotel Insight is a data-driven web application developed to analyze hotel booking patterns, identify cancellation trends, and predict whether a hotel booking is likely to be cancelled.

The system uses historical hotel booking data containing **87,396 booking records** from City Hotels and Resort Hotels.

It combines Exploratory Data Analysis (EDA), interactive visualizations, machine learning predictions, and business insights in a user-friendly Streamlit dashboard.

The main goal is to help hotels understand customer booking behavior, identify potential cancellations, and make better business decisions.

---

## 🎯 Project Objectives

- Analyze historical hotel booking data.
- Identify booking and cancellation patterns.
- Perform data cleaning and preprocessing.
- Create interactive and animated data visualizations.
- Build a Machine Learning model to predict booking cancellations.
- Evaluate model performance using different metrics.
- Provide cancellation probability and business recommendations.
- Develop an interactive web application using Streamlit.

---

## ✨ Key Features

### 1. Executive Overview
- Total booking statistics.
- Cancellation rate.
- Average Daily Rate (ADR).
- Gross revenue and revenue at risk.
- Moving health gauges and risk radar.

### 2. Analytics & Moving Charts
- Animated bar race.
- Moving bubble matrix.
- Dynamic donut chart.
- Multi-level sunburst chart.
- Geographic booking visualizations.

### 3. Data Studio & Visualizer
- Interactive data exploration.
- Self-service data slicing.
- Custom data visualizations.

### 4. Live Predictor & What-If
- Enter new booking details.
- Predict cancellation probability.
- Display cancellation risk using a gauge.
- Show prediction verdict and recommended actions.
- Explore what-if booking scenarios.

### 5. Actual ML Intelligence
- Actual machine learning evaluation results.
- Accuracy, Precision, Recall and F1 Score.
- Confusion Matrix.
- ROC Curve.
- Feature importance.

### 6. Data Explorer & Export
- Search hotel booking records.
- Select dataset columns.
- View statistical summaries.
- Download filtered data as CSV.

### 7. Strategic Business Insights
- Understand cancellation trends.
- Identify potential business risks.
- Provide data-driven recommendations.

### 8. About Platform
- Project information.
- Technology details.
- Application overview.

---

## 📊 Dataset Description

The project uses a historical hotel booking dataset.

| Dataset Information | Details |
|---|---|
| Total Records | 87,396 |
| Hotel Types | City Hotel, Resort Hotel |
| Cancelled Bookings | 24,025 |
| Cancellation Rate | 27.49% |
| Average Daily Rate | 106.34 |
| Target Variable | `is_canceled` |

### Important Features

- `hotel` – Type of hotel.
- `lead_time` – Number of days between booking and arrival.
- `adults` – Number of adults.
- `children` – Number of children.
- `adr` – Average Daily Rate.
- `previous_cancellations` – Previous cancellations by the customer.
- `customer_type` – Type of customer.
- `deposit_type` – Deposit or payment type.
- `is_canceled` – Target variable (0 = Not Cancelled, 1 = Cancelled).

---

## 🤖 Machine Learning Model

The project uses a **Random Forest Classifier** to predict hotel booking cancellations.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Number of Estimators | 200 |
| Random State | 42 |
| Class Weight | Balanced |
| Training Data | 80% |
| Testing Data | 20% |

### Data Preprocessing

- Numerical missing values are handled using Median Imputation.
- Categorical missing values are handled using Most Frequent Imputation.
- Categorical variables are converted using One-Hot Encoding.
- Preprocessing and model training are combined using a Scikit-learn Pipeline.

---

## 📈 Model Performance

The model is evaluated on unseen test data using the following metrics:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 64.27% |
| Precision | 41.90% |
| Recall | 77.61% |
| F1 Score | 54.42% |
| ROC AUC | 0.746 |

### Confusion Matrix

| Actual / Predicted | Not Cancelled | Cancelled |
|---|---:|---:|
| Not Cancelled | 7,505 | 5,170 |
| Cancelled | 1,076 | 3,729 |

The model achieves a recall of 77.61%, meaning it identifies a significant proportion of actual cancelled bookings.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| Plotly | Interactive and animated visualizations |
| Scikit-learn | Machine Learning and model evaluation |
| Streamlit | Interactive web application |

---

## 🔄 Project Workflow

1. Dataset Collection
2. Data Loading
3. Data Cleaning and Preprocessing
4. Feature Selection
5. Train-Test Split (80:20)
6. Exploratory Data Analysis
7. Data Visualization
8. Random Forest Model Training
9. Model Evaluation
10. Booking Cancellation Prediction
11. Streamlit Web Application

---

## 💻 Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/hotel-insight.git
```

### Step 2: Navigate to the Project Folder

```bash
cd hotel-insight
```

### Step 3: Install Required Libraries

```bash
pip install streamlit pandas plotly scikit-learn numpy
```

### Step 4: Check Project Files

Make sure the project contains the main Python application file and the required dataset.

### Step 5: Run the Application

```bash
streamlit run app.py
```

**Note:** Replace `app.py` with your actual main Python filename if it is different.

The application will open in your browser, usually at:

```text
http://localhost:8501
```

---


## 🔍 Key Findings

- The dataset contains 87,396 hotel booking records.
- Overall cancellation rate is 27.49%.
- City Hotels have more bookings than Resort Hotels.
- The Random Forest model achieves 64.27% accuracy.
- The model detects actual cancellations with 77.61% recall.
- Interactive dashboards make booking patterns easier to understand.
- The prediction module provides cancellation probability and recommended actions.

---

## ⚠️ Limitations

- The model uses only eight selected booking features.
- Cancelled bookings represent the minority class.
- The model is trained using a single historical dataset.
- Prediction quality depends on the accuracy of the booking information entered.

---

## 🚀 Future Enhancements

- Compare additional algorithms such as Logistic Regression, XGBoost and Gradient Boosting.
- Perform hyperparameter tuning to improve model performance.
- Include additional features such as country and arrival month.
- Integrate live hotel booking data.
- Improve revenue loss estimation.
- Deploy the application on a cloud platform.

---

