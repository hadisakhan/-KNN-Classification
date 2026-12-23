
import streamlit as st
import pandas as pd
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Page Configuration
st.set_page_config(
    page_title="KNN Classification App",
    page_icon="🌸",
    layout="wide"
)

# Load Saved Models
knn = joblib.load("knn_model.pkl")
feature_names = joblib.load("feature_names.pkl")
target_names = joblib.load("target_names.pkl")

# Dataset and Accuracy
iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

accuracy = accuracy_score(y_test, knn.predict(X_test))

# Custom Styling
st.markdown("""
<style>
.main {
    background-color: #f5f8ff;
}
.title {
    color: #2457a7;
    text-align: center;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #555;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="title">🌸 KNN Classification System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Iris Flower Prediction</div>',
    unsafe_allow_html=True
)

st.write("---")

# Dashboard Metrics
col1, col2, col3 = st.columns(3)

col1.metric("Model", "KNN")
col2.metric("Accuracy", f"{accuracy * 100:.1f}%")
col3.metric("Dataset", "Iris")

st.write("---")

# Sidebar
st.sidebar.title("🌼 Flower Features")
st.sidebar.write("Enter flower measurements:")

sepal_length = st.sidebar.slider(
    "Sepal Length (cm)", 4.0, 8.0, 5.1, 0.1
)

sepal_width = st.sidebar.slider(
    "Sepal Width (cm)", 2.0, 4.5, 3.5, 0.1
)

petal_length = st.sidebar.slider(
    "Petal Length (cm)", 1.0, 7.0, 1.4, 0.1
)

petal_width = st.sidebar.slider(
    "Petal Width (cm)", 0.1, 2.5, 0.2, 0.1
)

# Main Prediction Section
st.subheader("🔍 Predict Iris Flower")

if st.button("Predict Flower", type="primary", use_container_width=True):

    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=feature_names
    )

    prediction = knn.predict(input_data)[0]
    probabilities = knn.predict_proba(input_data)[0]

    predicted_flower = target_names[prediction]

    st.success(f"Predicted Flower: {predicted_flower.capitalize()} 🌸")

    st.subheader("Prediction Confidence")

    probability_df = pd.DataFrame({
        "Flower": target_names,
        "Probability": probabilities
    })

    st.bar_chart(
        probability_df.set_index("Flower")
    )

    st.subheader("Input Measurements")
    st.dataframe(input_data, use_container_width=True)

# Dataset Information
st.write("---")
st.subheader("📊 About Dataset")

st.write(
    "The Iris dataset contains 150 flower samples "
    "with four features and three flower categories."
)

st.write("**Flower Categories:**")
st.write("1. Setosa")
st.write("2. Versicolor")
st.write("3. Virginica")

# Footer
st.write("---")
st.caption("KNN Classification Project | Built with Python & Streamlit")
