import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, RocCurveDisplay

# ---------------------------
# Load Random Forest model
# ---------------------------
with open("rf_model.pkl", "rb") as f:
    rf_model = pickle.load(f)

st.title("Heart Disease Prediction App")

st.write("""
Enter patient information below to predict the risk of heart disease.
""")

# ---------------------------
# User input for all 13 features
# ---------------------------
age = st.number_input("Age", 1, 120, 50)
sex = st.selectbox("Sex (0=Female,1=Male)", [0,1])
cp = st.selectbox("Chest Pain Type (0-3)", [0,1,2,3])
trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (0=False,1=True)", [0,1])
restecg = st.selectbox("Resting ECG (0-2)", [0,1,2])
thalach = st.number_input("Max Heart Rate Achieved", 50, 250, 150)
exang = st.selectbox("Exercise Induced Angina (0=No,1=Yes)", [0,1])
oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 10.0, 1.0, step=0.1)
slope = st.selectbox("Slope of ST segment (0-2)", [0,1,2])
ca = st.selectbox("Number of Major Vessels (0-3)", [0,1,2,3])
thal = st.selectbox("Thalassemia (1=Normal,2=Fixed defect,3=Reversible defect)", [1,2,3])

# ---------------------------
# Predict button
# ---------------------------
if st.button("Predict"):
    user_input = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach,
                            exang, oldpeak, slope, ca, thal]])
    
    prediction = rf_model.predict(user_input)[0]
    prob = rf_model.predict_proba(user_input)[0][1]

    if prediction == 1:
        st.error(f"High risk of Heart Disease ({prob*100:.2f}%)")
    else:
        st.success(f"Low risk of Heart Disease ({prob*100:.2f}%)")

# ---------------------------
# Optional: Visualisasi Confusion Matrix dan ROC Curve
# ---------------------------
st.subheader("Model Evaluation (on test set)")

try:
    # Load test data (opsional, kalau punya file)
    with open("X_test.pkl", "rb") as f:
        X_test = pickle.load(f)
    with open("y_test.pkl", "rb") as f:
        y_test = pickle.load(f)

    y_pred_test = rf_model.predict(X_test)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_test)
    st.write("Confusion Matrix")
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax)
    st.pyplot(fig)

    # ROC Curve
    st.write("ROC Curve")
    fig2, ax2 = plt.subplots()
    y_prob_test = rf_model.predict_proba(X_test)[:,1]
    RocCurveDisplay.from_predictions(y_test, y_prob_test, ax=ax2)
    st.pyplot(fig2)

    # Feature Importance
    st.write("Feature Importance")
    importances = rf_model.feature_importances_
    feature_names = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach',
                     'exang','oldpeak','slope','ca','thal']
    fig3, ax3 = plt.subplots()
    ax3.barh(feature_names, importances)
    ax3.set_xlabel("Importance")
    ax3.set_ylabel("Feature")
    st.pyplot(fig3)

except FileNotFoundError:
    st.info("Optional evaluation: Place X_test.pkl and y_test.pkl in folder to show metrics.")