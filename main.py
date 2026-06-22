import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.title("Credit Card Fraud Detection")

# Load Dataset
data = pd.read_csv("creditcard.csv")

# Features and Target
X = data.drop("Class", axis=1)
y = data["Class"]

# Reduce dataset size for faster execution
X = X.head(10000)
y = y.head(10000)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.subheader("Enter Transaction Details")

amount = st.number_input("Transaction Amount", min_value=0.0)
time = st.number_input("Transaction Time", min_value=0.0)

if st.button("Detect Fraud"):

    sample = X.iloc[0].copy()

    sample["Amount"] = amount
    sample["Time"] = time

    prediction = model.predict([sample])

    if prediction[0] == 1:
        st.error("Fraud Transaction Detected")
    else:
        st.success("Genuine Transaction")

st.subheader("Model Accuracy")
st.write(f"Accuracy: {accuracy:.2f}")