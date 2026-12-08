#!/usr/bin/env python
# coding: utf-8

# In[ ]:
import streamlit as st
import joblib
import os

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(
    page_title="Smart Complaint Classifier",
    page_icon="💬",
    layout="centered"
)

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eef2ff, #fdf2f8);
}

.header {
    background: linear-gradient(90deg, #4338ca, #9333ea, #db2777);
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    color: white;
    margin-bottom: 25px;
}

.header h1 {
    color: white;
    font-size: 32px;
}

.header p {
    color: #fce7f3;
    font-size: 16px;
}

.stButton > button {
    background: linear-gradient(90deg, #4f46e5, #9333ea);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px;
    font-weight: bold;
}

.stButton > button:hover {
    background: #7c3aed;
    color: white;
}

.result {
    background: linear-gradient(90deg, #d1fae5, #ccfbf1);
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #6ee7b7;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 20px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "best_model.pkl"
    )
    return joblib.load(model_path)
    return joblib.load(model_path)


try:
    model = load_model()

except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()


# ---------------- HEADER ----------------
st.markdown("""
<div class="header">
    <h1>💬 Smart Complaint Classifier</h1>
    <p>AI-Powered Customer Complaint Classification System</p>
</div>
""", unsafe_allow_html=True)


# ---------------- INTRODUCTION ----------------
st.markdown("### 👋 Welcome!")

st.write(
    "Have a complaint? Enter your issue below. "
    "Our machine learning model will automatically "
    "identify its category."
)

st.divider()


# ---------------- EXAMPLES ----------------
st.markdown("### ✍️ Describe Your Complaint")

examples = {
    "Select an example": "",
    "Money transfer issue":
        "My money was deducted but the receiver has not received it.",
    "Credit card issue":
        "I was charged twice for the same credit card transaction.",
    "Account issue":
        "I cannot log into my online banking account.",
    "Loan issue":
        "My loan application has been pending for several weeks."
}

selected = st.selectbox(
    "Try an example complaint:",
    list(examples.keys())
)

complaint = st.text_area(
    "Enter your complaint here:",
    value=examples[selected],
    height=150,
    placeholder="Type your complaint in detail..."
)

st.caption(
    "💡 Tip: Explain your problem clearly for better classification."
)


# ---------------- PREDICTION ----------------
col1, col2 = st.columns(2)

with col1:
    predict = st.button(
        "🔍 Predict Category",
        use_container_width=True
    )

with col2:
    clear = st.button(
        "🗑️ Clear Complaint",
        use_container_width=True
    )


if clear:
    st.rerun()


if predict:

    if not complaint.strip():
        st.warning("⚠️ Please enter a complaint first.")

    else:
        try:
            with st.spinner("🤖 AI is analyzing your complaint..."):

                prediction = model.predict([complaint])[0]

            st.markdown("---")

            st.markdown(
                f"""
                <div class="result">
                    <h3>✅ Prediction Successful!</h3>
                    <h2>🏷️ {prediction}</h2>
                    <p>Your complaint has been classified.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ---------------- FOOTER ----------------
st.markdown("---")

st.markdown("""
<div class="footer">
    💜 Smart Complaint Classification System<br>
    Powered by Natural Language Processing & Machine Learning
</div>
""", unsafe_allow_html=True)

if hasattr(model, "predict_proba"):

    probabilities = model.predict_proba([complaint])[0]

    st.markdown("---")
    st.markdown("### 📊 Prediction Probabilities")

    for category, probability in zip(model.classes_, probabilities):

        st.write(f"**🏷️ {category}**")
        st.progress(float(probability))
        st.caption(f"Probability: {probability * 100:.2f}%")

    confidence = max(probabilities) * 100

    st.metric("🎯 Prediction Confidence", f"{confidence:.2f}%")

else:
    st.info("Probability prediction is not supported by this model.")


# In[1]:





# In[4]:





# In[ ]:




