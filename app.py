#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import streamlit as st
import joblib

# Load saved model
model = joblib.load("models/best_model.pkl")

# App title
st.title("Customer Complaint Classification")

st.write("Enter your financial complaint below.")

# User input
complaint = st.text_area("Enter Complaint")

# Prediction
if st.button("Predict Category"):

    if complaint.strip():

        prediction = model.predict([complaint])[0]

        st.success("Predicted Category:")
        st.write(prediction)

        probabilities = model.predict_proba([complaint])[0]

        st.subheader("Probability Scores")

        for category, score in zip(model.classes_, probabilities):
            st.write(f"{category}: {score*100:.2f}%")

    else:
        st.warning("Please enter a complaint.")


# In[1]:


get_ipython().system('pip install streamlit')


# In[4]:


get_ipython().system('streamlit run app.py')


# In[ ]:




