import streamlit as st
import pickle
import PyPDF2

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

st.title("📄 Resume Screening ML App")

uploaded_file = st.file_uploader("Upload Resume (PDF or TXT)", type=["pdf","txt"])

resume_text = ""

if uploaded_file is not None:

    if uploaded_file.type == "application/pdf":
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        for page in pdf_reader.pages:
            resume_text += page.extract_text()

    else:
        resume_text = uploaded_file.read().decode("utf-8")

    st.write("Resume Loaded")

if st.button("Predict Category"):

    if resume_text == "":
        st.warning("Upload resume first")
    else:
        resume_vector = vectorizer.transform([resume_text])
        prediction = model.predict(resume_vector)

        st.success(f"Predicted Category: {prediction[0]}")
