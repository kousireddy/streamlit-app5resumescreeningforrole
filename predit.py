import pickle

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Sample resume
resume_text = input("Enter resume text: ")

resume_vector = vectorizer.transform([resume_text])

prediction = model.predict(resume_vector)

print("Predicted Category:", prediction[0])
