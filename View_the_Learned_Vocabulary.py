#This shows the words the model learned from your dataset.
import joblib

model = joblib.load("sentiment_model.pkl")

vectorizer = model.named_steps["tfidf"]

vocab = vectorizer.get_feature_names_out()

print("Number of words learned:")
print(len(vocab))

print("\nFirst 20 words:")
print(vocab[:20])