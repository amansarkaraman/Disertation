#This shows which words strongly influence sentiment.
import joblib
import pandas as pd

model = joblib.load("sentiment_model.pkl")

vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["clf"]

words = vectorizer.get_feature_names_out()
weights = classifier.coef_[0]

df = pd.DataFrame({
    "word": words,
    "weight": weights
})

print("\nTop positive words:")
print(df.sort_values("weight", ascending=False).head(10))

print("\nTop negative words:")
print(df.sort_values("weight").head(10))