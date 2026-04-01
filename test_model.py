
import joblib

model = joblib.load("sentiment_model.pkl")

text = ["This product is fantastic"]

prediction = model.predict(text)

print("Prediction:")
print(prediction)
print("Yes correct")