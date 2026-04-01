import joblib

# Load the model
model = joblib.load("sentiment_model.pkl")

print("Model loaded successfully")

# Show the pipeline steps
print("\nPipeline steps:")
print(model)

# Show model type
print("\nModel type:")
print(type(model))