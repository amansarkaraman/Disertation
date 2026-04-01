import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def load_excel_data(file_path="amazon_reviews_6000.xlsx"):
    """
    Load dataset from Excel file.
    Expected columns:
      - review_text
      - sentiment
    """
    print("Loading Excel file...")
    df = pd.read_excel(file_path)

    print("\nFirst 5 rows:")
    print(df.head())

    # Keep only needed columns
    required_columns = ["review_text", "sentiment"]
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Remove rows with missing values
    df = df[required_columns].dropna().copy()

    # Standardize sentiment labels
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()

    print(f"\nTotal usable rows: {len(df)}")
    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    return df


def train_model(df):
    """
    Split data into train/test and train the model.
    """
    print("\nSplitting data into training and testing sets...")

    X = df["review_text"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")

    print("\nBuilding pipeline...")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=20000,
            ngram_range=(1, 2)
        )),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    print("Training model...")
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model, save predictions, and show metrics.
    """
    print("\nTesting model on unseen test data...")

    y_pred = model.predict(X_test)

    # Save predictions to CSV
    results_df = pd.DataFrame({
        "review_text": X_test.values,
        "actual_sentiment": y_test.values,
        "predicted_sentiment": y_pred
    })

    results_df.to_csv("test_predictions.csv", index=False)
    print("Saved test predictions to: test_predictions.csv")

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f}")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    return accuracy, cm, y_test, y_pred


def plot_confusion_matrix(cm, labels):
    """
    Show and save confusion matrix chart.
    """
    print("\nPlotting confusion matrix...")

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()

    print("Confusion matrix saved as: confusion_matrix.png")


def plot_accuracy_chart(accuracy):
    """
    Show and save a simple accuracy chart.
    """
    print("\nPlotting accuracy chart...")

    plt.figure(figsize=(6, 4))
    plt.bar(["Accuracy"], [accuracy])
    plt.ylim(0, 1)
    plt.title("Model Accuracy")
    plt.ylabel("Score")
    plt.tight_layout()
    plt.savefig("accuracy_chart.png")
    plt.show()

    print("Accuracy chart saved as: accuracy_chart.png")


def save_model(model, file_name="sentiment_model.pkl"):
    """
    Save trained model.
    """
    joblib.dump(model, file_name)
    print(f"\nTrained model saved as: {file_name}")


def load_model(file_name="sentiment_model.pkl"):
    """
    Load saved model.
    """
    print(f"\nLoading model from: {file_name}")
    return joblib.load(file_name)


def predict_new_reviews(model):
    """
    Predict sentiment for new reviews and save them.
    """
    print("\nPredicting sentiment for new reviews...")

    new_reviews = [
        "This product is amazing and works perfectly.",
        "Very poor quality. Completely disappointed.",
        "The delivery was fast and the item is good.",
        "Waste of money. I want a refund.",
        "It is okay, not the best but acceptable."
    ]

    predictions = model.predict(new_reviews)

    prediction_df = pd.DataFrame({
        "review_text": new_reviews,
        "predicted_sentiment": predictions
    })

    prediction_df.to_csv("new_review_predictions.csv", index=False)
    print("Saved new review predictions to: new_review_predictions.csv")

    print("\nSample predictions:")
    print(prediction_df)


def main():
    # Step 1: Load your Excel dataset
    df = load_excel_data("amazon_reviews_6000.xlsx")

    # Step 2: Train model
    model, X_train, X_test, y_train, y_test = train_model(df)

    # Step 3: Evaluate model
    accuracy, cm, y_test, y_pred = evaluate_model(model, X_test, y_test)

    # Step 4: Plot confusion matrix
    labels = sorted(df["sentiment"].unique())
    plot_confusion_matrix(cm, labels)

    # Step 5: Plot accuracy chart
    plot_accuracy_chart(accuracy)

    # Step 6: Save trained model
    save_model(model)

    # Step 7: Load trained model
    loaded_model = load_model()

    # Step 8: Predict sentiment for new reviews
    predict_new_reviews(loaded_model)


if __name__ == "__main__":
    main()