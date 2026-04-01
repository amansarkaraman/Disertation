# download_amazon_dataset.py

import pandas as pd
from datasets import load_dataset


def download_dataset(sample_size=6000):
    """
    Download Amazon reviews dataset and save it as CSV and Excel.
    """

    print("Downloading Amazon dataset...")

    # Download dataset
    dataset = load_dataset("amazon_polarity")

    print("Dataset downloaded successfully.")

    print(f"Selecting {sample_size} reviews...")

    # Shuffle and select sample
    df = dataset["train"].shuffle(seed=42).select(range(sample_size)).to_pandas()

    # Combine title and content into one column
    df["review_text"] = df["title"].fillna("") + " " + df["content"].fillna("")

    # Convert numeric label to text label
    df["sentiment"] = df["label"].map({
        0: "negative",
        1: "positive"
    })

    # Keep useful columns
    df = df[["review_text", "sentiment"]]

    print("\nFirst 5 rows:")
    print(df.head())

    # Save CSV
    csv_file = "amazon_reviews_6000.csv"
    df.to_csv(csv_file, index=False)

    print(f"\nCSV file saved as: {csv_file}")

    # Save Excel
    excel_file = "amazon_reviews_6000.xlsx"
    df.to_excel(excel_file, index=False)

    print(f"Excel file saved as: {excel_file}")

    print("\nDownload completed successfully.")

    print("\nTotal rows downloaded:")
    print(len(df))


if __name__ == "__main__":
    download_dataset()