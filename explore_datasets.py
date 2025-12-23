import pandas as pd
import os


def explore_csv_file(file_path):
    """
    Explore the structure of a CSV file and print summary information
    """
    print(f"\n{'=' * 50}")
    print(f"EXPLORING: {os.path.basename(file_path)}")
    print(f"{'=' * 50}")

    try:
        # Read the CSV file
        df = pd.read_csv(file_path)

        # Basic information
        print(f"File size: {os.path.getsize(file_path) / (1024 * 1024):.2f} MB")
        print(f"Number of rows: {df.shape[0]}")
        print(f"Number of columns: {df.shape[1]}")

        # Column names and types
        print("\nColumns:")
        for col in df.columns:
            print(f"  - {col} ({df[col].dtype})")

        # Sample data from each column
        print("\nSample data (first row):")
        for col in df.columns:
            value = df[col].iloc[0]
            # Truncate long text values
            if isinstance(value, str) and len(value) > 100:
                value = value[:100] + "..."
            print(f"  - {col}: {value}")

        # Check for potential label columns
        print("\nPotential label columns:")
        for col in df.columns:
            unique_values = df[col].nunique()
            if unique_values < 10:  # Assuming labels have few unique values
                print(f"  - {col}: {df[col].unique()}")

        # Check for text columns
        print("\nPotential text columns:")
        for col in df.columns:
            if df[col].dtype == 'object':  # String columns
                # Check if column contains long text
                avg_len = df[col].astype(str).apply(len).mean()
                if avg_len > 50:  # Assuming text columns have longer average length
                    print(f"  - {col}: avg length = {avg_len:.2f} characters")

    except Exception as e:
        print(f"Error exploring file: {e}")


def main():
    # List of CSV files to explore
    csv_files = [
        'CEAS_08.csv',
        'Enron.csv',
        'Ling.csv',
        'Nazario.csv',
        'Nigerian_Fraud.csv',
        'SpamAssasin.csv'
    ]

    # Explore each file
    for file in csv_files:
        if os.path.exists(file):
            explore_csv_file(file)
        else:
            print(f"\nFile not found: {file}")


if __name__ == "__main__":
    main()