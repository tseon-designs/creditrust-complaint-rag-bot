import pandas as pd
import numpy as np
import re
import os
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(filepath):
    """Loads the dataset."""
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        print("Please place the dataset in the correct location or provide the correct path.")
        return None
    return pd.read_csv(filepath)

def perform_eda(df):
    """Performs exploratory data analysis."""
    print("--- Exploratory Data Analysis ---")
    print(f"Total number of records: {len(df)}")
    
    # Analyze the distribution of complaints across products
    print("\nDistribution of complaints across products:")
    product_counts = df['Product'].value_counts()
    print(product_counts)
    
    # Visualize product distribution
    plt.figure(figsize=(10, 6))
    sns.countplot(y='Product', data=df, order=df['Product'].value_counts().index)
    plt.title('Distribution of Complaints by Product')
    plt.tight_layout()
    plt.savefig('notebooks/product_distribution.png')
    print("Saved product distribution plot to notebooks/product_distribution.png")

    # Count complaints with and without narratives
    narrative_col = 'Consumer complaint narrative'
    has_narrative = df[narrative_col].notna().sum()
    no_narrative = df[narrative_col].isna().sum()
    print(f"\nComplaints with narratives: {has_narrative}")
    print(f"Complaints without narratives: {no_narrative}")

    # Calculate and visualize consumer narrative length (word count)
    # Only for those with narratives
    df_narratives = df[df[narrative_col].notna()].copy()
    df_narratives['narrative_length'] = df_narratives[narrative_col].apply(lambda x: len(str(x).split()))
    
    print("\nNarrative Length Statistics:")
    print(df_narratives['narrative_length'].describe())
    
    plt.figure(figsize=(10, 6))
    sns.histplot(df_narratives['narrative_length'], bins=50, kde=True)
    plt.title('Distribution of Consumer Narrative Lengths (Word Count)')
    plt.xlabel('Word Count')
    plt.ylabel('Frequency')
    plt.xlim(0, df_narratives['narrative_length'].quantile(0.99)) # exclude top 1% outliers for better visualization
    plt.tight_layout()
    plt.savefig('notebooks/narrative_length_distribution.png')
    print("Saved narrative length distribution plot to notebooks/narrative_length_distribution.png")

def preprocess_data(df, output_path):
    """Filters and cleans the dataset."""
    print("\n--- Data Preprocessing ---")
    # 1. Filter the dataset:
    # Retain only records for the four specified products
    target_products = ['Credit card', 'Personal loan', 'Savings account', 'Money transfer']
    
    # We might need to map exact product names if they differ slightly in the dataset
    # E.g., 'Credit card or prepaid card', 'Money transfer, virtual currency, or money service'
    # For now, let's assume the exact strings or use a substring match
    def match_product(p):
        p_lower = str(p).lower()
        if 'credit card' in p_lower: return 'Credit Card'
        if 'personal loan' in p_lower: return 'Personal Loan'
        if 'savings account' in p_lower: return 'Savings Account'
        if 'money transfer' in p_lower: return 'Money Transfer'
        return None

    df['mapped_product'] = df['Product'].apply(match_product)
    df_filtered = df[df['mapped_product'].notna()].copy()
    print(f"Records after filtering by target products: {len(df_filtered)}")

    # Remove records with empty consumer complaint narrative fields
    df_filtered = df_filtered[df_filtered['Consumer complaint narrative'].notna()]
    print(f"Records after removing empty narratives: {len(df_filtered)}")

    # 2. Clean the text narratives
    def clean_text(text):
        if not isinstance(text, str):
            return text
        # Lowercase text
        text = text.lower()
        # Remove special characters
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        # Remove boilerplate text
        text = text.replace('i am writing to file a complaint', '')
        text = text.replace('xxxx', '') # Often used to redact PII in CFPB data
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    print("Cleaning text narratives...")
    df_filtered['cleaned_narrative'] = df_filtered['Consumer complaint narrative'].apply(clean_text)

    # Remove empty narratives after cleaning
    df_filtered = df_filtered[df_filtered['cleaned_narrative'] != '']
    print(f"Records after text cleaning: {len(df_filtered)}")

    # Save to data/processed/filtered_complaints.csv
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_filtered.to_csv(output_path, index=False)
    print(f"Saved processed data to {output_path}")

if __name__ == "__main__":
    raw_data_path = "data/raw/complaints.csv"
    processed_data_path = "data/processed/filtered_complaints.csv"
    
    df = load_data(raw_data_path)
    if df is not None:
        perform_eda(df)
        preprocess_data(df, processed_data_path)
