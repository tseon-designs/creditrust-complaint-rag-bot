import pandas as pd
import numpy as np
import re
import os
import matplotlib.pyplot as plt
import seaborn as sns

def match_product(p):
    p_lower = str(p).lower()
    if 'credit card' in p_lower: return 'Credit Card'
    if 'personal loan' in p_lower: return 'Personal Loan'
    if 'savings account' in p_lower: return 'Savings Account'
    if 'money transfer' in p_lower: return 'Money Transfer'
    return None

def clean_text(text):
    if not isinstance(text, str):
        return ""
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

def process_dataset(filepath, processed_path):
    """Processes the dataset in chunks to prevent memory issues."""
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    print("--- Starting Chunked Exploratory Data Analysis & Preprocessing ---")
    chunk_size = 50000
    total_records = 0
    blank_narratives = 0
    product_distribution = {}
    
    # We will sample narrative lengths to build the distribution plot without loading everything in memory
    sample_narrative_lengths = []
    max_samples = 100000
    
    # Ensure processed directory exists
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    
    # Open output file and write header
    first_chunk = True
    
    print("Reading data in chunks of 50,000 rows...")
    chunk_idx = 0
    for chunk in pd.read_csv(filepath, chunksize=chunk_size, low_memory=False):
        chunk_idx += 1
        total_records += len(chunk)
        
        # 1. Product Distribution
        for p, count in chunk['Product'].value_counts().items():
            product_distribution[p] = product_distribution.get(p, 0) + count
            
        # 2. Blank Narratives
        narrative_col = 'Consumer complaint narrative'
        blank_in_chunk = chunk[narrative_col].isna().sum()
        blank_narratives += blank_in_chunk
        
        # 3. Sample narrative lengths for EDA plot
        valid_narratives = chunk[chunk[narrative_col].notna()][narrative_col]
        if len(sample_narrative_lengths) < max_samples and len(valid_narratives) > 0:
            lengths = valid_narratives.sample(
                n=min(len(valid_narratives), max_samples - len(sample_narrative_lengths)),
                random_state=42
            ).apply(lambda x: len(str(x).split()))
            sample_narrative_lengths.extend(lengths.tolist())
            
        # 4. Filter and clean the data
        chunk['mapped_product'] = chunk['Product'].apply(match_product)
        chunk_filtered = chunk[chunk['mapped_product'].notna()].copy()
        chunk_filtered = chunk_filtered[chunk_filtered[narrative_col].notna()]
        
        if len(chunk_filtered) > 0:
            chunk_filtered['cleaned_narrative'] = chunk_filtered[narrative_col].apply(clean_text)
            chunk_filtered = chunk_filtered[chunk_filtered['cleaned_narrative'] != '']
            
            # Write to output file
            if first_chunk:
                chunk_filtered.to_csv(processed_path, index=False, mode='w')
                first_chunk = False
            else:
                chunk_filtered.to_csv(processed_path, index=False, mode='a', header=False)
                
        print(f"Processed chunk {chunk_idx}: {total_records:,} rows total...", end='\r')
        
    print(f"\nFinished reading. Total raw records: {total_records:,}")
    print(f"Total rows with blank narratives: {blank_narratives:,}")
    
    # Print and save Product Distribution Plot
    print("\nDistribution of complaints across products (Top 10):")
    sorted_products = sorted(product_distribution.items(), key=lambda x: x[1], reverse=True)
    for p, c in sorted_products[:10]:
        print(f"  {p}: {c:,}")
        
    os.makedirs('notebooks', exist_ok=True)
    
    # Save product distribution plot
    plt.figure(figsize=(12, 6))
    top_p = dict(sorted_products[:10])
    sns.barplot(y=list(top_p.keys()), x=list(top_p.values()), palette='viridis')
    plt.title('Distribution of Complaints by Product')
    plt.xlabel('Count')
    plt.tight_layout()
    plt.savefig('notebooks/product_distribution.png')
    plt.close()
    print("Saved product distribution plot to notebooks/product_distribution.png")
    
    # Narrative Length Distribution
    if sample_narrative_lengths:
        lengths_series = pd.Series(sample_narrative_lengths)
        print("\nNarrative Length Statistics (Sampled):")
        print(lengths_series.describe())
        
        plt.figure(figsize=(10, 6))
        sns.histplot(lengths_series, bins=50, kde=True)
        plt.title('Distribution of Consumer Narrative Lengths (Word Count)')
        plt.xlabel('Word Count')
        plt.ylabel('Frequency')
        plt.xlim(0, lengths_series.quantile(0.99)) # exclude top 1% outliers
        plt.tight_layout()
        plt.savefig('notebooks/narrative_length_distribution.png')
        plt.close()
        print("Saved narrative length distribution plot to notebooks/narrative_length_distribution.png")
        
    # Print output statistics
    if os.path.exists(processed_path):
        processed_size = os.path.getsize(processed_path)
        print(f"\nSaved processed data to {processed_path} ({processed_size / (1024*1024):.2f} MB)")
    else:
        print("\nWarning: No filtered complaints were saved. Check product mapping.")

if __name__ == "__main__":
    raw_data_path = "data/raw/complaints.csv"
    processed_data_path = "data/processed/filtered_complaints.csv"
    process_dataset(raw_data_path, processed_data_path)
