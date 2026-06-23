"""
tests/test_data_processing.py
──────────────────────────────────────────────────────────────────────────────
Unit tests for src/data_processing.py (Task 2 – sampling & chunking logic).
"""

import pandas as pd
import pytest
from src.data_processing import stratify_sample


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """A synthetic dataframe mimicking the filtered complaints CSV."""
    data = {
        "mapped_product": (
            ["Credit Card"] * 600
            + ["Personal Loan"] * 250
            + ["Savings Account"] * 100
            + ["Money Transfer"] * 50
        ),
        "cleaned_narrative": [
            "sample complaint text about issue number " + str(i)
            for i in range(1000)
        ],
        "Complaint ID": list(range(1000)),
    }
    return pd.DataFrame(data)


# ── stratify_sample tests ─────────────────────────────────────────────────────

class TestStratifySample:
    def test_output_size_matches_requested(self, sample_df):
        """Sample size should be at most sample_size records."""
        result = stratify_sample(sample_df, sample_size=400)
        assert len(result) <= 400

    def test_all_products_represented(self, sample_df):
        """Every product category in the original data should appear in the sample."""
        result = stratify_sample(sample_df, sample_size=400)
        original_products = set(sample_df["mapped_product"].unique())
        sampled_products = set(result["mapped_product"].unique())
        assert original_products == sampled_products

    def test_proportions_roughly_preserved(self, sample_df):
        """Product proportions in the sample should stay close to the original."""
        result = stratify_sample(sample_df, sample_size=400)
        original_props = sample_df["mapped_product"].value_counts(normalize=True)
        sampled_props = result["mapped_product"].value_counts(normalize=True)
        for product in original_props.index:
            diff = abs(original_props[product] - sampled_props.get(product, 0))
            assert diff < 0.10, (
                f"Proportion mismatch for '{product}': "
                f"original={original_props[product]:.2%}, sampled={sampled_props.get(product, 0):.2%}"
            )

    def test_small_dataset_returned_whole(self):
        """If dataset is smaller than sample_size, return the full dataset."""
        small_df = pd.DataFrame(
            {
                "mapped_product": ["Credit Card"] * 50,
                "cleaned_narrative": ["text"] * 50,
            }
        )
        result = stratify_sample(small_df, sample_size=200)
        assert len(result) == 50

    def test_no_duplicate_rows(self, sample_df):
        """Stratified sample must not contain duplicate complaint IDs."""
        result = stratify_sample(sample_df, sample_size=400)
        assert result["Complaint ID"].nunique() == len(result)

    def test_reproducible_with_same_seed(self, sample_df):
        """Two runs with the same random_state should produce identical samples."""
        r1 = stratify_sample(sample_df, sample_size=300)
        r2 = stratify_sample(sample_df, sample_size=300)
        pd.testing.assert_frame_equal(
            r1.reset_index(drop=True),
            r2.reset_index(drop=True),
        )
