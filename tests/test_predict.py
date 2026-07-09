"""
Unit tests for the inference pipeline.

These test the PLUMBING (structure, types, edge cases) rather than exact
model outputs — a fine-tuned model's predictions aren't deterministic enough
to assert exact strings, so we verify the pipeline behaves correctly instead.

Run from the project root:
    PYTHONPATH=src python -m pytest tests/ -v
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import config
from predict import predict_entities


SAMPLE_CONTRACT = """THIS DISTRIBUTOR AGREEMENT is made by and between
Electric City Corp., a Delaware corporation ("Company") and
Electric City of Illinois LLC ("Distributor") this 7th day of September, 1999.
This Agreement shall be governed by the laws of the State of Illinois."""


def test_returns_dict():
    """Output should always be a dictionary."""
    result = predict_entities(SAMPLE_CONTRACT)
    assert isinstance(result, dict)


def test_entity_keys_are_valid():
    """Every returned key must be one of our defined entities."""
    result = predict_entities(SAMPLE_CONTRACT)
    for key in result:
        assert key in config.ENTITY_TO_CUAD, f"Unexpected entity: {key}"


def test_values_are_lists_of_strings():
    """Each entity maps to a list of non-empty strings."""
    result = predict_entities(SAMPLE_CONTRACT)
    for entity, values in result.items():
        assert isinstance(values, list)
        for v in values:
            assert isinstance(v, str)
            assert len(v) > 0


def test_empty_input():
    """Empty text should not crash; should return a dict (likely empty)."""
    result = predict_entities("")
    assert isinstance(result, dict)


def test_no_entity_text():
    """Plain text with no legal entities should not crash."""
    result = predict_entities("The quick brown fox jumps over the lazy dog.")
    assert isinstance(result, dict)


def test_finds_some_entities():
    """On a clear contract, the model should find at least one entity.
    (Loose check — we don't assert WHICH entity, just that extraction works.)"""
    result = predict_entities(SAMPLE_CONTRACT)
    assert len(result) > 0, "Expected at least one entity from a clear contract"


def test_long_text_chunking():
    """A very long contract (forces multiple chunks) should not crash."""
    long_text = SAMPLE_CONTRACT * 50  # repeat to exceed 512 tokens
    result = predict_entities(long_text)
    assert isinstance(result, dict)