from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from fastcs.coding import (
    BalancedCodebook,
    StructuredBalancedCodebook,
    minimum_pairwise_distance,
    structured_code_design,
    structured_signature_length,
    top_half_indicator,
)


@given(st.lists(st.floats(min_value=-100, max_value=100, allow_nan=False, allow_infinity=False), min_size=4, max_size=24).filter(lambda xs: len(xs) % 2 == 0))
@settings(max_examples=30)
def test_top_half_indicator_marks_exactly_half(values: list[float]) -> None:
    bits = top_half_indicator(np.array(values, dtype=float))
    assert bits.dtype == bool
    assert int(bits.sum()) == len(values) // 2


def test_balanced_codebook_rows_are_balanced_and_exactly_decodable() -> None:
    rng = np.random.default_rng(7)
    codebook = BalancedCodebook.random(size=32, length=24, rng=rng, compute_min_distance=True)
    assert np.all(codebook.codewords.sum(axis=1) == codebook.length // 2)
    assert np.unique(codebook.codewords, axis=0).shape[0] == codebook.size
    assert minimum_pairwise_distance(codebook.codewords) == codebook.min_distance
    for index in range(codebook.size):
        decoded = codebook.decode(codebook.codeword(index))
        assert decoded.index == index
        assert decoded.distance == 0


def test_balanced_codebook_decodes_corrupted_words_within_half_min_distance() -> None:
    rng = np.random.default_rng(13)
    codebook = BalancedCodebook.random(size=16, length=40, rng=rng, compute_min_distance=True)
    assert codebook.min_distance is not None
    max_flips = max(1, (codebook.min_distance - 1) // 2)

    for index in range(codebook.size):
        corrupted = codebook.codeword(index)
        flip_positions = rng.choice(codebook.length, size=max_flips, replace=False)
        corrupted[flip_positions] = ~corrupted[flip_positions]
        decoded = codebook.decode(corrupted)
        assert decoded.index == index


def test_structured_code_design_is_polylogarithmic_in_length() -> None:
    small = structured_code_design(64)
    large = structured_code_design(100_000)
    assert small.length > 0
    assert large.length > 0
    assert large.length < 20 * np.log2(100_000)
    assert structured_signature_length(100_000) == large.length


def test_structured_balanced_codebook_rows_are_balanced_and_exactly_decodable() -> None:
    codebook = StructuredBalancedCodebook.build(size=96, compute_min_distance=True)
    assert np.all(codebook.codewords.sum(axis=1) == codebook.length // 2)
    assert np.unique(codebook.codewords, axis=0).shape[0] == codebook.size
    for index in [0, 1, 7, 31, 63, 95]:
        decoded = codebook.decode(codebook.codeword(index))
        assert decoded.index == index
        assert decoded.distance == 0
    assert codebook.min_distance is None or codebook.min_distance >= codebook.design.inner_min_distance


def test_structured_balanced_codebook_tolerates_one_block_error() -> None:
    codebook = StructuredBalancedCodebook.build(size=96, compute_min_distance=False)
    index = 37
    corrupted = codebook.codeword(index)
    block_length = codebook.design.block_length
    unique_radius = max(1, (codebook.design.inner_min_distance - 1) // 2)
    flip_count = min(unique_radius, block_length // 2)
    corrupted[:flip_count] = ~corrupted[:flip_count]
    decoded = codebook.decode(corrupted)
    assert decoded.index == index


def test_structured_balanced_codebook_supports_on_demand_codewords() -> None:
    codebook = StructuredBalancedCodebook.build(size=96, compute_min_distance=False, materialize_codewords=False)
    assert codebook.codewords is None
    word = codebook.codeword(37)
    assert int(word.sum()) == codebook.length // 2
    decoded = codebook.decode(word)
    assert decoded.index == 37
