from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np


def ensure_even_length(length: int) -> int:
    """Return a positive even length suitable for a balanced binary code."""
    if length < 2:
        return 2
    return length if length % 2 == 0 else length + 1


def balanced_codeword_capacity(length: int) -> int:
    """Return the number of distinct balanced binary codewords of the given length."""
    length = ensure_even_length(length)
    return math.comb(length, length // 2)


def top_half_indicator(values: np.ndarray) -> np.ndarray:
    """Mark exactly half the entries with largest magnitude."""
    magnitudes = np.abs(np.asarray(values, dtype=float))
    if magnitudes.ndim != 1:
        raise ValueError('top_half_indicator expects a one-dimensional array')
    length = magnitudes.shape[0]
    if length % 2 != 0:
        raise ValueError('top_half_indicator requires an even-length array')

    order = np.argsort(magnitudes, kind='stable')
    bits = np.zeros(length, dtype=bool)
    bits[order[length // 2 :]] = True
    return bits


def minimum_pairwise_distance(codewords: np.ndarray) -> int | None:
    """Compute the minimum Hamming distance between codewords."""
    if codewords.ndim != 2:
        raise ValueError('codewords must be a matrix')
    count, length = codewords.shape
    if count < 2:
        return None

    best = length
    for index in range(count - 1):
        distances = np.count_nonzero(np.logical_xor(codewords[index + 1 :], codewords[index]), axis=1)
        candidate = int(distances.min())
        if candidate < best:
            best = candidate
            if best == 0:
                return 0
    return best


@dataclass(frozen=True)
class DecodeResult:
    index: int | None
    distance: int
    distance_fraction: float


@dataclass(frozen=True)
class BalancedCodebook:
    """Random balanced binary codebook with nearest-neighbor decoding.

    This remains the simple practical surrogate used by the original prototype.
    """

    codewords: np.ndarray
    max_decode_fraction: float = 0.25
    min_distance: int | None = None
    pm1_codewords: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.codewords.ndim != 2:
            raise ValueError('codewords must be a matrix')
        if self.codewords.dtype != bool:
            object.__setattr__(self, 'codewords', self.codewords.astype(bool, copy=False))
        if self.length % 2 != 0:
            raise ValueError('balanced codewords require an even block length')
        ones_per_row = np.count_nonzero(self.codewords, axis=1)
        expected = self.length // 2
        if not np.all(ones_per_row == expected):
            raise ValueError('all codewords must contain exactly half ones')
        object.__setattr__(self, 'pm1_codewords', np.where(self.codewords, 1, -1).astype(np.int16, copy=False))

    @property
    def size(self) -> int:
        return int(self.codewords.shape[0])

    @property
    def length(self) -> int:
        return int(self.codewords.shape[1])

    @property
    def ones_per_codeword(self) -> int:
        return self.length // 2

    @classmethod
    def random(
        cls,
        size: int,
        length: int,
        rng: np.random.Generator,
        *,
        max_decode_fraction: float = 0.25,
        compute_min_distance: bool = True,
    ) -> 'BalancedCodebook':
        if size < 1:
            raise ValueError('size must be positive')
        length = ensure_even_length(length)
        capacity = balanced_codeword_capacity(length)
        if size > capacity:
            raise ValueError(f'size {size} exceeds balanced-codeword capacity {capacity} for length {length}')

        codewords = np.zeros((size, length), dtype=bool)
        ones = length // 2
        seen: set[bytes] = set()
        for index in range(size):
            while True:
                codeword = np.zeros(length, dtype=bool)
                on_positions = rng.choice(length, size=ones, replace=False)
                codeword[on_positions] = True
                key = codeword.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                codewords[index] = codeword
                break
        min_distance = minimum_pairwise_distance(codewords) if compute_min_distance else None
        return cls(codewords=codewords, max_decode_fraction=max_decode_fraction, min_distance=min_distance)

    def decode(self, bits: np.ndarray, max_distance_fraction: float | None = None) -> DecodeResult:
        candidate = np.asarray(bits, dtype=bool)
        if candidate.shape != (self.length,):
            raise ValueError(f'expected a bitstring of shape {(self.length,)}, got {candidate.shape}')

        candidate_pm1 = np.where(candidate, 1, -1).astype(np.int16, copy=False)
        scores = self.pm1_codewords @ candidate_pm1
        best_index = int(np.argmax(scores))
        best_distance = int((self.length - int(scores[best_index])) // 2)
        best_fraction = best_distance / self.length

        limit_fraction = self.max_decode_fraction if max_distance_fraction is None else max_distance_fraction
        if limit_fraction is not None:
            limit_distance = math.floor(limit_fraction * self.length)
            if best_distance > limit_distance:
                return DecodeResult(index=None, distance=best_distance, distance_fraction=best_fraction)
        return DecodeResult(index=best_index, distance=best_distance, distance_fraction=best_fraction)

    def codeword(self, index: int) -> np.ndarray:
        return self.codewords[index].copy()


PRIME_TABLE = (5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    factor = 3
    while factor * factor <= value:
        if value % factor == 0:
            return False
        factor += 2
    return True


def _base_digits(value: int, base: int, length: int) -> np.ndarray:
    digits = np.zeros(length, dtype=np.int16)
    current = int(value)
    for offset in range(length):
        digits[offset] = current % base
        current //= base
    return digits


def _digits_to_int(digits: np.ndarray, base: int) -> int:
    value = 0
    place = 1
    for digit in np.asarray(digits, dtype=np.int64):
        value += int(digit) * place
        place *= base
    return int(value)


def _poly_strip(coeffs: list[int]) -> list[int]:
    while len(coeffs) > 1 and coeffs[-1] == 0:
        coeffs.pop()
    return coeffs


def _poly_eval(coeffs: np.ndarray, x: int, modulus: int) -> int:
    value = 0
    for coeff in reversed(np.asarray(coeffs, dtype=np.int64)):
        value = (value * x + int(coeff)) % modulus
    return int(value)


def _poly_divmod(dividend: list[int], divisor: list[int], modulus: int) -> tuple[list[int], list[int]]:
    numerator = [value % modulus for value in dividend]
    denominator = _poly_strip([value % modulus for value in divisor])
    if len(denominator) == 1 and denominator[0] == 0:
        raise ZeroDivisionError('polynomial division by zero')

    quotient = [0] * max(1, len(numerator) - len(denominator) + 1)
    inverse_lead = pow(denominator[-1], -1, modulus)

    while len(numerator) >= len(denominator) and not (len(numerator) == 1 and numerator[0] == 0):
        degree_gap = len(numerator) - len(denominator)
        scale = numerator[-1] * inverse_lead % modulus
        quotient[degree_gap] = scale
        for offset, coeff in enumerate(denominator):
            position = degree_gap + offset
            numerator[position] = (numerator[position] - scale * coeff) % modulus
        _poly_strip(numerator)

    return _poly_strip(quotient), _poly_strip(numerator)


def _solve_linear_system_mod(matrix: list[list[int]], rhs: list[int], modulus: int) -> list[int] | None:
    row_count = len(matrix)
    if row_count == 0:
        return []
    col_count = len(matrix[0])
    augmented = [row[:] + [rhs_value % modulus] for row, rhs_value in zip(matrix, rhs, strict=True)]
    pivot_columns: list[int] = []
    pivot_row = 0

    for column in range(col_count):
        pivot = None
        for row in range(pivot_row, row_count):
            if augmented[row][column] % modulus != 0:
                pivot = row
                break
        if pivot is None:
            continue
        augmented[pivot_row], augmented[pivot] = augmented[pivot], augmented[pivot_row]
        inverse = pow(augmented[pivot_row][column], -1, modulus)
        for entry in range(column, col_count + 1):
            augmented[pivot_row][entry] = augmented[pivot_row][entry] * inverse % modulus
        for row in range(row_count):
            if row == pivot_row:
                continue
            factor = augmented[row][column] % modulus
            if factor == 0:
                continue
            for entry in range(column, col_count + 1):
                augmented[row][entry] = (augmented[row][entry] - factor * augmented[pivot_row][entry]) % modulus
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == row_count:
            break

    for row in range(row_count):
        if all(augmented[row][column] % modulus == 0 for column in range(col_count)):
            if augmented[row][col_count] % modulus != 0:
                return None

    solution = [0] * col_count
    for row, column in enumerate(pivot_columns):
        solution[column] = augmented[row][col_count] % modulus
    return solution


@lru_cache(maxsize=None)
def _balanced_word_masks(length: int) -> tuple[int, ...]:
    length = ensure_even_length(length)
    masks: list[int] = []
    for on_positions in itertools.combinations(range(length), length // 2):
        word = 0
        for position in on_positions:
            word |= 1 << position
        masks.append(word)
    return tuple(masks)


@lru_cache(maxsize=None)
def _balanced_farthest_sequence(length: int) -> tuple[int, ...]:
    words = np.array(_balanced_word_masks(length), dtype=object)
    if words.size == 0:
        return tuple()

    chosen = np.zeros(words.size, dtype=bool)
    sequence: list[int] = []
    current_min = np.full(words.size, fill_value=length + 1, dtype=np.int16)
    next_index = 0

    while not chosen.all():
        chosen[next_index] = True
        chosen_word = int(words[next_index])
        sequence.append(chosen_word)
        distances = np.array([(int(word) ^ chosen_word).bit_count() for word in words], dtype=np.int16)
        current_min = np.minimum(current_min, distances)
        current_min[chosen] = -1
        if chosen.all():
            break
        next_index = int(np.argmax(current_min))

    return tuple(sequence)


@lru_cache(maxsize=None)
def _balanced_inner_code(length: int, alphabet_size: int) -> np.ndarray:
    if balanced_codeword_capacity(length) < alphabet_size:
        raise ValueError(f'balanced block length {length} cannot represent alphabet size {alphabet_size}')
    sequence = _balanced_farthest_sequence(length)
    selected = sequence[:alphabet_size]
    codewords = np.zeros((alphabet_size, length), dtype=bool)
    for row, word in enumerate(selected):
        for bit in range(length):
            codewords[row, bit] = bool((word >> bit) & 1)
    return codewords


@dataclass(frozen=True)
class StructuredCodeDesign:
    prime: int
    message_symbols: int
    outer_symbols: int
    block_length: int
    inner_min_distance: int

    @property
    def length(self) -> int:
        return self.outer_symbols * self.block_length

    @property
    def outer_distance(self) -> int:
        return self.outer_symbols - self.message_symbols + 1

    @property
    def max_symbol_errors(self) -> int:
        return max(0, (self.outer_symbols - self.message_symbols) // 2)


@lru_cache(maxsize=None)
def structured_code_design(
    size: int,
    redundancy_factor: float = 2.5,
    min_symbol_errors: int = 2,
    min_inner_distance: int = 4,
    max_prime: int = 61,
) -> StructuredCodeDesign:
    if size < 1:
        raise ValueError('size must be positive')
    if redundancy_factor <= 1.0:
        raise ValueError('redundancy_factor must exceed 1')
    if min_symbol_errors < 1:
        raise ValueError('min_symbol_errors must be positive')
    if min_inner_distance < 2:
        raise ValueError('min_inner_distance must be at least 2')

    best_design: StructuredCodeDesign | None = None
    best_score: tuple[int, int, int, int] | None = None

    for prime in PRIME_TABLE:
        if prime > max_prime or not _is_prime(prime):
            continue

        message_symbols = 1
        capacity = prime
        while capacity < size:
            capacity *= prime
            message_symbols += 1

        outer_symbols = max(math.ceil(redundancy_factor * message_symbols), message_symbols + 2 * min_symbol_errors)
        if prime <= outer_symbols:
            continue

        candidate_lengths = [length for length in range(8, 18, 2) if balanced_codeword_capacity(length) >= prime]
        for block_length in candidate_lengths:
            inner_codewords = _balanced_inner_code(block_length, prime)
            inner_distance = minimum_pairwise_distance(inner_codewords)
            if inner_distance is None or inner_distance < min_inner_distance:
                continue

            design = StructuredCodeDesign(
                prime=prime,
                message_symbols=message_symbols,
                outer_symbols=outer_symbols,
                block_length=block_length,
                inner_min_distance=int(inner_distance),
            )
            score = (design.length, -design.inner_min_distance, design.outer_symbols, design.prime)
            if best_score is None or score < best_score:
                best_score = score
                best_design = design

    if best_design is None:
        raise ValueError(f'could not construct a structured balanced code for size {size}')
    return best_design


def structured_signature_length(
    size: int,
    redundancy_factor: float = 2.5,
    min_symbol_errors: int = 2,
    min_inner_distance: int = 4,
) -> int:
    return structured_code_design(
        size=size,
        redundancy_factor=redundancy_factor,
        min_symbol_errors=min_symbol_errors,
        min_inner_distance=min_inner_distance,
    ).length


def _structured_codeword_bits(
    index: int,
    design: StructuredCodeDesign,
    inner_codewords: np.ndarray,
    evaluation_powers: np.ndarray,
) -> np.ndarray:
    digits = _base_digits(index, design.prime, design.message_symbols).astype(np.int64, copy=False)
    symbols = (digits[:, None] * evaluation_powers.astype(np.int64, copy=False)).sum(axis=0) % design.prime
    blocks = inner_codewords[np.asarray(symbols, dtype=np.intp)]
    return blocks.reshape(-1).astype(bool, copy=True)


@dataclass(frozen=True)
class StructuredBalancedCodebook:
    """Balanced concatenated code with polylog-time decoding.

    The outer code is a short Reed-Solomon style polynomial code over a prime field.
    Each outer symbol is represented by a constant-weight binary inner block, so every
    global codeword contains exactly half ones.
    """

    size: int
    design: StructuredCodeDesign
    inner_codewords: np.ndarray
    max_decode_fraction: float = 0.25
    min_distance: int | None = None
    codewords: np.ndarray | None = field(default=None, repr=False, compare=False)
    inner_pm1_codewords: np.ndarray = field(init=False, repr=False, compare=False)
    evaluation_points: np.ndarray = field(init=False, repr=False, compare=False)
    evaluation_powers: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError('size must be positive')
        if self.inner_codewords.ndim != 2 or self.inner_codewords.dtype != bool:
            raise ValueError('inner_codewords must be a boolean matrix')
        if self.length != self.design.length:
            raise ValueError('structured code length is inconsistent with the design')
        if self.inner_codewords.shape != (self.design.prime, self.design.block_length):
            raise ValueError('inner_codewords shape does not match structured design')

        if self.codewords is not None:
            codewords = np.asarray(self.codewords, dtype=bool)
            if codewords.shape != (self.size, self.design.length):
                raise ValueError('codeword matrix does not match structured design shape')
            expected = self.length // 2
            ones_per_row = np.count_nonzero(codewords, axis=1)
            if not np.all(ones_per_row == expected):
                raise ValueError('all structured codewords must contain exactly half ones')
            object.__setattr__(self, 'codewords', codewords)

        evaluation_points = np.arange(1, self.design.outer_symbols + 1, dtype=np.int16)
        powers = np.ones((self.design.message_symbols, self.design.outer_symbols), dtype=np.int16)
        for degree in range(1, self.design.message_symbols):
            powers[degree] = (powers[degree - 1] * evaluation_points) % self.design.prime

        object.__setattr__(self, 'inner_pm1_codewords', np.where(self.inner_codewords, 1, -1).astype(np.int16, copy=False))
        object.__setattr__(self, 'evaluation_points', evaluation_points)
        object.__setattr__(self, 'evaluation_powers', powers)

    @property
    def length(self) -> int:
        return int(self.design.length)

    @property
    def ones_per_codeword(self) -> int:
        return self.length // 2

    @classmethod
    def build(
        cls,
        size: int,
        *,
        max_decode_fraction: float = 0.25,
        redundancy_factor: float = 2.5,
        min_symbol_errors: int = 2,
        min_inner_distance: int = 4,
        compute_min_distance: bool = False,
        materialize_codewords: bool = True,
    ) -> 'StructuredBalancedCodebook':
        design = structured_code_design(
            size=size,
            redundancy_factor=redundancy_factor,
            min_symbol_errors=min_symbol_errors,
            min_inner_distance=min_inner_distance,
        )
        inner_codewords = _balanced_inner_code(design.block_length, design.prime)

        evaluation_points = np.arange(1, design.outer_symbols + 1, dtype=np.int64)
        powers = np.ones((design.message_symbols, design.outer_symbols), dtype=np.int64)
        for degree in range(1, design.message_symbols):
            powers[degree] = (powers[degree - 1] * evaluation_points) % design.prime

        temporary_codewords: np.ndarray | None = None
        if materialize_codewords or (compute_min_distance and size <= 256):
            temporary_codewords = np.zeros((size, design.length), dtype=bool)
            for index in range(size):
                temporary_codewords[index] = _structured_codeword_bits(index, design, inner_codewords, powers)

        if compute_min_distance and size <= 256 and temporary_codewords is not None:
            min_distance = minimum_pairwise_distance(temporary_codewords)
        else:
            min_distance = None

        return cls(
            size=size,
            design=design,
            inner_codewords=inner_codewords,
            max_decode_fraction=max_decode_fraction,
            min_distance=min_distance,
            codewords=temporary_codewords if materialize_codewords else None,
        )

    def codeword(self, index: int) -> np.ndarray:
        if index < 0 or index >= self.size:
            raise IndexError('codeword index out of range')
        if self.codewords is not None:
            return self.codewords[index].copy()
        return _structured_codeword_bits(index, self.design, self.inner_codewords, self.evaluation_powers)

    def _decode_block(self, block: np.ndarray) -> int | None:
        block_pm1 = np.where(block, 1, -1).astype(np.int16, copy=False)
        scores = self.inner_pm1_codewords @ block_pm1
        distances = (self.design.block_length - scores) // 2
        best_index = int(np.argmin(distances))
        best_distance = int(distances[best_index])
        if np.count_nonzero(distances == best_distance) > 1:
            return None

        unique_radius = max(0, (self.design.inner_min_distance - 1) // 2)
        if best_distance > unique_radius:
            return None
        return best_index

    def _decode_outer_symbols(self, symbols: list[int | None]) -> np.ndarray | None:
        modulus = self.design.prime
        known_positions = [(position + 1, symbol) for position, symbol in enumerate(symbols) if symbol is not None]
        if len(known_positions) < self.design.message_symbols:
            return None

        max_errors = min(self.design.max_symbol_errors, (len(known_positions) - self.design.message_symbols) // 2)
        for error_count in range(max_errors, -1, -1):
            unknowns = self.design.message_symbols + 2 * error_count
            if len(known_positions) < unknowns:
                continue

            matrix: list[list[int]] = []
            rhs: list[int] = []
            for x_value, y_value in known_positions:
                row = [0] * unknowns
                power = 1
                for degree in range(error_count):
                    row[degree] = (y_value * power) % modulus
                    power = (power * x_value) % modulus
                power = 1
                for degree in range(self.design.message_symbols + error_count):
                    row[error_count + degree] = (-power) % modulus
                    power = (power * x_value) % modulus
                rhs.append((-y_value * pow(x_value, error_count, modulus)) % modulus)
                matrix.append(row)

            solution = _solve_linear_system_mod(matrix, rhs, modulus)
            if solution is None:
                continue

            error_locator = solution[:error_count] + [1]
            numerator = solution[error_count:]
            quotient, remainder = _poly_divmod(numerator, error_locator, modulus)
            if any(remainder):
                continue
            if len(quotient) > self.design.message_symbols:
                continue

            message = np.zeros(self.design.message_symbols, dtype=np.int16)
            for degree, coeff in enumerate(quotient):
                message[degree] = coeff % modulus

            mismatches = 0
            for x_value, y_value in known_positions:
                if _poly_eval(message, x_value, modulus) != y_value:
                    mismatches += 1
            erasures = self.design.outer_symbols - len(known_positions)
            if 2 * mismatches + erasures > self.design.outer_symbols - self.design.message_symbols:
                continue
            return message

        return None

    def decode(self, bits: np.ndarray, max_distance_fraction: float | None = None) -> DecodeResult:
        candidate = np.asarray(bits, dtype=bool)
        if candidate.shape != (self.length,):
            raise ValueError(f'expected a bitstring of shape {(self.length,)}, got {candidate.shape}')

        decoded_symbols: list[int | None] = []
        for block_index in range(self.design.outer_symbols):
            start = block_index * self.design.block_length
            stop = start + self.design.block_length
            decoded_symbols.append(self._decode_block(candidate[start:stop]))

        message = self._decode_outer_symbols(decoded_symbols)
        if message is None:
            return DecodeResult(index=None, distance=self.length, distance_fraction=1.0)

        best_index = _digits_to_int(message, self.design.prime)
        if best_index >= self.size:
            return DecodeResult(index=None, distance=self.length, distance_fraction=1.0)

        encoded = self.codeword(best_index)
        best_distance = int(np.count_nonzero(np.logical_xor(candidate, encoded)))
        best_fraction = best_distance / self.length
        limit_fraction = self.max_decode_fraction if max_distance_fraction is None else max_distance_fraction
        if limit_fraction is not None:
            limit_distance = math.floor(limit_fraction * self.length)
            if best_distance > limit_distance:
                return DecodeResult(index=None, distance=best_distance, distance_fraction=best_fraction)
        return DecodeResult(index=best_index, distance=best_distance, distance_fraction=best_fraction)
