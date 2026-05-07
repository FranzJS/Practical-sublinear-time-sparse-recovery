from __future__ import annotations

import numpy as np

_SPLITMIX_INCREMENT = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_MULTIPLIER_1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_MULTIPLIER_2 = np.uint64(0x94D049BB133111EB)
_STREAM_INCREMENT = np.uint64(0xD6E8FEB86659FD93)
_UINT64_DENOMINATOR = 18446744073709551616.0
_UINT64_MASK = (1 << 64) - 1
_INT64_INFO = np.iinfo(np.int64)


def _as_uint64(value: np.ndarray | int | np.uint64) -> np.ndarray:
    return np.asarray(value, dtype=np.uint64)


def _can_use_uint64_fast_path(value: np.ndarray | int | np.uint64) -> bool:
    array = np.asarray(value)
    if array.dtype == object:
        flat = array.reshape(-1).tolist()
        return all(0 <= int(entry) <= _UINT64_MASK for entry in flat)
    if np.issubdtype(array.dtype, np.unsignedinteger):
        return True
    if np.issubdtype(array.dtype, np.signedinteger):
        if array.size == 0:
            return True
        return int(array.min()) >= 0
    if array.ndim == 0 and isinstance(value, int):
        return 0 <= int(value) <= _UINT64_MASK
    return False


def _splitmix64_python(value: int) -> int:
    mixed = (value + int(_SPLITMIX_INCREMENT)) & _UINT64_MASK
    mixed = ((mixed ^ (mixed >> 30)) * int(_SPLITMIX_MULTIPLIER_1)) & _UINT64_MASK
    mixed = ((mixed ^ (mixed >> 27)) * int(_SPLITMIX_MULTIPLIER_2)) & _UINT64_MASK
    return (mixed ^ (mixed >> 31)) & _UINT64_MASK


def _hash_big_index_python(seed: int, index: int, *, stream: int = 0) -> int:
    if index < 0:
        raise ValueError('hash indices must be non-negative')

    mixed = (seed ^ ((stream * int(_STREAM_INCREMENT)) & _UINT64_MASK)) & _UINT64_MASK
    current = int(index)
    while True:
        mixed = _splitmix64_python(mixed ^ (current & _UINT64_MASK))
        current >>= 64
        if current == 0:
            break
    return mixed


def _hash_uint64_object_fallback(
    seed: np.ndarray | int | np.uint64,
    index: np.ndarray | int | np.uint64,
    *,
    stream: int = 0,
) -> np.ndarray:
    seed_array = np.asarray(seed, dtype=object)
    index_array = np.asarray(index, dtype=object)
    broadcast_seed, broadcast_index = np.broadcast_arrays(seed_array, index_array)
    output = np.empty(broadcast_seed.shape, dtype=np.uint64)
    for position in np.ndindex(broadcast_seed.shape):
        output[position] = _hash_big_index_python(int(broadcast_seed[position]), int(broadcast_index[position]), stream=stream)
    return output


def splitmix64(value: np.ndarray | int | np.uint64) -> np.ndarray:
    if not _can_use_uint64_fast_path(value):
        array = np.asarray(value, dtype=object)
        output = np.empty(array.shape, dtype=np.uint64)
        for position in np.ndindex(array.shape):
            output[position] = _splitmix64_python(int(array[position]))
        return output
    with np.errstate(over='ignore'):
        mixed = _as_uint64(value) + _SPLITMIX_INCREMENT
        mixed = (mixed ^ (mixed >> np.uint64(30))) * _SPLITMIX_MULTIPLIER_1
        mixed = (mixed ^ (mixed >> np.uint64(27))) * _SPLITMIX_MULTIPLIER_2
        mixed = mixed ^ (mixed >> np.uint64(31))
    return mixed


def hash_uint64(seed: np.ndarray | int | np.uint64, index: np.ndarray | int | np.uint64, *, stream: int = 0) -> np.ndarray:
    if not (_can_use_uint64_fast_path(seed) and _can_use_uint64_fast_path(index)):
        return _hash_uint64_object_fallback(seed, index, stream=stream)
    seeded = _as_uint64(seed)
    values = _as_uint64(index)
    with np.errstate(over='ignore'):
        stream_offset = np.uint64(stream) * _STREAM_INCREMENT
    return splitmix64(seeded ^ values ^ stream_offset)


def hash_to_bucket(
    seed: np.ndarray | int | np.uint64,
    index: np.ndarray | int | np.uint64,
    modulo: int,
    *,
    stream: int = 0,
) -> np.ndarray:
    if modulo < 1:
        raise ValueError('modulo must be positive')
    return np.asarray(hash_uint64(seed, index, stream=stream) % np.uint64(modulo), dtype=np.int64)


def hash_to_sign(
    seed: np.ndarray | int | np.uint64,
    index: np.ndarray | int | np.uint64,
    *,
    stream: int = 0,
) -> np.ndarray:
    hashes = hash_uint64(seed, index, stream=stream)
    return np.where((hashes & np.uint64(1)) == np.uint64(0), -1, 1).astype(np.int8)


def hash_to_uniform(
    seed: np.ndarray | int | np.uint64,
    index: np.ndarray | int | np.uint64,
    *,
    stream: int = 0,
) -> np.ndarray:
    hashes = hash_uint64(seed, index, stream=stream)
    return (hashes.astype(np.float64) + 0.5) / _UINT64_DENOMINATOR


def hash_to_normal(
    seed_a: np.ndarray | int | np.uint64,
    seed_b: np.ndarray | int | np.uint64,
    index: np.ndarray | int | np.uint64,
    *,
    stream: int = 0,
) -> np.ndarray:
    u1 = hash_to_uniform(seed_a, index, stream=2 * stream)
    u2 = hash_to_uniform(seed_b, index, stream=2 * stream + 1)
    radius = np.sqrt(-2.0 * np.log(u1))
    theta = 2.0 * np.pi * u2
    return radius * np.cos(theta)
