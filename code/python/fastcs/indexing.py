from __future__ import annotations

import numpy as np

_INT64_INFO = np.iinfo(np.int64)
_INTP_INFO = np.iinfo(np.intp)


def empty_index_array(*, n: int | None = None) -> np.ndarray:
    dtype = object if n is not None and n > _INT64_INFO.max else np.int64
    return np.array([], dtype=dtype)


def as_index_array(values: object, *, n: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=object)
    shape = array.shape
    flat_values = [int(value) for value in array.reshape(-1).tolist()]

    use_object_dtype = n is not None and n > _INT64_INFO.max
    if not use_object_dtype:
        use_object_dtype = any(value < _INT64_INFO.min or value > _INT64_INFO.max for value in flat_values)

    if use_object_dtype:
        result = np.empty(len(flat_values), dtype=object)
        result[:] = flat_values
    else:
        result = np.asarray(flat_values, dtype=np.int64)
    return result.reshape(shape)


def scalar_index(value: object) -> int:
    array = np.asarray(value, dtype=object)
    if array.ndim != 0:
        raise ValueError('expected a scalar index')
    return int(array.item())


def validate_index_range(indices: object, n: int, *, error_message: str) -> None:
    array = np.asarray(indices, dtype=object)
    for index in array.reshape(-1).tolist():
        integer = int(index)
        if integer < 0 or integer >= n:
            raise IndexError(error_message)


def as_numpy_indexer(indices: object) -> np.ndarray:
    array = np.asarray(indices, dtype=object)
    flat_values = [int(value) for value in array.reshape(-1).tolist()]
    if any(value < _INTP_INFO.min or value > _INTP_INFO.max for value in flat_values):
        raise OverflowError('indices do not fit the platform pointer width needed for dense NumPy indexing')
    return np.asarray(flat_values, dtype=np.intp).reshape(array.shape)
