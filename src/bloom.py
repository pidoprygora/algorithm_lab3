from __future__ import annotations

import hashlib
import math
from array import array
from typing import Iterable, Tuple


def _optimal_m_k(expected_items: int, false_positive_rate: float) -> Tuple[int, int]:
    if expected_items <= 0:
        raise ValueError("expected_items must be positive")
    if not (0 < false_positive_rate < 1):
        raise ValueError("false_positive_rate must be in (0, 1)")

    ln2 = math.log(2.0)
    m = math.ceil(-(expected_items * math.log(false_positive_rate)) / (ln2 * ln2))
    k = max(1, math.ceil((m / expected_items) * ln2))
    return m, k


class _BitArray:
    def __init__(self, size_bits: int) -> None:
        if size_bits <= 0:
            raise ValueError("size_bits must be positive")
        self.size_bits = size_bits
        self._data = bytearray((size_bits + 7) // 8)

    def _byte_bit(self, index: int) -> Tuple[int, int]:
        if not (0 <= index < self.size_bits):
            raise IndexError("bit index out of range")
        return index // 8, index % 8

    def set(self, index: int) -> None:
        b, bit = self._byte_bit(index)
        self._data[b] |= (1 << bit)

    def get(self, index: int) -> bool:
        b, bit = self._byte_bit(index)
        return (self._data[b] >> bit) & 1 == 1

    @property
    def bytes_size(self) -> int:
        return len(self._data)


def _hashes(item: str, modulo: int, k: int) -> Iterable[int]:
    data = item.encode("utf-8")
    digest = hashlib.sha256(data).digest()
    # Use double hashing: h_i(x) = h1 + i*h2
    h1 = int.from_bytes(digest[:16], "big")
    h2 = int.from_bytes(digest[16:], "big") | 1  # ensure odd to improve coverage
    for i in range(k):
        yield (h1 + i * h2) % modulo


class BloomFilter:
    def __init__(self, expected_items: int, false_positive_rate: float = 0.01) -> None:
        self.expected_items = int(expected_items)
        self.false_positive_rate = float(false_positive_rate)
        self.m, self.k = _optimal_m_k(self.expected_items, self.false_positive_rate)
        self._bits = _BitArray(self.m)

    def add(self, item: str) -> None:
        for idx in _hashes(item, self.m, self.k):
            self._bits.set(idx)

    def contains(self, item: str) -> bool:
        for idx in _hashes(item, self.m, self.k):
            if not self._bits.get(idx):
                return False
        return True

    # Compatibility with CountingBloomFilter API (no-op)
    def remove(self, item: str) -> None:  # pragma: no cover - not used without counting
        raise NotImplementedError("Removal requires CountingBloomFilter")

    @property
    def memory_bytes(self) -> int:
        return self._bits.bytes_size


class CountingBloomFilter:
    def __init__(self, expected_items: int, false_positive_rate: float = 0.01, counter_bits: int = 16) -> None:
        if counter_bits not in (8, 16, 32):
            raise ValueError("counter_bits must be one of 8, 16, 32")
        self.expected_items = int(expected_items)
        self.false_positive_rate = float(false_positive_rate)
        self.m, self.k = _optimal_m_k(self.expected_items, self.false_positive_rate)

        typecode = {8: "B", 16: "H", 32: "I"}[counter_bits]
        self._counters = array(typecode, [0]) * self.m
        self._max_value = (1 << counter_bits) - 1

    def add(self, item: str) -> None:
        for idx in _hashes(item, self.m, self.k):
            if self._counters[idx] < self._max_value:
                self._counters[idx] += 1

    def remove(self, item: str) -> None:
        for idx in _hashes(item, self.m, self.k):
            if self._counters[idx] > 0:
                self._counters[idx] -= 1

    def contains(self, item: str) -> bool:
        for idx in _hashes(item, self.m, self.k):
            if self._counters[idx] == 0:
                return False
        return True

    @property
    def memory_bytes(self) -> int:
        return self._counters.itemsize * len(self._counters)


