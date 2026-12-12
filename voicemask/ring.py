from __future__ import annotations

import threading
import time

import numpy as np


class BlockRing:
    def __init__(self, blocks: int, block_size: int) -> None:
        if blocks <= 0 or block_size <= 0:
            raise ValueError("blocks and block_size must be positive")
        self._data = np.empty((blocks, block_size), dtype=np.float32)
        self._head = 0
        self._size = 0
        self._closed = False
        self._condition = threading.Condition()
        self.dropped_blocks = 0

    def put(self, block: np.ndarray) -> None:
        values = np.asarray(block, dtype=np.float32).reshape(-1)
        if values.size != self._data.shape[1]:
            raise ValueError(f"Expected a block of {self._data.shape[1]} samples")
        with self._condition:
            if self._closed:
                return
            if self._size == len(self._data):
                self._head = (self._head + 1) % len(self._data)
                self._size -= 1
                self.dropped_blocks += 1
            tail = (self._head + self._size) % len(self._data)
            np.copyto(self._data[tail], values)
            self._size += 1
            self._condition.notify()

    def get(self, timeout: float) -> np.ndarray | None:
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._size == 0 and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            if self._size == 0:
                return None
            result = self._data[self._head].copy()
            self._head = (self._head + 1) % len(self._data)
            self._size -= 1
            return result

    def clear(self) -> int:
        with self._condition:
            removed = self._size
            self._head = 0
            self._size = 0
            return removed

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def size(self) -> int:
        with self._condition:
            return self._size


class SampleRing:
    def __init__(self, capacity_samples: int, block_size: int) -> None:
        if capacity_samples <= 0 or block_size <= 0 or capacity_samples < block_size:
            raise ValueError("capacity_samples must hold at least one block")
        self._data = np.empty(capacity_samples, dtype=np.float32)
        self._block_size = block_size
        self._read = 0
        self._size = 0
        self._lock = threading.Lock()
        self.dropped_blocks = 0

    def put_block(self, block: np.ndarray) -> None:
        values = np.asarray(block, dtype=np.float32).reshape(-1)
        if values.size != self._block_size:
            raise ValueError(f"Expected a block of {self._block_size} samples")
        with self._lock:
            shortage = self._size + values.size - len(self._data)
            if shortage > 0:
                blocks_to_drop = (shortage + self._block_size - 1) // self._block_size
                samples_to_drop = min(self._size, blocks_to_drop * self._block_size)
                self._read = (self._read + samples_to_drop) % len(self._data)
                self._size -= samples_to_drop
                self.dropped_blocks += blocks_to_drop
            self._write(values)

    def _write(self, values: np.ndarray) -> None:
        tail = (self._read + self._size) % len(self._data)
        first = min(values.size, len(self._data) - tail)
        self._data[tail : tail + first] = values[:first]
        if first < values.size:
            self._data[: values.size - first] = values[first:]
        self._size += values.size

    def read_exact_into(self, output: np.ndarray) -> bool:
        count = output.size
        with self._lock:
            if self._size < count:
                return False
            first = min(count, len(self._data) - self._read)
            output[:first] = self._data[self._read : self._read + first]
            if first < count:
                output[first:] = self._data[: count - first]
            self._read = (self._read + count) % len(self._data)
            self._size -= count
            return True

    def drop_oldest(self, samples: int) -> int:
        with self._lock:
            removed = min(max(samples, 0), self._size)
            self._read = (self._read + removed) % len(self._data)
            self._size -= removed
            return removed

    def drop_quiet(self, samples: int, crossfade_samples: int) -> int:
        with self._lock:
            available = self._size
            if samples <= 0 or available <= samples:
                return 0
            logical = np.concatenate(
                (
                    self._data[self._read : self._read + min(available, len(self._data) - self._read)],
                    self._data[: max(0, available - (len(self._data) - self._read))],
                )
            )
            energy = np.concatenate(([0.0], np.cumsum(logical.astype(np.float64) ** 2)))
            window_energy = energy[samples:] - energy[:-samples]
            start = int(np.argmin(window_energy))
            stop = start + samples
            fade = min(crossfade_samples, start, available - stop)
            if fade:
                before = logical[start - fade : start].copy()
                after = logical[stop : stop + fade].copy()
                weights = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                logical[start - fade : start] = before * (1.0 - weights) + after * weights
            kept = np.concatenate((logical[:start], logical[stop:]))
            self._read = 0
            self._size = kept.size
            self._data[:kept.size] = kept
            return samples

    def clear(self) -> int:
        with self._lock:
            removed = self._size
            self._read = 0
            self._size = 0
            return removed

    @property
    def available(self) -> int:
        with self._lock:
            return self._size
