"""
metrics.py

Measure and compare the performance 
"""

import os
import threading
import time

import numpy as np
import psutil

class Measure:
    """
    Measure execution time and memory for 
    one pipline stage
    """
    def __init__(self, stage="undefined", interval=0.005):
        self.stage = stage
        self.interval = interval
        self.process = psutil.Process(os.getpid())

    def _record(self, rss):
        """One memory sample: update the peak and the running sum for the mean."""
        self.peak_rss = max(self.peak_rss, rss)
        self._rss_sum += rss
        self._rss_count += 1

    def _sample(self):
        while not self._stop.is_set():
            try:
                self._record(self.process.memory_info().rss)
                self._stop.wait(self.interval)
            except psutil.Error as e:
                print(f'Error Occurred: {e}')
                break

    def __enter__(self):
        self.base_rss = self.peak_rss = self.process.memory_info().rss
        self._rss_sum, self._rss_count = 0, 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start
        self._stop.set()
        self._thread.join()
        self._record(self.process.memory_info().rss)  # end sample: every stage has >= 1
        # mean over samples taken every `interval` seconds during this one stage
        self.mean_rss = self._rss_sum / self._rss_count

    def measure_size(self, obj):
        self.size_bytes = len(obj)
        return self.size_bytes

    def summary(self):
        result = {
            "latency_s": self.seconds,
            "start_rss_mib": self.base_rss / 2 ** 20,
            "peak_rss_mib": self.peak_rss / 2 ** 20,
            "peak_rss_increase_mib": (self.peak_rss - self.base_rss) / 2 ** 20,
            "mean_rss_mib": self.mean_rss / 2 ** 20,
            "mean_rss_increase_mib": (self.mean_rss - self.base_rss) / 2 ** 20,
            "n_mem_samples": self._rss_count,
        }
        if hasattr(self, "size_bytes"):
            result["size_bytes"] = self.size_bytes
        return {self.stage: result}

def package_nbytes(package):
    return sum(len(blob) for chunks in package["columns"].values() for blob in chunks)


def compare(raw, he):
    keys = ["stat", "target", "group_var", "group"]
    merged = raw.merge(he, on=keys, suffixes=("_raw", "_he"))
    merged["abs_err"] = (merged["value_raw"] - merged["value_he"]).abs()
    merged["rel_err"] = merged["abs_err"] / merged["value_raw"].abs().replace(0, np.nan)
    return merged
