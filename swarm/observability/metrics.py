"""In-process metrics registry with optional JSON-file persistence.

Records the signals Milestone 11 asks us to measure: application startup,
model-load (time to readiness), classification/planning latency, queue
wait, time-to-first-token, tokens/sec, input/output token counts, total
request duration, peak memory, model disk footprint, and retry counts.

Metrics accumulate in memory and are flushed to a JSON file (best-effort)
so short-lived CLI processes (`swarm ask` exits, `swarm metrics` reads)
share history across invocations. Loading merges file totals into the
registry and remembers them as a baseline so a later flush does not
double-count. Concurrent writers are last-writer-wins per process —
acceptable for a local single-user runtime. Recording/flushing never
raises: observability must not break the request path.
"""

from __future__ import annotations

import json
import math
import resource
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

_COUNTER = "counter"
_GAUGE = "gauge"
_HISTOGRAM = "histogram"
_SUMMARY = "summary"


def _series_key(name: str, labels: dict[str, Any]) -> str:
    if not labels:
        return name
    parts = ",".join(f"{k}={labels[k]}" for k in sorted(labels))
    return f"{name}{{{parts}}}"


class MetricsRegistry:
    """Thread-safe registry of counters, gauges, histograms, summaries."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._counters: dict[str, int] = {}
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = {}
        self._summaries: dict[str, dict[str, float]] = {}
        # Values merged from the file are excluded from re-flushing.
        self._file_baseline: dict[str, Any] = {}

    # -- counters ---------------------------------------------------------

    def inc(self, name: str, labels: Optional[dict[str, Any]] = None,
            value: int = 1) -> None:
        """Increment counter ``name`` (by ``value``, default 1)."""
        if value == 0:
            return
        key = _series_key(name, labels or {})
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + int(value)

    def get_counter(self, name: str,
                    labels: Optional[dict[str, Any]] = None) -> int:
        key = _series_key(name, labels or {})
        with self._lock:
            return self._counters.get(key, 0)

    # -- gauges -----------------------------------------------------------

    def set_gauge(self, name: str, value: float,
                  labels: Optional[dict[str, Any]] = None) -> None:
        key = _series_key(name, labels or {})
        with self._lock:
            self._gauges[key] = float(value)

    def get_gauge(self, name: str,
                  labels: Optional[dict[str, Any]] = None) -> float:
        key = _series_key(name, labels or {})
        with self._lock:
            return self._gauges.get(key, 0.0)

    # -- histograms / summaries ------------------------------------------

    def observe(self, name: str, value: float,
                labels: Optional[dict[str, Any]] = None) -> None:
        """Record a latency/size sample into a histogram."""
        key = _series_key(name, labels or {})
        with self._lock:
            self._histograms.setdefault(key, []).append(float(value))

    def histogram_stats(self, name: str,
                        labels: Optional[dict[str, Any]] = None) -> dict[str, float]:
        """Count/sum/min/max/mean/p50/p95 of a histogram (zeros if empty)."""
        key = _series_key(name, labels or {})
        with self._lock:
            values = sorted(self._histograms.get(key, []))
        if not values:
            return {"count": 0.0, "sum": 0.0, "min": 0.0, "max": 0.0,
                    "mean": 0.0, "p50": 0.0, "p95": 0.0}
        n = len(values)
        return {
            "count": float(n),
            "sum": float(sum(values)),
            "min": float(values[0]),
            "max": float(values[-1]),
            "mean": float(sum(values) / n),
            "p50": float(values[math.floor(0.50 * (n - 1))]),
            "p95": float(values[math.floor(0.95 * (n - 1))]),
        }

    def add_summary(self, name: str, total: float, count: int = 1,
                    labels: Optional[dict[str, Any]] = None) -> None:
        """Accumulate (total, count) — e.g. total tokens over N requests."""
        key = _series_key(name, labels or {})
        with self._lock:
            entry = self._summaries.setdefault(key, {"sum": 0.0, "count": 0.0})
            entry["sum"] += float(total)
            entry["count"] += float(count)

    def get_summary(self, name: str,
                    labels: Optional[dict[str, Any]] = None) -> dict[str, float]:
        key = _series_key(name, labels or {})
        with self._lock:
            entry = self._summaries.get(key)
            if not entry:
                return {"sum": 0.0, "count": 0.0, "mean": 0.0}
            count = entry["count"]
            return {
                "sum": entry["sum"],
                "count": count,
                "mean": (entry["sum"] / count) if count else 0.0,
            }

    # -- timing -----------------------------------------------------------

    @contextmanager
    def timer(self, name: str,
              labels: Optional[dict[str, Any]] = None) -> Iterator[None]:
        """Context manager observing elapsed seconds into histogram ``name``."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, time.perf_counter() - start, labels)


    # -- snapshots / persistence -----------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Point-in-time dict of every series."""
        with self._lock:
            return {
                _COUNTER: dict(self._counters),
                _GAUGE: dict(self._gauges),
                _HISTOGRAM: {k: list(v) for k, v in self._histograms.items()},
                _SUMMARY: {k: dict(v) for k, v in self._summaries.items()},
            }

    def load_snapshot(self, data: dict[str, Any]) -> None:
        """Merge a snapshot received from the file into the registry.

        Counters/summaries/histograms merge additively; gauges take the
        latest value. Merged-in values become the file baseline so a
        later flush does not double-count them.
        """
        if not isinstance(data, dict):
            return
        with self._lock:
            baseline: dict[str, Any] = {
                _COUNTER: dict(data.get(_COUNTER, {}) or {}),
                _GAUGE: dict(data.get(_GAUGE, {}) or {}),
                _HISTOGRAM: {
                    k: list(v)
                    for k, v in (data.get(_HISTOGRAM, {}) or {}).items()
                },
                _SUMMARY: {
                    k: dict(v)
                    for k, v in (data.get(_SUMMARY, {}) or {}).items()
                },
            }
            self._file_baseline = baseline
            for key, value in baseline[_COUNTER].items():
                self._counters[key] = self._counters.get(key, 0) + int(value or 0)
            for key, value in baseline[_GAUGE].items():
                self._gauges[key] = float(value or 0.0)
            for key, values in baseline[_HISTOGRAM].items():
                self._histograms.setdefault(key, []).extend(
                    float(v) for v in values
                )
            for key, entry in baseline[_SUMMARY].items():
                current = self._summaries.setdefault(
                    key, {"sum": 0.0, "count": 0.0}
                )
                current["sum"] += float(entry.get("sum", 0.0) or 0.0)
                current["count"] += float(entry.get("count", 0.0) or 0.0)

    def _delta_snapshot(self) -> dict[str, Any]:
        """What *this* process recorded (baseline excluded) for flushing."""
        baseline = self._file_baseline
        with self._lock:
            counters = {}
            for key, value in self._counters.items():
                base = int((baseline.get(_COUNTER, {}) or {}).get(key, 0))
                delta = value - base
                if delta:
                    counters[key] = delta
            gauges = dict(self._gauges)
            histograms = {}
            for key, values in self._histograms.items():
                skip = len((baseline.get(_HISTOGRAM, {}) or {}).get(key, []))
                remainder = values[skip:]
                if remainder:
                    histograms[key] = list(remainder)
            summaries = {}
            for key, entry in self._summaries.items():
                base_entry = (baseline.get(_SUMMARY, {}) or {}).get(key, {})
                d_sum = entry["sum"] - float(base_entry.get("sum", 0.0) or 0.0)
                d_count = entry["count"] - float(
                    base_entry.get("count", 0.0) or 0.0
                )
                if d_sum or d_count:
                    summaries[key] = {"sum": d_sum, "count": d_count}
            return {
                _COUNTER: counters,
                _GAUGE: gauges,
                _HISTOGRAM: histograms,
                _SUMMARY: summaries,
            }


    def flush(self, path: str | Path) -> None:
        """Write merged (file + this process) totals to ``path``. Best-effort."""
        try:
            path = Path(path)
            existing: dict[str, Any] = {}
            if path.exists():
                try:
                    existing = json.loads(
                        path.read_text(encoding="utf-8")
                    ) or {}
                except (OSError, ValueError):
                    existing = {}
            merged = self._merge_snapshots(existing, self._delta_snapshot())
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(
                json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8"
            )
            tmp.replace(path)
        except Exception:  # noqa: BLE001 - metrics must never break runs
            pass

    @staticmethod
    def _merge_snapshots(base: dict[str, Any],
                         delta: dict[str, Any]) -> dict[str, Any]:
        merged: dict[str, Any] = {
            _COUNTER: dict(base.get(_COUNTER, {}) or {}),
            _GAUGE: dict(base.get(_GAUGE, {}) or {}),
            _HISTOGRAM: {
                k: list(v)
                for k, v in (base.get(_HISTOGRAM, {}) or {}).items()
            },
            _SUMMARY: {
                k: dict(v)
                for k, v in (base.get(_SUMMARY, {}) or {}).items()
            },
        }
        for key, value in (delta.get(_COUNTER, {}) or {}).items():
            merged[_COUNTER][key] = (
                int(merged[_COUNTER].get(key, 0)) + int(value or 0)
            )
        # Gauges: latest writer wins.
        merged[_GAUGE].update(delta.get(_GAUGE, {}) or {})
        for key, values in (delta.get(_HISTOGRAM, {}) or {}).items():
            merged[_HISTOGRAM].setdefault(key, []).extend(
                float(v) for v in values
            )
        for key, entry in (delta.get(_SUMMARY, {}) or {}).items():
            current = merged[_SUMMARY].setdefault(
                key, {"sum": 0.0, "count": 0.0}
            )
            current["sum"] = float(current.get("sum", 0.0) or 0.0) + float(
                entry.get("sum", 0.0) or 0.0
            )
            current["count"] = float(current.get("count", 0.0) or 0.0) + float(
                entry.get("count", 0.0) or 0.0
            )
        return merged

    def reset(self) -> None:
        """Clear all in-memory series and the file baseline."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._summaries.clear()
            self._file_baseline = {}


# ----------------------------------------------------------------------
# Process-wide default registry (components accept an injected registry
# and fall back to this one).
# ----------------------------------------------------------------------

_default_registry: Optional[MetricsRegistry] = None


def get_metrics() -> MetricsRegistry:
    """Return the process-wide default registry, creating it on demand."""
    global _default_registry
    if _default_registry is None:
        _default_registry = MetricsRegistry()
    return _default_registry


def set_metrics(registry: MetricsRegistry) -> None:
    """Replace the process-wide default registry."""
    global _default_registry
    _default_registry = registry


def reset_metrics() -> None:
    """Reset the process-wide default registry."""
    get_metrics().reset()



# ----------------------------------------------------------------------
# Resource helpers (peak memory, model disk footprint)
# ----------------------------------------------------------------------

def peak_rss_bytes() -> int:
    """Peak resident set size of this process in bytes (0 if unavailable)."""
    try:
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (ValueError, OSError, AttributeError):
        return 0


def directory_size_bytes(path: str | Path) -> int:
    """Total size of regular files under ``path`` (0 if missing)."""
    root = Path(path)
    if not root.exists():
        return 0
    if root.is_file():
        try:
            return root.stat().st_size
        except OSError:
            return 0
    total = 0
    for entry in root.rglob("*"):
        if entry.is_file():
            try:
                total += entry.stat().st_size
            except OSError:
                continue
    return total


def model_disk_bytes(model_id: str,
                     cache_root: Optional[str | Path] = None) -> int:
    """On-disk footprint of a HuggingFace-cached model (bytes)."""
    root = (
        Path(cache_root)
        if cache_root
        else Path.home() / ".cache" / "huggingface" / "hub"
    )
    safe_name = "models--" + model_id.replace("/", "--")
    return directory_size_bytes(root / safe_name)


def load_metrics_file(path: str | Path) -> dict[str, Any]:
    """Load a persisted metrics snapshot (empty dict if absent/invalid)."""
    try:
        p = Path(path)
        if not p.exists():
            return {}
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

