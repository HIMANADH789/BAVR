"""Provider-aware pacing and call accounting for low-quota LLM APIs.

Provider-specific approximate free-tier limits (used as conservative defaults):
  Groq:        30 RPM, 1 000 RPD, 8 000 TPM, 200 000 TPD, concurrency=1
  Gemini:      15 RPM, 1 500 RPD,   ∞  TPM,   ∞  TPD,     concurrency=1
  OpenRouter:  20 RPM,   500 RPD, 100 000 TPM, ∞  TPD,     concurrency=1

Actual account/header-reported limits take precedence over these defaults.

Token-awareness: if accumulated input+output tokens in the current minute
would exceed the TPM quota, the limiter waits until the window resets.
This prevents silent 429s caused by token bursts rather than request-count bursts.
"""
from __future__ import annotations

import threading
import time
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Callable


class ProviderRateLimitError(RuntimeError):
    """Raised when a provider cannot be called within its configured quota."""


@dataclass
class ProviderRatePolicy:
    """Conservative pacing policy for a single provider.

    Backward-compatible: the four original fields remain keyword-constructible
    with the same env-var defaults.  New fields for token/day limits and
    concurrency default to permissive values so existing tests are unaffected.
    """
    # --- Original fields (backward-compatible) ---
    min_interval_seconds: float = field(
        default_factory=lambda: float(os.getenv("LLM_MIN_INTERVAL_SECONDS", "1.0"))
    )
    max_calls_per_minute: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_CALLS_PER_MINUTE", "20"))
    )
    max_retries: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "2"))
    )
    backoff_seconds: float = field(
        default_factory=lambda: float(os.getenv("LLM_BACKOFF_SECONDS", "2.0"))
    )

    # --- Extended fields (new, all with safe defaults) ---
    # Per-day request cap (0 = unlimited)
    max_calls_per_day: int = 0
    # Per-minute token cap — input+output combined (0 = unlimited)
    max_tokens_per_minute: int = 0
    # Per-day token cap (0 = unlimited)
    max_tokens_per_day: int = 0
    # Maximum simultaneous in-flight calls (0 = unlimited)
    max_concurrency: int = 0
    # Exponential-backoff multiplier
    backoff_multiplier: float = 2.0
    # Maximum single backoff wait
    max_backoff_seconds: float = 120.0


def provider_rate_policy(provider: str) -> ProviderRatePolicy:
    """Return a conservative provider-specific ``ProviderRatePolicy``.

    Environment variables can override every limit; actual response headers
    take precedence at runtime via ``ProviderRateLimiter.update_from_headers``.
    """
    p = provider.strip().lower()

    if p == "groq":
        return ProviderRatePolicy(
            min_interval_seconds=float(os.getenv("GROQ_MIN_INTERVAL_SECONDS", "2.0")),
            max_calls_per_minute=int(os.getenv("GROQ_MAX_RPM", "30")),
            max_calls_per_day=int(os.getenv("GROQ_MAX_RPD", "1000")),
            max_tokens_per_minute=int(os.getenv("GROQ_MAX_TPM", "8000")),
            max_tokens_per_day=int(os.getenv("GROQ_MAX_TPD", "200000")),
            max_concurrency=int(os.getenv("GROQ_MAX_CONCURRENCY", "1")),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "3")),
            backoff_seconds=float(os.getenv("LLM_BACKOFF_SECONDS", "15.0")),
            backoff_multiplier=2.0,
            max_backoff_seconds=120.0,
        )

    if p in ("gemini", "google"):
        return ProviderRatePolicy(
            min_interval_seconds=float(os.getenv("GEMINI_MIN_INTERVAL_SECONDS", "4.0")),
            max_calls_per_minute=int(os.getenv("GEMINI_MAX_RPM", "15")),
            max_calls_per_day=int(os.getenv("GEMINI_MAX_RPD", "1500")),
            max_tokens_per_minute=int(os.getenv("GEMINI_MAX_TPM", "0")),
            max_tokens_per_day=int(os.getenv("GEMINI_MAX_TPD", "0")),
            max_concurrency=int(os.getenv("GEMINI_MAX_CONCURRENCY", "1")),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "3")),
            backoff_seconds=float(os.getenv("LLM_BACKOFF_SECONDS", "10.0")),
            backoff_multiplier=2.0,
            max_backoff_seconds=60.0,
        )

    if p == "openrouter":
        return ProviderRatePolicy(
            min_interval_seconds=float(os.getenv("OPENROUTER_MIN_INTERVAL_SECONDS", "3.0")),
            max_calls_per_minute=int(os.getenv("OPENROUTER_MAX_RPM", "20")),
            max_calls_per_day=int(os.getenv("OPENROUTER_MAX_RPD", "500")),
            max_tokens_per_minute=int(os.getenv("OPENROUTER_MAX_TPM", "0")),
            max_tokens_per_day=int(os.getenv("OPENROUTER_MAX_TPD", "0")),
            max_concurrency=int(os.getenv("OPENROUTER_MAX_CONCURRENCY", "1")),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "3")),
            backoff_seconds=float(os.getenv("LLM_BACKOFF_SECONDS", "10.0")),
            backoff_multiplier=2.0,
            max_backoff_seconds=60.0,
        )

    # Generic fallback — preserves pre-existing env-var defaults
    return ProviderRatePolicy()


@dataclass
class ProviderCallRecord:
    """Immutable record of one provider call.  All sensitive fields are excluded."""
    provider: str
    model: str
    started_at: float
    completed_at: float
    outcome: str                  # success | rate_limited | error | network_error
    attempt: int
    status_code: int | None = None
    error_type: str | None = None
    retry_after_seconds: float | None = None
    usage: dict = field(default_factory=dict)
    # Explicit token fields extracted from usage (0 if unknown)
    input_tokens: int = 0
    output_tokens: int = 0
    # Remaining quota snapshot from response headers (None if not reported)
    remaining_rpm: int | None = None
    remaining_tpm: int | None = None

    @property
    def latency(self) -> float:
        return self.completed_at - self.started_at


class _QuotaWindow:
    """Thread-safe rolling-window counter for rate/quota tracking."""

    def __init__(self, window_seconds: float) -> None:
        self._window = window_seconds
        self._lock = threading.Lock()
        # deque of (timestamp, tokens) tuples
        self._entries: deque[tuple[float, int]] = deque()

    def _purge(self, now: float) -> None:
        cutoff = now - self._window
        while self._entries and self._entries[0][0] < cutoff:
            self._entries.popleft()

    def count(self, now: float) -> int:
        with self._lock:
            self._purge(now)
            return len(self._entries)

    def tokens(self, now: float) -> int:
        with self._lock:
            self._purge(now)
            return sum(t for _, t in self._entries)

    def add(self, now: float, tokens: int = 0) -> None:
        with self._lock:
            self._purge(now)
            self._entries.append((now, tokens))

    def oldest_ts(self, now: float) -> float | None:
        with self._lock:
            self._purge(now)
            return self._entries[0][0] if self._entries else None

    def wait_for_count(self, now: float, limit: int) -> float:
        """Seconds to wait so that count < limit."""
        if limit <= 0:
            return 0.0
        with self._lock:
            self._purge(now)
            if len(self._entries) >= limit:
                oldest = self._entries[0][0]
                return max(0.0, (oldest + self._window) - now)
        return 0.0

    def wait_for_tokens(self, now: float, limit: int, extra: int) -> float:
        """Seconds to wait so that tokens + extra <= limit."""
        if limit <= 0:
            return 0.0
        with self._lock:
            self._purge(now)
            current = sum(t for _, t in self._entries)
            if current + extra > limit:
                if self._entries:
                    oldest = self._entries[0][0]
                    return max(0.0, (oldest + self._window) - now)
                return 1.0
        return 0.0


class ProviderRateLimiter:
    """Provider-specific pacing with per-minute and per-day token/call tracking.

    Constructor signature is backward-compatible:
        ProviderRateLimiter(policy=None, *, clock=..., sleep=...)
    or (as used in existing tests):
        ProviderRateLimiter(ProviderRatePolicy(...), sleep=lambda _: None)

    New functionality:
    - Token-aware scheduling (TPM / TPD)
    - Per-day request cap (RPD)
    - max_concurrency semaphore (0 = unlimited)
    - ``update_from_headers`` adapts RPM/TPM from provider response headers
    """

    def __init__(
        self,
        policy: ProviderRatePolicy | None = None,
        *,
        provider: str = "",
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.policy = policy or provider_rate_policy(provider) if provider else (policy or ProviderRatePolicy())
        self.provider = provider
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._last_call: float | None = None

        # Rolling windows
        self._minute_calls = _QuotaWindow(60.0)
        self._day_calls = _QuotaWindow(86400.0)
        self._minute_tokens = _QuotaWindow(60.0)
        self._day_tokens = _QuotaWindow(86400.0)

        # Concurrency semaphore
        _conc = self.policy.max_concurrency
        self._semaphore: threading.Semaphore | None = (
            threading.Semaphore(_conc) if _conc > 0 else None
        )

        # Header-observed limits (override policy when set)
        self._observed_rpm: int | None = None
        self._observed_tpm: int | None = None

        # Public audit log
        self.records: list[ProviderCallRecord] = []

    # ------------------------------------------------------------------
    # Backward-compat alias used by existing code (_call_times)
    # ------------------------------------------------------------------
    @property
    def _call_times(self) -> deque:
        """Legacy alias — returns the per-minute call deque."""
        return self._minute_calls._entries  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Effective limits (header-observed takes precedence)
    # ------------------------------------------------------------------
    def _eff_rpm(self) -> int:
        return self._observed_rpm or self.policy.max_calls_per_minute

    def _eff_tpm(self) -> int:
        return self._observed_tpm or self.policy.max_tokens_per_minute

    # ------------------------------------------------------------------
    # Core scheduling
    # ------------------------------------------------------------------
    def wait_for_slot(self, estimated_tokens: int = 256) -> None:
        """Block until all rate and quota constraints permit a new call.

        ``estimated_tokens`` is used for TPM pre-check.  If unknown, a
        conservative default of 256 is used so callers do not need to
        change their call sites.
        """
        while True:
            now = self._clock()
            waits: list[float] = []

            # 1. Minimum interval since last call
            with self._lock:
                if self._last_call is not None:
                    gap = now - self._last_call
                    iv_wait = self.policy.min_interval_seconds - gap
                    if iv_wait > 0:
                        waits.append(iv_wait)

            # 2. RPM constraint
            w = self._minute_calls.wait_for_count(now, self._eff_rpm())
            if w > 0:
                waits.append(w)

            # 3. RPD constraint
            if self.policy.max_calls_per_day > 0:
                w = self._day_calls.wait_for_count(now, self.policy.max_calls_per_day)
                if w > 0:
                    waits.append(w)

            # 4. TPM constraint (token-aware)
            if self._eff_tpm() > 0:
                w = self._minute_tokens.wait_for_tokens(now, self._eff_tpm(), estimated_tokens)
                if w > 0:
                    waits.append(w)

            # 5. TPD constraint
            if self.policy.max_tokens_per_day > 0:
                w = self._day_tokens.wait_for_tokens(now, self.policy.max_tokens_per_day, estimated_tokens)
                if w > 0:
                    waits.append(w)

            delay = max(waits, default=0.0)
            if delay <= 0.0:
                with self._lock:
                    self._last_call = self._clock()
                # Pre-register the call slot (tokens updated in record())
                ts = self._clock()
                self._minute_calls.add(ts)
                self._day_calls.add(ts)
                return

            # Cap sleep to 30 s so we re-evaluate after partial wait
            self._sleep(min(delay, 30.0))

    def update_from_headers(self, headers: dict[str, str]) -> None:
        """Adapt effective limits from provider response headers.

        Supports OpenAI / Groq style ``x-ratelimit-*`` headers.
        """
        for key, val in headers.items():
            k = key.lower()
            try:
                if k in ("x-ratelimit-limit-requests", "x-ratelimit-remaining-requests"):
                    pass  # remaining is informational; we track locally
                if k == "x-ratelimit-limit-requests":
                    self._observed_rpm = int(val)
                elif k == "x-ratelimit-limit-tokens":
                    self._observed_tpm = int(val)
            except (ValueError, TypeError):
                pass

    def retry_delay(self, attempt: int, retry_after: float | None = None) -> float:
        """Return bounded exponential backoff, honouring provider Retry-After."""
        if retry_after is not None:
            return max(0.0, retry_after)
        delay = self.policy.backoff_seconds * (
            self.policy.backoff_multiplier ** max(0, attempt - 1)
        )
        return min(delay, self.policy.max_backoff_seconds)

    def record(self, call: ProviderCallRecord) -> None:
        """Append a call record and update token windows from usage data."""
        self.records.append(call)
        if call.outcome == "success":
            total = call.input_tokens + call.output_tokens
            if total == 0:
                # Try to extract from usage dict
                u = call.usage or {}
                total = (
                    u.get("total_tokens")
                    or u.get("totalTokenCount")
                    or (u.get("input_tokens", 0) + u.get("output_tokens", 0))
                    or 0
                )
            if total > 0:
                ts = call.started_at
                self._minute_tokens.add(ts, total)
                self._day_tokens.add(ts, total)

    # ------------------------------------------------------------------
    # Concurrency helpers
    # ------------------------------------------------------------------
    def acquire_concurrency(self, timeout: float = 120.0) -> bool:
        """Acquire the concurrency slot (blocks if max_concurrency reached)."""
        if self._semaphore is None:
            return True
        return self._semaphore.acquire(timeout=timeout)

    def release_concurrency(self) -> None:
        """Release the concurrency slot."""
        if self._semaphore is not None:
            self._semaphore.release()

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        """Return a non-sensitive quota snapshot for logging."""
        now = self._clock()
        return {
            "provider": self.provider,
            "rpm_used": self._minute_calls.count(now),
            "rpm_limit": self._eff_rpm(),
            "rpd_used": self._day_calls.count(now),
            "rpd_limit": self.policy.max_calls_per_day,
            "tpm_used": self._minute_tokens.tokens(now),
            "tpm_limit": self._eff_tpm(),
            "tpd_used": self._day_tokens.tokens(now),
            "tpd_limit": self.policy.max_tokens_per_day,
            "total_calls": len(self.records),
        }
