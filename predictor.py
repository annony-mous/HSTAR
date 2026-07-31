"""
Online hot-shard forecaster for the live simulator (Phase 2).

Deterministic, dependency-free Holt linear-trend smoother. Fed each shard's
hotnessScore as it is computed, it returns a k-step-ahead forecast so the split
trigger can fire BEFORE the shard is hot, instead of reacting after the fact.

This deliberately avoids the offline LightGBM artifact: the Phase 1 study showed
a linear/Holt predictor nearly matches GBT on this signal, and an inline
arithmetic forecaster is deterministic (consensus-safe), needs no model file,
and adds ~microseconds per block. forecast(t+k) = level + k*trend.
"""


class OnlineHolt:
    def __init__(self, alpha=0.4, beta=0.2):
        self.alpha = alpha          # level smoothing
        self.beta = beta            # trend smoothing
        self.level = None
        self.trend = 0.0

    def update_and_forecast(self, value, k):
        """Update state with the latest observed value, return the k-step forecast."""
        if self.level is None:
            self.level = value
            self.trend = 0.0
        else:
            prev = self.level
            self.level = self.alpha * value + (1 - self.alpha) * (prev + self.trend)
            self.trend = self.beta * (self.level - prev) + (1 - self.beta) * self.trend
        return self.level + k * self.trend
