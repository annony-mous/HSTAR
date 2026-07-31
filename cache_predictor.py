"""
Predictive hot-account cache policies for the eMPT proxy tier (PreCache experiment).

The eMPT proxy ("hot cache") is refreshed each period by promoting the top-N accounts
of the shard's world_trie. Today the ranking key is raw cumulative frequency
(mytrie/reconf.py) -- a pure "what was hot stays hot" (persistence) policy. This module
lets that ranking key be SELECTED via --cache-policy / HSTAR_CACHE_POLICY:

    frequency : rank by current cumulative frequency        (= the reactive baseline; default)
    ewma      : rank by EWMA of per-period access counts
    holt      : rank by Holt linear-trend 1-step forecast    (catches RISING accounts)
    ar        : rank by a least-squares linear-AR 1-step forecast over the last-W counts
    gbt       : rank by the trained Phase-1 GBT (best-effort; falls back to 'ar')
    oracle    : rank by the TRUE next-window access count (peeks at the future) -- the
                Belady-style HEADROOM CEILING. Not a real policy; the gate that says
                whether ANY predictor can beat persistence before you build one.

Per-account history is reconstructed causally: the world_trie leaf only stores a single
cumulative `frequency`, so each refresh we difference it (delta = freq - prev_freq) to get
that period's access count, and keep a short ring buffer of those deltas per account. All
deterministic policies use ONLY past periods (no leakage). The oracle uses a trace-derived
next-window count map supplied by the caller.

CONFOUND CONTROLS (see the red-team): a chosen policy ONLY changes the RANK. The admitted
count stays HOT_CACHE_SIZE and accounts are inserted into the proxy with their real tracked
frequency in every policy (reconf.py), so there is no capacity/stickiness asymmetry between
arms -- the only difference is which top-N is chosen.
"""

import math
from collections import deque, defaultdict

VALID_POLICIES = ("frequency", "ewma", "holt", "ar", "gbt", "oracle")


class CachePredictor:
    def __init__(self, policy="frequency", history=8, blend_w=0.0,
                 ewma_alpha=0.4, holt_alpha=0.4, holt_beta=0.2):
        if policy not in VALID_POLICIES:
            raise ValueError(f"unknown cache policy '{policy}' (valid: {VALID_POLICIES})")
        self.policy = policy
        self.history = max(1, int(history))
        self.blend_w = float(blend_w)
        self.ewma_alpha = ewma_alpha
        self.holt_alpha = holt_alpha
        self.holt_beta = holt_beta
        # causal per-account state
        self.prev_freq = {}                                   # account -> last cumulative freq
        self.hist = defaultdict(lambda: deque(maxlen=self.history))  # account -> recent deltas
        self.ewma = {}                                        # account -> ewma scalar
        self.holt = {}                                        # account -> (level, trend)
        # oracle
        self.oracle_windows = None                           # list[dict[account]->count]
        self.window_tx = None                                # tx per window
        self.position_tx = 0                                 # current Tx_Read (set each refresh)
        # gbt (best-effort)
        self._gbt = None
        self._gbt_tried = False
        self._gbt_path = None

    # ---- caller hooks ---------------------------------------------------------
    def set_position(self, tx_read):
        """Tell the predictor how many txs have been read (for the oracle window index)."""
        self.position_tx = int(tx_read)

    def load_oracle(self, windows, window_tx):
        """Supply the trace-derived per-window access counts for the oracle policy."""
        self.oracle_windows = windows
        self.window_tx = max(1, int(window_tx))

    def set_gbt_path(self, path):
        self._gbt_path = path

    # ---- history --------------------------------------------------------------
    def _update_history(self, account, cum_freq):
        prev = self.prev_freq.get(account, 0)
        delta = cum_freq - prev
        if delta < 0:                       # safety: counter reset/prune
            delta = cum_freq
        self.prev_freq[account] = cum_freq
        self.hist[account].append(delta)
        return delta

    # ---- per-policy scores (all causal except oracle) -------------------------
    def _score_ewma(self, account, delta):
        e = self.ewma.get(account)
        e = delta if e is None else self.ewma_alpha * delta + (1 - self.ewma_alpha) * e
        self.ewma[account] = e
        return e

    def _score_holt(self, account, delta):
        st = self.holt.get(account)
        if st is None:
            level, trend = float(delta), 0.0
        else:
            lvl0, tr0 = st
            level = self.holt_alpha * delta + (1 - self.holt_alpha) * (lvl0 + tr0)
            trend = self.holt_beta * (level - lvl0) + (1 - self.holt_beta) * tr0
        self.holt[account] = (level, trend)
        return max(0.0, level + trend)      # 1-step-ahead forecast

    def _score_ar(self, account):
        h = list(self.hist[account])
        n = len(h)
        if n == 0:
            return 0.0
        if n == 1:
            return max(0.0, float(h[0]))
        xbar = (n - 1) / 2.0
        ybar = sum(h) / n
        num = sum((x - xbar) * (y - ybar) for x, y in enumerate(h))
        den = sum((x - xbar) ** 2 for x in range(n)) or 1.0
        slope = num / den
        intercept = ybar - slope * xbar
        return max(0.0, intercept + slope * n)   # forecast at the next step

    def _score_oracle(self, account):
        if not self.oracle_windows or not self.window_tx:
            return 0.0
        nxt = self.position_tx // self.window_tx + 1
        if 0 <= nxt < len(self.oracle_windows):
            return self.oracle_windows[nxt].get(account, 0)
        return 0.0

    def _ensure_gbt(self):
        if self._gbt_tried:
            return self._gbt
        self._gbt_tried = True
        try:
            import joblib  # noqa
            self._gbt = joblib.load(self._gbt_path) if self._gbt_path else None
        except Exception as e:
            print(f"[cache-policy] gbt unavailable ({e}); falling back to 'ar'", flush=True)
            self._gbt = None
        return self._gbt

    def _score_gbt(self, account, cum_freq, delta):
        model = self._ensure_gbt()
        if model is None:
            return self._score_ar(account)   # honest fallback
        # CAUSAL features from the ring buffer (lags + rolling stats + trend + recency).
        # NOTE: keep in sync with the offline feature builder and verify it is leak-free.
        h = list(self.hist[account])
        W = self.history
        lags = (h + [0] * W)[-W:]
        mean = sum(h) / len(h) if h else 0.0
        var = sum((x - mean) ** 2 for x in h) / len(h) if h else 0.0
        std = math.sqrt(var)
        trend = (h[-1] - h[-2]) if len(h) >= 2 else 0.0
        feat = lags + [mean, std, trend, float(cum_freq), float(len(h))]
        try:
            return float(model.predict([feat])[0])
        except Exception:
            return self._score_ar(account)

    def _raw_score(self, account, cum_freq, delta):
        p = self.policy
        if p == "frequency":
            return float(cum_freq)
        if p == "ewma":
            return self._score_ewma(account, delta)
        if p == "holt":
            return self._score_holt(account, delta)
        if p == "ar":
            return self._score_ar(account)
        if p == "gbt":
            return self._score_gbt(account, cum_freq, delta)
        if p == "oracle":
            return self._score_oracle(account)
        return float(cum_freq)

    # ---- ranking (the only thing reconfiguration calls) -----------------------
    def rank(self, leaves, top_n):
        """leaves: list of (key, value, frequency, epoch). Returns the top_n by policy
        score as (key, value, frequency, epoch) -- frequency is the account's REAL tracked
        frequency (so proxy insertion/stickiness is identical to the persistence baseline)."""
        if top_n <= 0 or not leaves:
            return []
        rows = []
        for key, value, freq, epoch in leaves:
            delta = self._update_history(key, freq)
            s = self._raw_score(key, freq, delta)
            rows.append([key, value, freq, epoch, s])
        if self.blend_w > 0.0 and self.policy != "frequency":
            smax = max((r[4] for r in rows), default=0.0) or 1.0
            fmax = max((r[2] for r in rows), default=0.0) or 1.0
            w = self.blend_w
            for r in rows:
                r[4] = (1 - w) * (r[4] / smax) + w * (r[2] / fmax)
        rows.sort(key=lambda r: r[4], reverse=True)
        return [(r[0], r[1], r[2], r[3]) for r in rows[:top_n]]


# ---- trace precompute for the oracle policy -----------------------------------
def build_oracle_windows(trace_path, window_tx, max_rows=None):
    """Bucket the trace into windows of `window_tx` transactions and count per-account
    accesses (an account is 'accessed' as either sender or receiver, matching how the
    trie charges a lookup for both). Returns list[dict[account_id(str)] -> count]."""
    import csv
    windows = []
    cur = {}
    seen = 0
    with open(trace_path, mode="r") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if len(row) < 2:
                continue
            s = str(row[0]).strip()
            r = str(row[1]).strip()
            cur[s] = cur.get(s, 0) + 1
            cur[r] = cur.get(r, 0) + 1
            seen += 1
            if seen % window_tx == 0:
                windows.append(cur)
                cur = {}
            if max_rows and seen >= max_rows:
                break
    if cur:
        windows.append(cur)
    return windows
