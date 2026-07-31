import json
import os


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name, default):
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


def _env_float(name, default):
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else default


def _env_json_list(name, default):
    value = os.environ.get(name)
    return json.loads(value) if value not in (None, "") else default


# One IP per shard machine (index i = shard i). The distributed run puts one
# client/server process on each of these hosts. Override per run with
# HSTAR_SHARD_IPS_JSON='["10.0.0.1", "10.0.0.2", ...]'.
SHARD_IPS = _env_json_list(
    "HSTAR_SHARD_IPS_JSON",
    ['127.0.0.1'] * 10,
)


LEADER_PORT_FOR_BATCH_RCV = 5000
LEADER_PORT_FOR_ACK_RCV = 5001
RECONF_SENDING_PORT = 5002  # with respect to first shard (i.e., first shard (shard 0) sends reconf msg to other shards using this port)
RECONF_ACK_RECEIVE_PORT = 5003  # with respect to first shard (i.e., first shard (shard 0) receives reconf ack from other shards using this port)
RECONF_INFORM_LOCAL = 5004 # shards (except first shard) inform its client regarding reconfiguration

BASE_PORT = 5100  # Starting port number for nodes
BLOCK_RCV_PORT = 6000
CROSS_SHARD_PORT = 6002

VALIDATORS = 50

Local_Host = '127.0.0.1'
Any_Host = '0.0.0.0'

'''
    - only for client.py
'''

TX_PER_BLOCK = 1000  # Transactions per block (hard restriction)

Transaction_Rate = _env_int("HSTAR_TX_RATE", 8000) # in tps

block_creation_interval = 3

# Cross-shard tx are accumulated per receiver and sent as one batch when the
# pool reaches this size. Larger batches mean ~N x fewer cross-shard sends (and
# ACK waits), but the serialized batch must fit the receiver's recvfrom buffer
# (see server.batch_handling, now 65535). Env-tunable for sweeps.
BATCH_SIZE = _env_int("HSTAR_BATCH_SIZE", 10)

Cross_shard_Network_Congession_Delay = 0.001

# --- BrokerChain baseline (Huang et al., INFOCOM'22) -------------------------
# Number of global broker accounts (replicated in every shard) that bridge
# cross-shard transfers in --useBroker mode. A cross-shard tx A->B is settled as
# two intra-shard legs (A->broker, broker->B), each routed through one of these.
broker_count = _env_int("HSTAR_BROKER_COUNT", 16)
BROKER_IDS = [f"broker_{i}" for i in range(broker_count)]

# Non-blocking inter-shard hop cost (seconds) to hand a broker's second leg
# (broker->B) to the destination shard. This REPLACES the relay baseline's
# blocking cross-shard ACK: BrokerChain pays a one-way notification, not an
# atomic two-phase commit. Defaults to the network congestion delay.
broker_hop_delay = _env_float("HSTAR_BROKER_HOP_DELAY", Cross_shard_Network_Congession_Delay)

# Stage 3 (BrokerChain CLPA): periodically re-partition accounts to shards from the
# recent transaction graph (constrained label propagation, clpa.py) to cut cross-shard
# load -- BrokerChain's second defining pillar. Applies to the BrokerChain arm ONLY
# (gated on --brokerchain in client.py); the partition is rebuilt deterministically on
# every shard (each reads the full trace -> same graph -> same labels, no coordination).
# Default on; HSTAR_CLPA=0 disables it (BrokerChain-without-CLPA ablation).
# HSTAR_CLPA_INTERVAL = transactions between re-partitions (0 -> epoch_length*TX_PER_BLOCK).
clpa_enabled = _env_bool("HSTAR_CLPA", True)
clpa_interval = _env_int("HSTAR_CLPA_INTERVAL", 0)
# Decay applied to the accumulated CLPA tx-graph after each re-partition.
# 1.0 = full accumulation: CLPA optimizes the cumulative GLOBAL graph, so the
# cut reduction compounds into the live partition. 0.0 = legacy per-window reset
# (graph discarded each interval -> CLPA sees only a disjoint window subgraph and
# barely moves accounts -> cross-shard fraction stays flat). 0<d<1 = exponentially
# weighted recent graph (recency without unbounded growth).
clpa_decay = _env_float("HSTAR_CLPA_DECAY", 1.0)

# Per-attempt timeout (seconds) when waiting for a cross-shard batch ACK over UDP.
# On a cluster LAN a real ACK arrives in <1ms, so the original 1.0s only ever
# bounds LOST/dropped packets -- under load that 1s x 2 retries = 2s wasted per
# unacked batch, collapsing block creation to ~50s/block. Lower it (e.g. 0.25)
# to give up faster on dropped packets. Applied equally to all modes, so the
# baseline-vs-forecast comparison stays fair. Default 1.0 = original behavior.
ack_timeout = _env_float("HSTAR_ACK_TIMEOUT", 1.0)

# Number of blocking ACK-wait attempts per cross-shard batch (was hard-coded 2
# in cross_shard.py). The wait does NOT retransmit the batch -- each "attempt"
# only re-reads the same ACK socket -- so extra attempts merely lengthen the
# wait on a genuinely dropped packet. The total wait is bounded by
# ack_timeout * ack_retries. Default 1.
ack_retries = _env_int("HSTAR_ACK_RETRIES", 1)

# Whether a sender blocks waiting for a receiver ACK after each cross-shard
# batch send. The current simulator ignores the ACK result in helper/helper.py,
# so on HPC this wait mostly turns bursty UDP drops into long wall-clock stalls.
# Keep True by default for local/protocol smoke tests; set it to False for
# multi-node throughput runs.
wait_for_batch_ack = _env_bool("HSTAR_WAIT_FOR_BATCH_ACK", True)

# SO_RCVBUF (bytes) for the cross-shard UDP sockets (the batch receiver on
# LEADER_PORT_FOR_BATCH_RCV and the per-send ACK listener on
# LEADER_PORT_FOR_ACK_RCV). Raises the kernel datagram backlog so a hot,
# single-threaded receiver absorbs bursts instead of silently dropping them.
# May be clamped by net.core.rmem_max on the cluster (set non-fatally). 4 MiB.
cross_rcvbuf_bytes = _env_int("HSTAR_CROSS_RCVBUF_BYTES", 4 * 1024 * 1024)

# When False (default), the per-batch cross-shard chatter is suppressed:
# "Batch verification successful...", "Batch Valid!", "Sent batch ack ...".
# These fire once per cross-shard tx (100k+ lines/run) and only bloat the logs;
# result.txt metrics (parsed by result_calc.py) do not depend on them. Error
# lines (decode/verify failures, bind errors) stay unconditional. Set
# HSTAR_CROSS_DEBUG=1 to restore the verbose per-batch tracing.
cross_debug = _env_bool("HSTAR_CROSS_DEBUG", False)

# Number of worker threads draining the cross-shard batch receiver
# (server.batch_handling, port LEADER_PORT_FOR_BATCH_RCV). A single thread
# cannot verify+ACK a hot shard's incoming bursts fast enough, so its kernel
# UDP buffer overflows, batches are dropped, and senders time out. Multiple
# workers recvfrom the same socket and ACK in parallel, draining bursts faster.
# Applied equally to both modes, so the A/B stays fair. Default 4; set 1 for the
# original single-threaded behavior.
cross_recv_threads = _env_int("HSTAR_CROSS_RECV_THREADS", 4)

epoch_length = _env_int("HSTAR_EPOCH_LENGTH", 50)  # blocks per epoch (val trie update)

world_length = _env_int("HSTAR_WORLD_LENGTH", 5 * epoch_length)  # blocks per world trie update

# Fraction of a shard's validator set reshuffled at each reconfiguration. The incoming
# validators do not hold the outgoing ones' LOCAL tier, so that state cannot serve their
# lookups and must be re-fetched from the tier below -- from PROXY for eMPT, from WORLD
# for tMPT/Monoxide. This is the lookup-side mechanism of Sec. III-C, and it is what the
# old epoch-prune-only path silently omitted (local survived reconfiguration with a
# ~2-epoch recency window, so NEITHER arm ever re-fetched and the two measured identical:
# cnt_val was bit-identical across arms and tMPT/eMPT state-reads came out at 1.00x).
#
# 1.0 = full reshuffle (faithful default). 0.0 = legacy: no invalidation, epoch prune only
# (restores the pre-fix numbers byte-for-byte, for A/B). See mytrie/reconf.invalidate_local.
reshuffle_frac = _env_float("HSTAR_RESHUFFLE_FRAC", 1.0)

Total_tx = _env_int("HSTAR_TOTAL_TX", 1000000)

# Hard wall-clock cap per shard (seconds). 0 = no cap (original behavior).
# A hot receiver can be fed cross-shard tx faster than its sub-shards drain, so
# its mempool never empties and the main thread deadlocks on the sub-shard
# join() -> the shard never writes a summary. When >0, every loop checks this
# deadline so the shard always terminates and reports (partial if capped).
max_run_seconds = _env_int("HSTAR_MAX_RUN_SECONDS", 0)

# Stage 1 (faithful baselines): run the validator + cross-shard-receiver + reconf
# threads INSIDE the client process (merged mode) instead of a separate server.py,
# so the DESTINATION shard applies incoming cross-shard legs to its own state and
# bears their trie + block load (today server.py verifies, ACKs, and DISCARDS them).
# Default False = 2-process behaviour (server.py is launched separately on each
# shard host alongside client.py).
merged_mode = _env_bool("HSTAR_MERGED", False)

# Stage 4 (TIMED state-access cost). The disclosed modeled MPT depth (ceil(log16 N))
# was only ever charged as an inert COUNTER (mytrie/utils._modeled_state_reads) with
# no wall-clock effect, so the single-layer(Monoxide) > trimmed(tMPT) > 3-tier(ours)
# depth gap never moved the plotted latency/throughput (Monoxide and tMPT came out as
# timing twins). When >0, every tier-probe also costs a REAL service time of
# tau * (modeled depth charged) seconds, applied identically at the SAME charge sites
# for ALL arms -- the arms differ only through their structural depth, NOT a per-arm
# sleep (that would be the flagged "faked gap" anti-pattern). A single global tau, so
# the cost ordering emerges from real tier populations. Default 0.0 = OFF = the exact
# untimed-counter behavior (existing runs byte-for-byte unchanged). Suggested starting
# point HSTAR_STATE_TAU=0.0001 (~depth*0.1ms/lookup); calibrate vs block_creation_interval.
state_service_tau = _env_float("HSTAR_STATE_TAU", 0.0)

# Reconfiguration SYNC-VOLUME cost (seconds per volume*medium unit). A reconf resyncs state
# to reshuffled validators, so its cost scales with the tier VOLUME transferred, not a lookup
# depth: full-state arms (tMPT/Monoxide/BrokerChain) resync the full shard state
# (full_state_n * lambda_world) because a random reshuffle leaves their trimmed/flat local
# tier stale; eMPT resyncs only the compact proxy tier (proxy_size * lambda_proxy). eMPT/HSTAR
# also pay it fewer times (splitting, not every epoch). Default 0.0 = OFF (reconf cost
# unchanged). Calibrate HSTAR_RECONF_TAU vs the block interval (full_state_n can be ~1e5, so
# start ~1e-7-1e-6: full sync ~0.1-1s/event, proxy sync ~1-2 orders of magnitude less).
reconf_sync_tau = _env_float("HSTAR_RECONF_TAU", 0.0)

# Stage 4 (DISCLOSED per-tier MEDIUM factor lambda_x). state_service_tau and the modeled
# state-access cost charge only the structural DEPTH ceil(log16 N) of the serving tier;
# they do NOT encode WHERE a tier lives (the paper's lambda_x: memory-resident local ~1,
# warm proxy cache ~1.5-2, cold/secondary-storage world ~5-10). Set these to realize the
# paper's grounded model ell_x = D(N_x)*lambda_x*t_o; the grounded operating point is
# lambda 1:2:10 (HSTAR_LAMBDA_PROXY=2, HSTAR_LAMBDA_WORLD=10). Default 1:1:1 = neutral =
# the exact depth-only behavior, so existing runs are byte-for-byte unchanged unless set.
lambda_local = _env_float("HSTAR_LAMBDA_LOCAL", 1.0)
lambda_proxy = _env_float("HSTAR_LAMBDA_PROXY", 1.0)
lambda_world = _env_float("HSTAR_LAMBDA_WORLD", 1.0)

# Faithful CROSS-SHARD COORDINATION cost. A cross-shard transfer pays a confirmation
# cost an intra-shard tx does not: destination-block confirmation, relay/withdraw
# Merkle-proof verification, and cross-shard 2PC messaging. The current model only
# charged the split state lookups (withdraw+deposit) with NO such surcharge (the runs
# also had wait_for_batch_ack=0), so the cross-shard RATIO barely moved latency/TPS --
# which is why BrokerChain's whole contribution (cutting that ratio via CLPA) didn't
# show. When >0, each cross-shard LEG (mode "withdraw" on the source + "deposit" on the
# destination) pays an ADDITIONAL modeled cost of this many depth-units, priced by the
# SAME state_service_tau (one calibrated time scale). It is UNIFORM for every arm -- the
# ranking moves only through each arm's cross-shard ratio (ours 62.6% / tmpt,mono 59% /
# broker 36%), NOT a per-arm injected penalty (that would be the flagged "faked gap").
# Default 0 = OFF = unchanged. Suggested calibration: a cross-shard tx needs ~1 extra
# destination-block confirmation, so a leg surcharge on the order of full_state_depth
# (set HSTAR_XSHARD_COORD ~5-50, requires HSTAR_STATE_TAU>0); sweep + DISCLOSE the value.
xshard_coord_cost = _env_float("HSTAR_XSHARD_COORD", 0.0)

# PreCache: predictive hot-account cache policy for the eMPT proxy tier. Selects how the
# per-epoch proxy refresh RANKS world-trie accounts for promotion (see cache_predictor.py
# / mytrie.reconf.reconfiguration). 'frequency' (default) = the reactive "what was hot
# stays hot" baseline = byte-for-byte unchanged. Others: ewma/holt/ar (causal per-account
# forecasts), gbt (trained Phase-1 model, best-effort), oracle (true next-window count =
# headroom CEILING, peeks at the future -- diagnostic only, not a real policy).
cache_policy = os.environ.get("HSTAR_CACHE_POLICY", "frequency")
cache_blend_w = _env_float("HSTAR_CACHE_BLEND_W", 0.0)      # 0 = pure policy; >0 blends with norm freq
cache_history = _env_int("HSTAR_CACHE_HISTORY", 8)          # per-account ring-buffer length W
# Refresh the hot cache every N blocks (independent of epoch_length). 0 = OFF = only the
# normal epoch reconfiguration refreshes it (which, in short saturated runs, may never
# fire -> the cache stays at its preload). Set >0 to ACTIVATE the cache within a run; it is
# applied IDENTICALLY to every policy, so it is not a confound.
cache_refresh_blocks = _env_int("HSTAR_CACHE_REFRESH_BLOCKS", 0)
# Optional offline gradient-boosted model for --cache-policy gbt. Not shipped; if
# the file is absent the predictor falls back to the inline AR policy.
gbt_artifact_path = os.environ.get("HSTAR_GBT_PATH", "models/gbt_account_k1.joblib")

# Stage 4 (COMPARABLE committed count across ALL arms). A cross-shard transfer is
# settled as a source leg (withdraw/leg1, committed in the sender shard) and a
# destination leg (deposit/leg2, committed in the receiver shard -- via the merged
# ingestion path in client.py for Monoxide/tMPT/ours, or the broker relay in
# helper.py for BrokerChain). Counting BOTH legs inflates the committed-tx / latency
# denominator for every relay arm and -- because BrokerChain already collapsed its
# legs -- left the arms on DIFFERENT bases, so committed-based TPS was not comparable
# across arms (Monoxide/tMPT ~1.46x inflated vs broker). When True, the destination
# leg stays in the block as REAL load but is tagged "_leg2" so create_block does NOT
# count it as a separate committed logical tx / latency sample -> every arm counts a
# cross-shard transfer ONCE (via its source leg). Default False = legacy (each leg
# counted) behavior, byte-for-byte unchanged. Enabled by HSTAR_LOGICAL_TX_COUNT; the
# old name HSTAR_BROKER_LOGICAL_COUNT is honored as a backward-compatible alias (either
# turns it on). broker_count_legs_logical kept as an alias for helper.py.
count_legs_logical = _env_bool("HSTAR_LOGICAL_TX_COUNT", False) or _env_bool("HSTAR_BROKER_LOGICAL_COUNT", False)
broker_count_legs_logical = count_legs_logical

# Balance factor in the hotness score H = alpha*T_hat + (1-alpha)*G (client.py
# compute_hotness_scores). Env-tunable so the paper's alpha sweep (Fig. 16) can
# vary it per run without editing config. Default 0.7 = unchanged.
alpha = _env_float("HSTAR_ALPHA", 0.7)

# Hot-split threshold: a shard is a split candidate when its (effective) hotness
# score exceeds this. Env-tunable (float) so the hotness-score sweep (Fig. 14)
# can vary H over 0.5..2.0 per run. Default 1 = unchanged.
hotnessThreshold = _env_float("HSTAR_HOTNESS_THRESHOLD", 1.0)

# Diagnostic time-series logging, now ON by default so EVERY run stores the full
# metric set (aggregate tps/latency are always written; pool size is unconditional;
# these add per-epoch tps+latency and the hotness trace). Goal: any over-time /
# per-epoch figure can be rebuilt from an existing run without re-launching on the
# HPC. Both write to a dedicated file or additive result.txt lines, so simulation
# results and the existing parsers are unaffected. Set the env var to 0 to opt out.
#   HSTAR_LOG_HOTNESS -> result_hotness.txt: per-block "Time, Shard, Hotness"
#                        (drives Fig. 15 hotness-over-time + split markers).
#   HSTAR_LOG_EPOCH   -> result.txt "Epoch sample" lines (cumulative committed
#                        + total_latency + wall time, one per committed epoch on
#                        shard 0) -> per-epoch throughput (d committed / d t) AND
#                        per-epoch avg tx latency (d latency / d committed). The
#                        sample is driven by committed_tx_total(), so it fires
#                        every epoch for EVERY arm (incl. low-reconf HSTAR).
#                        Reconf LATENCY per epoch is logged unconditionally.
log_hotness = _env_bool("HSTAR_LOG_HOTNESS", True)
log_epoch_tps = _env_bool("HSTAR_LOG_EPOCH", True)

poolThresholdWithHotScore = 5000

poolThreshold = 100000000

# Size of the per-shard hot-account cache (proxy_trie). Each epoch the
# reconfiguration promotes the top-N hottest accounts (by access frequency)
# from the world trie into proxy_trie, so cross-shard hot-receiver lookups
# resolve at proxy instead of falling through to world (which sleeps 1ms each).
# The top ~100 accounts already cover ~53% of received traffic; 500 is a safe
# knee. Set HSTAR_HOT_CACHE_SIZE=0 to disable (restores the empty-proxy baseline).
HOT_CACHE_SIZE = _env_int("HSTAR_HOT_CACHE_SIZE", 500)

# Size of the per-shard HOT (val/local) tier for the bounded-cache re-tiering. When
# >0, val is size-capped to the top-VAL_CACHE_SIZE accounts by frequency and every
# lookup writes back to the tier that served it (mytrie/utils.update_val_trie), so
# warm accounts stay in proxy and the proxy tier actually serves lookups instead of
# being starved by an unbounded write-through val. reconf.retier re-partitions
# val/proxy/world (cv=VAL_CACHE_SIZE, cp=HOT_CACHE_SIZE, rest=world) every
# HSTAR_CACHE_REFRESH_BLOCKS blocks. Trace-replay: cv=1000,cp=20000 -> ~17% proxy
# (matches the p_l/p_p/p_w cost model). 0 = OFF = the unbounded-val baseline
# (existing runs byte-for-byte unchanged). Applies to tMPT/Monoxide too (proxy-less)
# for a fair val-cap comparison.
VAL_CACHE_SIZE = _env_int("HSTAR_VAL_CACHE_SIZE", 0)

# Predictive hot-shard controls. `forecast_lead` is the default k-step lookahead
# for --forecast mode; command-line --lead still overrides it. `split_cooldown`
# prevents forecast/reactive triggers from repeatedly splitting the same shard
# before the previous split has had time to drain.
forecast_lead = _env_int("HSTAR_FORECAST_LEAD", 10)
split_cooldown_seconds = _env_float("HSTAR_SPLIT_COOLDOWN_SECONDS", 120.0)

# --- Equal-budget resource-fairness baselines. Both REUSE HSTAR's exact split
# machinery and change ONLY the trigger, so per-split cost is identical and the
# comparison is controlled; committee-seconds are measured post-hoc from the
# per-split records in the run output.
#   autoscale (HSTAR_SPLIT_AT_EPOCH=1): reactive hotness trigger, but the split is
#     DEFERRED to the epoch boundary -> isolates HSTAR's in-epoch timing from an
#     epoch-delayed autoscaler that reacts the same way, one epoch late.
#   overprov (HSTAR_OVERPROV=1): FORCE a split every epoch on shards with index
#     < HSTAR_OVERPROV_K, IGNORING hotness -> isolates HSTAR's hotspot targeting
#     from static uniform over-provisioning. K defaults to a large sentinel, i.e.
#     "every shard permanently doubled"; set K < shard count to match HSTAR's
#     committee-seconds. For both, set HSTAR_SPLIT_COOLDOWN_SECONDS=0 so the
#     epoch gate is the sole limiter.
split_at_epoch_only = _env_bool("HSTAR_SPLIT_AT_EPOCH", False)
overprov = _env_bool("HSTAR_OVERPROV", False)
overprov_k = _env_int("HSTAR_OVERPROV_K", 1000000)


'''
    - Run environment (multi-node launch)
'''

# True: bind/advertise the host's public IP (needs outbound internet). False: use
# the node's internal IP, socket.gethostbyname(socket.gethostname()), which is what
# a cluster with no public addressing needs.
USE_GLOBAL_IP = _env_bool("HSTAR_USE_GLOBAL_IP", False)

# Data paths (client.py reads these from config so a launcher can set them per run).
trace_path = os.environ.get("HSTAR_TRACE", "data/transactions.csv")
partition_path = os.environ.get("HSTAR_PARTITION_JSON", "data/10_shards.json")
id_to_address_path = os.environ.get("HSTAR_ID2ADDR", "data/id_to_address.json")


# ---------------------------------------------------------------------------
# Machine-specific overrides (untracked, optional).
#
# Put any per-host values you used to hand-edit here -- default SHARD_IPS, data
# paths, IP mode, etc. -- into a config_local.py file next to this one. It is
# imported last, so the names it defines OVERRIDE the defaults above, and it is
# git-ignored, so config.py itself never needs local edits and always pulls
# cleanly (no more merge conflicts silently dropping changes). A missing file is
# not an error. Example config_local.py:
#
#     SHARD_IPS = ["10.0.0.1", "10.0.0.2"]
#     trace_path = "/scratch/me/trace.csv"
#
# Prefer the HSTAR_* environment variables (the launcher sets those) when a
# value changes per run; use config_local.py for stable per-machine settings.
# ---------------------------------------------------------------------------
try:
    from config_local import *  # noqa: F401,F403  (untracked per-host overrides)
except ImportError:
    pass
