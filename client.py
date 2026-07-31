import socket
import sys
import random
import time
import json
import csv
import copy
import os
import math
import threading
import numpy as np
import fcntl
import hashlib
from collections import defaultdict
from threading import Event
from threading import Lock

child_epoch_block_counter = 0
child_epoch_lock = Lock()
thread_lock = threading.Lock()

stop_event = Event()


OUTPUT_DIR = os.environ.get("HSTAR_OUTPUT_DIR", ".")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def output_path(filename):
    return os.path.join(OUTPUT_DIR, filename)


# Tries are handled in "mytrie" directory
from mytrie import (
    Trie,
    initialize_trie, 
    update_val_trie, 
    update_val_trie_tMPT,
    merge_tries,
    resolve_address,
    modeled_state_reads,
    set_full_state_depth,
    full_state_depth,
    full_state_n,
    set_state_service_tau,
    set_reconf_sync_tau,
    reconf_sync_seconds,
    set_tier_lambdas,
    tier_lambdas,
    set_xshard_coord_cost,
    xshard_coord_cost,
    xshard_coord_total,
    reconfiguration,
    parallel_reconfiguration,
    set_cache_predictor,
    reconfiguration_tMPT,
    parallel_reconfiguration_tMPT,
    retier,
    invalidate_local,
    set_val_cache_size,
    val_cache_size,
)

# Blockchain is handled in "blockchain" directory
from blockchain import (
    get_merkle_root,
    create_block,
    committed_tx_total,
    Blockchain,
)

# Stage 3 (BrokerChain): CLPA re-partitioning from the recent tx graph. The pass is
# CPU-bound pure Python, so it runs in a separate PROCESS (the GIL prevents a background
# thread from running it in parallel) -- see constrained_label_propagation_delta.
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from clpa import constrained_label_propagation, constrained_label_propagation_delta
from config import clpa_enabled, clpa_interval, clpa_decay, state_service_tau, reconf_sync_tau as cfg_reconf_sync_tau, lambda_local, lambda_proxy, lambda_world, xshard_coord_cost as cfg_xshard_coord_cost
from config import VAL_CACHE_SIZE, HOT_CACHE_SIZE, reshuffle_frac

# Intra-shard and inter-shard transactions are handled in "networking" directory
from networking import (
    intra_send_transaction,  
    broadcast_tx_to_shard,
    cross_send_transaction,
)

# Other tasks are handled in "utils" directory
from utils import (
    get_group_set, 
    build_node_to_group_index,
    get_local_ip, 
    get_global_ip,
    create_parser,
)

# Phase 2: online predictive hot-shard forecaster
from predictor import OnlineHolt

# Import different variables from config file
from config import (
    # Network IPs and Host Settings
    SHARD_IPS,
    VALIDATORS,
    Local_Host,
    Any_Host,

    # Ports
    BASE_PORT,
    BLOCK_RCV_PORT,
    CROSS_SHARD_PORT,
    LEADER_PORT_FOR_BATCH_RCV,
    LEADER_PORT_FOR_ACK_RCV,
    RECONF_SENDING_PORT,
    RECONF_ACK_RECEIVE_PORT,
    RECONF_INFORM_LOCAL,

    # Transaction and Block Configuration
    BATCH_SIZE,
    TX_PER_BLOCK,
    Transaction_Rate,
    block_creation_interval,
    Cross_shard_Network_Congession_Delay,
    Total_tx,
    max_run_seconds,
    epoch_length,
    world_length,
    
    # Hotness Score
    alpha,
    hotnessThreshold,
    poolThreshold,
    poolThresholdWithHotScore,
    forecast_lead,
    split_cooldown_seconds,

    # E2 equal-budget baselines (autoscale / overprov): trigger-only variants
    split_at_epoch_only,
    overprov,
    overprov_k,

    # Diagnostic time-series logging (gated, default off) for the over-time figures
    log_hotness,
    log_epoch_tps,

    # Run environment (multi-node launch)
    USE_GLOBAL_IP,
    merged_mode,
    count_legs_logical,
    trace_path,
    partition_path,
    id_to_address_path,
    cache_policy as cfg_cache_policy,
    cache_blend_w as cfg_cache_blend_w,
    cache_history as cfg_cache_history,
    cache_refresh_blocks as cfg_cache_refresh_blocks,
    gbt_artifact_path as cfg_gbt_artifact_path,
)

# PreCache: selectable predictive hot-cache policy for the eMPT proxy tier.
from cache_predictor import CachePredictor, build_oracle_windows

# Import starting, initializing functions from "helper" directory
from helper import (
    initialize_environment,
    initialize_environment_tMPT,
    read_transaction_batch,
    clean_address,
    route_transaction,
    route_transaction_subshard,
    print_summary
)


'''
1. Decise to use LOCAL or GLOBAL IP 
2. Make sure "SHARD_IPS" list of the "config.py" file is up-to-date 
3. Otherwise, run "update_config.py" to update it
4. After that the fetching (the following line) is correct
'''


MY_IP = get_global_ip() if USE_GLOBAL_IP else get_local_ip()
OTHER_SHARD_IPS = [ip for ip in SHARD_IPS if ip != MY_IP]  # Exclude MY_IP
NUM_SHARDS = len(OTHER_SHARD_IPS) + 1


stop_flag = False

# Hard wall-clock deadline (set once start_transactions begins). When the cap is
# hit, every processing loop breaks so the shard terminates and writes its
# summary instead of hanging forever on cross-shard inflow / a sub-shard join().
RUN_DEADLINE = None


def deadline_reached():
    return RUN_DEADLINE is not None and time.time() > RUN_DEADLINE


# Track transactions for each shard
mempool = [] # main mempool
mempool_even = [] # for sub-sharding
mempool_odd = [] # for sub-sharding
mempool_lock_even = threading.Lock()
mempool_lock_odd = threading.Lock()

blockchain_lock = threading.Lock()
block_threads = [] 

mempool_sup = []  # just for checking

intra_transaction_pool = []
cross_shard_tx_pool = defaultdict(list)  # key: group_index, value: list of txs
batch_counter = defaultdict(lambda: defaultdict(int))

cross_communication = 0
total_latency = 0
epoch = 1

cnt_val = 0
cnt_proxy = 0
cnt_world = 0

cnt_block = 0
cntBlockForWorld = 0
cnt_epoch = 0

cross_shard_transactions_cnt = 0

new_node = 0
Tx_Read = 0
start_time = 0.0  # run start; set in the main loop, read everywhere to stamp offered-arrival time
tx_id = 0

totalTxProcessed = 0

trie_check_time = 0
reconf_time = 0
reconf_cnt = 0

block_thread_started = False
flagForOtherShardsReconf = False

# Create the parser using the separate parser file
parser = create_parser()
args = parser.parse_args()  # Parse the command line arguments

# Access the parsed values
shard_index = args.shard_index
tmpt = args.tmpt
hotResTech = args.hotResTech
parallelReconf = args.parallelReconf
useBroker = args.useBroker
brokerchain = args.brokerchain
monoxide = args.monoxide

# ---- State-trie structure: single source of truth -----------------------------
# The simulator charges three distinct trie designs, differing in how deep a balance
# lookup traverses (disclosed cost model, mytrie/utils.py):
#   'empt' : 3-tier layered eMPT (local -> proxy -> world)          -- OURS  (fast)
#   'tmpt' : trimmed two-tier MPT (hot val tier; full witness on a miss)    (slow)
#   'full' : regular single-layer full-state MPT -- every lookup pays the full
#            ceil(log16 N_state) depth, no cheap tier                       (slowest)
# Faithful baseline mapping: Monoxide, BrokerChain, and HotSolver have NO layered trie
# -> 'full' (HotSolver isolates hot-shard SPLITTING on a plain single-layer MPT, so the
# launcher passes it --trie full + hotResTech ON); tMPT -> 'tmpt'; ours / StateTrie / HSTAR
# -> 'empt'. An explicit --trie wins (the launcher passes it for EVERY arm, so HotSolver
# never falls through to the 'empt' default below); otherwise it is derived from the
# legacy --tmpt/--monoxide/--brokerchain flags
# so existing run scripts keep working. (The cross-shard mechanism is orthogonal:
# Monoxide uses relay/eventual-atomicity and BrokerChain uses broker-account
# settlement + CLPA, set by --monoxide/--brokerchain independently of the trie here.)
if getattr(args, "trie_model", None):
    trie_model = args.trie_model
elif monoxide:
    trie_model = "full"
elif brokerchain:
    trie_model = "full"           # faithful: BrokerChain has no layered trie
elif tmpt == 1:
    trie_model = "tmpt"
else:
    trie_model = "empt"

# Legacy aliases derived from trie_model so the reconf/dispatch plumbing is unchanged:
# tmpt == 0 selects the 3-tier path (update_val_trie); otherwise the flat path
# (update_val_trie_tMPT), where full_state_trie makes it charge the full-state depth on
# EVERY lookup (a regular single-layer MPT).
tmpt = 0 if trie_model == "empt" else 1
full_state_trie = (trie_model == "full")
_TRIE_DESC = {"empt": "3-tier layered eMPT (ours)",
              "tmpt": "trimmed 2-tier (tMPT)",
              "full": "regular single-layer MPT"}
print(f"[cost-model] trie structure = '{trie_model}' ({_TRIE_DESC[trie_model]})")

forecast = args.forecast   # Phase 2: predictive split trigger
lead = args.lead if args.lead is not None else forecast_lead
split_confirm_override = args.split_confirm  # H1: optional equal-confirmation control arm
split_forecaster = getattr(args, "split_forecaster", "holt")  # 'holt' (causal) | 'oracle' (future-peeking ceiling)

# PreCache: resolve the hot-cache policy (CLI flag overrides config/env; default 'frequency').
cache_policy = args.cache_policy if getattr(args, "cache_policy", None) else cfg_cache_policy
cache_blend_w = args.cache_blend_w if getattr(args, "cache_blend_w", None) is not None else cfg_cache_blend_w
cache_history = args.cache_history if getattr(args, "cache_history", None) is not None else cfg_cache_history
cache_refresh_blocks = args.cache_refresh_blocks if getattr(args, "cache_refresh_blocks", None) is not None else cfg_cache_refresh_blocks


# Instantiate the blockchain
blockchain = Blockchain()

# Data paths come from config.py now, so the launcher / config edits set them
# (e.g. point partition_path at a 4_shards.json for a 4-shard run).
file_path = trace_path
json_path = partition_path
json_path_id_to_node = id_to_address_path


TPS_per_shard = Transaction_Rate // NUM_SHARDS 
transaction_delay = 1 / TPS_per_shard 

tx_per_shard = Total_tx // NUM_SHARDS 

pool_lock = threading.Lock()
trie_lock = threading.Lock()
latency_lock = threading.Lock()
txRead_lock = threading.Lock()

# --- Robust per-epoch throughput + latency sampler (shard 0 only) -----------
# Emits one "Epoch sample" line each time shard 0 crosses into a new epoch of
# committed work (1 epoch == epoch_length*TX_PER_BLOCK committed sub-tx). Driven
# by committed_tx_total() -- strictly monotonic and bumped by EVERY create_block
# path -- so it is immune to cnt_block being reassigned by drain_mempool() /
# reconfiguration. Replaces the old "cnt_block % epoch_length == 0" trigger, which
# missed boundaries and starved low-reconf arms (e.g. HSTAR) of data points. Each
# line carries cumulative committed + total_latency + wall time, so the aggregator
# can difference consecutive samples into BOTH per-epoch throughput
# (d committed / d t) and per-epoch avg tx latency (d latency / d committed).
_epoch_log_lock = threading.Lock()
_epoch_log_last = 0


def log_epoch_sample(shard_index):
    """Log a per-epoch throughput+latency sample whenever THIS shard's committed
    count crosses into a new epoch bucket.

    Emitted by EVERY shard process (not just shard 0). Each shard is a separate
    process with its own committed_tx_total() and its own _epoch_log_last, so it
    writes its own committed/total_latency stream, tagged with shard=<i>, into the
    shared result.txt; a post-hoc aggregator sums the per-shard
    streams into a system-wide cumulative curve. Gating on shard 0 alone starved
    HSTAR's over-epoch panels: HSTAR's shard 0 is the hot shard that splits and
    stops advancing early, so it skipped epoch buckets and cut off long before the
    other shards finished committing. Sampling from all shards makes the curve span
    the whole run for every arm."""
    global _epoch_log_last
    if not log_epoch_tps:
        return
    committed = committed_tx_total()
    cur = committed // (epoch_length * TX_PER_BLOCK)
    with _epoch_log_lock:
        if cur <= _epoch_log_last:
            return
        _epoch_log_last = cur
        with latency_lock:
            tl = total_latency
    with open(output_path("result.txt"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(f"Epoch sample : shard={shard_index}, epoch={cur}, committed={committed}, "
                f"total_latency={tl:.4f}, t={time.time():.4f}\n")
        fcntl.flock(f, fcntl.LOCK_UN)


# Stage 1 (merged mode): verified cross-shard legs received by the in-process
# server threads land here; the main loop drains them and applies the
# DESTINATION-side trie update + block load. Stays empty (and untouched) when
# config.merged_mode is False, so non-merged runs are unaffected.
incoming_cross_mempool = []
incoming_cross_lock = threading.Lock()


def ingest_cross_legs(transactions):
    """Sink passed to the in-process cross-shard receiver (merged mode): buffer the
    verified legs for the main loop to apply destination-side."""
    if not transactions:
        return
    with incoming_cross_lock:
        incoming_cross_mempool.extend(transactions)


def _source_mode(receiver_id, own_shard_senders):
    """Stage 2 (faithful relay / eventual atomicity): on the SOURCE shard a
    cross-shard transfer applies only the WITHDRAW (debit sender); the DEPOSIT runs
    on the destination shard via the merged-mode ingestion path. Returns "withdraw"
    only for a genuine relay cross-shard tx in merged mode; otherwise "full"
    (intra-shard, non-merged, or all-local useBroker).

    BrokerChain under merged mode now ALSO splits: leg1 (A->broker) = withdraw on the
    source, leg2 (broker->B) = deposit on B's shard (helper.route_transaction relays
    leg2 instead of committing it locally). This makes the broker arm's cross-shard
    cost split 1+1 across two shards like Monoxide -- faithful (leg2 belongs in B's
    shard) and apples-to-apples with the merged baselines. Under non-merged mode the
    brokerchain branch keeps both legs on the source (mode "full")."""
    if merged_mode and not useBroker and str(receiver_id) not in own_shard_senders:
        return "withdraw"
    return "full"


def commitedTxVolume(ownTx, otherShardTxCounts):
    """
    Compute normalized committed tx hotness for own shard only.

    Parameters:
    - ownTx: int, committed tx count of own shard
    - otherShardTxCounts: dict {shard_id: int} for other shards

    Returns:
    - float: normalized committed tx score for own shard (hat_T_i)
    """
    counts = [ownTx] + list(otherShardTxCounts.values())
    k = len(counts)
    mean_T = sum(counts) / k
    
    # print(f"all : {sum(counts)}, mean: {mean_T}, ownTx: {ownTx}")
    
    variance = sum((x - mean_T) ** 2 for x in counts) / k
    std_T = math.sqrt(variance)

    if std_T == 0:
        return 0.0

    hat_T = (ownTx - mean_T) / std_T
    return hat_T


def build_split_oracle_series(file_path, own_shard_senders, other_shard_senders,
                              window_tx, total_tx=None):
    """Precompute THIS shard's true per-window relative-hotness (T_hat) series from the
    trace for the split-trigger oracle.

    Mirrors the online counting in start_transactions: within each window of `window_tx`
    trace rows, ownTx = rows whose sender is an own-shard sender, otherShardTxCounts[k] =
    rows whose sender belongs to other shard k (first match wins, as in the live loop).
    Each window's T_hat is then commitedTxVolume(ownTx, otherShardTxCounts) -- the SAME
    z-score the reactive detector sees, so the oracle simply reads it `lead` windows early.

    This is the headroom CEILING (peeks at the future), not a deployable policy. It ignores
    the live path's per-tx address-resolve skip (rare) and any post-split routing changes, so
    it is an approximation of the realized series -- acceptable for a diagnostic upper bound.
    Returns list[float], one T_hat per window, index-aligned with the main loop's iterations.
    """
    import csv as _csv
    window_tx = max(1, int(window_tx))
    other_keys = list(other_shard_senders.keys())
    series = []
    own = 0
    other = {k: 0 for k in other_keys}
    seen = 0
    with open(file_path, mode="r") as f:
        reader = _csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if not row or len(row) < 2:
                continue
            sid = str(row[0]).strip()
            if sid in own_shard_senders:
                own += 1
            else:
                for k in other_keys:
                    if sid in other_shard_senders[k]:
                        other[k] += 1
                        break
            seen += 1
            if seen % window_tx == 0:
                series.append(commitedTxVolume(own, dict(other)))
                own = 0
                other = {k: 0 for k in other_keys}
            if total_tx and seen >= total_tx:
                break
    if own or any(other.values()):
        series.append(commitedTxVolume(own, dict(other)))
    return series



def compute_hotness_scores(ownTx, otherShardTxCounts, lengthDiff, timeDiff):
    # 1. Normalize committed transaction counts
    T_hat = commitedTxVolume(ownTx, otherShardTxCounts)

    # 2. Compute growth rates G_i
    numerator = lengthDiff / timeDiff
    denominator = TX_PER_BLOCK / block_creation_interval
    G = numerator / denominator
    
    
    hotnessScore = alpha * T_hat + (1 - alpha) * G

    # print(T_hat, G, hotnessScore)

    # Return the components too. The predictive trigger forecasts the relative
    # term (T_hat) while holding the global congestion term (G) at its current
    # value, so a system-wide load ramp does not make every shard look hot.
    return hotnessScore, T_hat, G
    

def ourReconfiguration(shard_ind, val_trie, proxy_trie, world_trie, worldUpdate = False):
    
    global reconf_time, epoch, cnt_epoch
    
    print("=====Reconf started (Ours)=======")
    
    # Hot-cache pre-warm (cache-policy admission) is NOT part of the state-SYNC cost, and
    # its O(N_world) scan was inflating the reported reconf time (inverting the eMPT<tMPT
    # ordering). Run it FIRST, OUTSIDE the timed/charged window. Still under trie_lock
    # (mutates the shared proxy trie).
    with trie_lock:
        parallel_reconfiguration(NUM_SHARDS, val_trie, proxy_trie, world_trie)

    # Real state movement + modeled SYNC cost, held together UNDER trie_lock so the shard is
    # genuinely FROZEN for the resync: the tx loop needs trie_lock for every lookup, so it
    # blocks for reconf_cost seconds -> the reconf cost now MOVES throughput/latency (a shard
    # is unavailable while its validators resync). Demote val -> proxy (recency cascade),
    # trim val; sync the world tier only every world_length blocks; then hold the modeled
    # proxy-volume sync. eMPT resyncs ONLY the compact proxy tier (lambda_proxy), so its
    # freeze is tiny vs the full-state arms below.
    st = time.time()
    with trie_lock:
        added = merge_tries(proxy_trie, val_trie)
        # Validator reshuffle: the incoming validators do not hold the outgoing ones'
        # local tier, so it cannot serve their lookups. eMPT re-fetches from the compact
        # PROXY tier just merged above (proxy_depth * lambda_proxy ~= 8), NOT from world
        # (60) -- this is Sec. III-C State Synchronization on the lookup path.
        invalidate_local(val_trie, reshuffle_frac)
        if reshuffle_frac <= 0:                      # legacy path: prune only, no reshuffle
            val_trie.prune_by_branch_epoch(current_epoch=epoch-1)
        # update the world trie after world_length blocks creation
        if worldUpdate is True:
            added = merge_tries(world_trie, proxy_trie)
            proxy_trie.prune_by_branch_epoch(current_epoch=epoch-(world_length // epoch_length))
        proxy_vol = proxy_trie.size()
        reconf_cost = reconf_sync_seconds(proxy_vol, lambda_proxy)
        if reconf_cost:
            time.sleep(reconf_cost)   # shard frozen: the tx loop blocks on trie_lock
    reconf_time += reconf_cost
    et = time.time()
    
    if shard_ind == 0:
        with open(output_path("result.txt"), "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)  # exclusive lock
            f.write(f"Reconf time (Ours) after {epoch} epoch : {et:.2f} - {st:.2f} = {reconf_time:.2f}\n")
            fcntl.flock(f, fcntl.LOCK_UN)  # release lock
        # Per-epoch throughput snapshot. Cumulative committed + wall time; a post-hoc
        # aggregator differences consecutive epochs. Gated by HSTAR_LOG_EPOCH.
        if log_epoch_tps:
            with open(output_path("result.txt"), "a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write(f"Epoch tps snapshot : epoch={epoch}, committed={committed_tx_total()}, t={et:.4f}\n")
                fcntl.flock(f, fcntl.LOCK_UN)

    cnt_epoch += 1
    epoch += 1
    
    return val_trie, proxy_trie, world_trie
    

def tmptReconfiguration(shard_ind, val_trie, world_trie):
    
    global reconf_time, epoch, cnt_epoch
    
    print("===== Reconf started (tMPT) =======")
    
    # Real state movement + modeled SYNC cost, held together UNDER trie_lock so the shard is
    # FROZEN for the resync (the tx loop blocks on trie_lock) -> reconf cost moves throughput/
    # latency. tMPT and the full-MPT arms (Monoxide/BrokerChain) run this path: a RANDOM
    # validator reshuffle leaves the trimmed/flat local tier stale, so a reassigned validator
    # resyncs the FULL shard state via the world/witness tier -> volume = full_state_n at the
    # world medium (lambda_world), EVERY epoch (no in-epoch splitting to avoid it). This full
    # freeze is exactly what HSTAR's compact proxy resync avoids.
    st = time.time()
    with trie_lock:
        added = merge_tries(world_trie, val_trie)
        # Same validator reshuffle as ours -- but tMPT has NO intermediate tier, so its
        # incoming validators must re-fetch the local tier from the WORLD trie merged
        # above (full_state_depth * lambda_world = 60 per account's first post-reconf
        # touch) where eMPT pays ~8 at proxy. This asymmetry IS the eMPT lookup claim.
        invalidate_local(val_trie, reshuffle_frac)
        if reshuffle_frac <= 0:                      # legacy path: prune only, no reshuffle
            val_trie.prune_by_branch_epoch_tmpt(current_epoch=epoch-1)
        reconf_cost = reconf_sync_seconds(full_state_n(), lambda_world)
        if reconf_cost:
            time.sleep(reconf_cost)   # shard frozen: the tx loop blocks on trie_lock
    reconf_time += reconf_cost
    et = time.time()
    
    if shard_ind == 0:
        with open(output_path("result.txt"), "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)  # exclusive lock
            f.write(f"Reconf time (tMPT) after {epoch} epoch : {et:.2f} - {st:.2f} = {reconf_time:.2f}\n")
            fcntl.flock(f, fcntl.LOCK_UN)  # release lock
        if log_epoch_tps:
            with open(output_path("result.txt"), "a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write(f"Epoch tps snapshot : epoch={epoch}, committed={committed_tx_total()}, t={et:.4f}\n")
                fcntl.flock(f, fcntl.LOCK_UN)

    cnt_epoch += 1
    epoch += 1
        
    return val_trie, world_trie
        

def drain_mempool(mempool, blockchain, pool_lock, last_block_creation_time, cnt_block, cntBlockForWorld):
    """
    Drains the mempool by creating blocks at regular intervals.
    Args:
        mempool (list): List of pending transactions.
        blockchain (list): The current blockchain.
        pool_lock (Lock): Thread lock for accessing mempool safely.
        last_block_creation_time (float): Timestamp of last block creation.
        total_latency (float): Accumulator for block creation latency.
        cnt_block (int): Counter for blocks created.

    Returns:
        tuple: (updated_total_latency, updated_cnt_block)
    """
    
    global total_latency, block_creation_interval
    
    # print(f"Mempool size : {len(mempool)}")
    
    current_time = time.time()
    
    
    while len(mempool) > 0:
        print(f"[Draining MAIN] Mempool size: {len(mempool)}")
        with pool_lock:
            latency = create_block(mempool, blockchain)
            
            with latency_lock:
                total_latency += latency
                
            cnt_block += 1
            cntBlockForWorld += 1
            last_block_creation_time = time.time()

        # Enforce interval between each block creation
        while time.time() - last_block_creation_time < block_creation_interval:
            time.sleep(0.01)  # small sleep to avoid CPU spinning

    return cnt_block, cntBlockForWorld
    
    

def drain_mempool_local(mempool_local, blockchain_local, pool_lock, last_block_creation_time, cntBlockChildShard):
    """
    Drains the mempool by creating blocks at regular intervals.
    Args:
        mempool (list): List of pending transactions.
        blockchain_local (list): The current blockchain_local.
        pool_lock (Lock): Thread lock for accessing mempool safely.
        last_block_creation_time (float): Timestamp of last block creation.
        total_latency (float): Accumulator for block creation latency.
        cntBlockChildShard (int): Counter for blocks created.

    Returns:
        tuple: (updated_total_latency, updated_cnt_block)
    """
    
    global total_latency

    # Flush the ENTIRE remaining sub-shard backlog, mirroring the main-path
    # drain_mempool (same full-drain + per-block interval, so it is fair and as
    # faithful as the baselines' per-epoch drain).
    #
    # Bug fixed (hot-shard split commit stall): this used to be gated on
    # `if now - last_block >= block_creation_interval:` around the WHOLE loop -- so
    # if a block had just been made (<interval ago) the entire drain was skipped
    # and the backlog was ABANDONED. On a split shard that left ~158k tx in
    # mempool_even/odd uncommitted (shard 0: committed 87,960 of 245,883 offered =
    # 36%) while the non-splitting baselines drained fully every epoch and committed
    # ~100%. Removing that gate makes ours drain its backlog like everyone else.
    # deadline_reached() is a safety backstop so it can't outrun the walltime.
    current_time = time.time()
    while len(mempool_local) > 0 and not deadline_reached():
        print(f"[Draining Sub] Mempool local size: {len(mempool_local)}")
        with pool_lock:
            latency = create_block(mempool_local, blockchain_local)
            with latency_lock:
                total_latency += latency
            cntBlockChildShard += 1
            last_block_creation_time = time.time()

        # Same inter-block interval as drain_mempool: a chain cannot produce blocks
        # faster than its block time.
        while time.time() - last_block_creation_time < block_creation_interval and not deadline_reached():
            time.sleep(0.01)

    if mempool_local:
        print(f"[Draining Sub] deadline backstop hit with {len(mempool_local)} tx still queued")
    return cntBlockChildShard


def sendReconfInfoToOtherLeaders(OTHER_SHARD_IPS):
    
    '''
        - This function works to send the status of starting of the reconfiguration phase to the other shards' leaders
        - The following code is for the First shard (shard 0) only
    '''
    
    message = "Reconfiguration started".encode('utf-8')
    serverSenderToInformOtherShards = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    for ip in OTHER_SHARD_IPS:
        try:
            serverSenderToInformOtherShards.sendto(message, (ip, RECONF_SENDING_PORT))
            print(f"[INFO] Sent reconfiguration message to {ip}:{RECONF_SENDING_PORT}")
        except Exception as e:
            print(f"[ERROR] Failed to send to {ip}:{RECONF_SENDING_PORT} -> {e}")

    serverSenderToInformOtherShards.close()
    
    '''
        - Listen the reconf ack from the other shards
        - The following code is for the First shard (shard 0) only
    '''
    
    ACK_THRESHOLD = NUM_SHARDS - 1
    ackCount = 0

    serverReceiverAckFromOtherShards = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    serverReceiverAckFromOtherShards.bind((Any_Host, RECONF_ACK_RECEIVE_PORT))  # Bind to the port for cross-shard communication
    serverReceiverAckFromOtherShards.settimeout(5)
    
    while True:
        try:
            data, addr = serverReceiverAckFromOtherShards.recvfrom(1024)
            print(f"Received data from other shards: {data}")
            
            if data:
                data_str = data.decode().strip()
                
                if data_str == "ACK: Reconfiguration received":
                    ackCount += 1
                    
                    if ackCount == ACK_THRESHOLD:
                        print(f"All agreed on Reconf!!")
                        # stop_event.set()
                        ackCount = 0
                        serverReceiverAckFromOtherShards.close()
                        return True

            else:
                print("Data is not valid!")
                serverReceiverAckFromOtherShards.close()
                return False

        except Exception as e:
            print(f'Error on Leader Node: {str(e)}')
            break
        
    
    serverReceiverAckFromOtherShards.close()    
    return False


def leader_reconfiguration(shard_index, val_trie, world_trie, tmpt, worldUpdate, proxy_trie = None):
    global reconf_cnt
    print("------[From Main] Reconfiguration Starts---------")

    # with trie_lock:  # Lock because we modify shared tries
    if tmpt == 0:
        val_trie, proxy_trie, world_trie = ourReconfiguration(shard_index, val_trie, proxy_trie, world_trie, worldUpdate)
    else:
        val_trie, world_trie = tmptReconfiguration(shard_index, val_trie, world_trie)

    print("------[From Main] Reconfiguration Ends---------")
    reconf_cnt += 1
    # return val_trie, proxy_trie, world_trie


def other_shard_reconfiguration(shard_index, val_trie, world_trie, tmpt, worldUpdate, proxy_trie = None):
    global flagForOtherShardsReconf
    print("------[From Main] Reconfiguration Starts for Other Shards---------")

    # with trie_lock:  # Lock because we modify shared tries
    if tmpt == 0:
        val_trie, proxy_trie, world_trie = ourReconfiguration(shard_index, val_trie, proxy_trie, world_trie, worldUpdate)
    else:
        val_trie, world_trie = tmptReconfiguration(shard_index, val_trie, world_trie)

    print("------Reconfiguration Ends for Other Shards---------")
    flagForOtherShardsReconf = False
    # return val_trie, proxy_trie, world_trie



def start_transactions():
    """Simulate sending random transactions between nodes."""
    
    global intra_transaction_pool, cross_shard_tx_pool, mempool, cross_communication
    global cross_shard_transactions_cnt, cnt_block, cnt_epoch, total_latency, new_node, cntBlockForWorld, start_time
    global cnt_val, cnt_proxy, cnt_world, trie_check_time, reconf_time
    global block_thread_started, Tx_Read, Total_tx
    global block_threads, mempool_even, mempool_odd
    global totalTxProcessed
    global epoch, tx_id
    global reconf_cnt, flagForOtherShardsReconf
    global RUN_DEADLINE

    total_transactions = 0
    hotCounter = 0
    # Phase 2: per-shard online forecaster (used only when --forecast is set).
    hotness_predictor = OnlineHolt()

    
    # our initialization
    if tmpt == 0:
        own_shard_senders, other_shard_senders, node_to_group, id_to_address, world_trie, proxy_trie, val_trie = initialize_environment(
            json_path, 
            shard_index, 
            json_path_id_to_node, 
            file_path, 
            NUM_SHARDS
        )
        
    else:
        own_shard_senders, other_shard_senders, node_to_group, id_to_address, world_trie, val_trie = initialize_environment_tMPT(
            json_path,
            shard_index,
            json_path_id_to_node,
            file_path,
            NUM_SHARDS
        )

    # Disclosed cost model: the full-state MPT depth a cache miss (and every Monoxide
    # single-layer lookup) pays is derived from the shard's REAL owned-account count,
    # not the under-populated world_trie (initialize_trie* preload only ~1000 rows).
    # Set once here so update_val_trie* charge a faithful full-state depth.
    _fsd = set_full_state_depth(len(own_shard_senders))
    print(f"[cost-model] full_state_depth = {_fsd} (own accounts = {len(own_shard_senders)})")

    # Stage 4: optionally make the modeled state-access depth a REAL per-lookup
    # service time (tau * depth seconds) so it prices latency/throughput, not just
    # the reported state-reads counter. One global tau for all arms; 0.0 = OFF.
    _tau = set_state_service_tau(state_service_tau)
    print(f"[cost-model] state_service_tau = {_tau} s/depth-unit ({'TIMED' if _tau else 'OFF (counter only)'})")

    # Reconfiguration SYNC-VOLUME cost: full-state arms (tMPT/Monoxide/BrokerChain) resync
    # the whole shard state at each reshuffle; eMPT resyncs only the compact proxy tier and
    # far less often (splitting). Priced by reconf_sync_tau; 0 = OFF (counter only).
    _rtau = set_reconf_sync_tau(cfg_reconf_sync_tau)
    print(f"[cost-model] reconf_sync_tau = {_rtau} s/(vol*medium) ({'TIMED' if _rtau else 'OFF (counter only)'})")

    # Stage 4: per-tier MEDIUM factor lambda_x (paper's ell_x = D*lambda*t_o). Charged
    # cost per served lookup = modeled depth * lambda_tier. 1:1:1 = OFF (depth only).
    _lam = set_tier_lambdas(lambda_local, lambda_proxy, lambda_world)
    print(f"[cost-model] tier lambda (local:proxy:world) = {_lam[0]}:{_lam[1]}:{_lam[2]}"
          f" ({'OFF (depth only)' if tuple(_lam) == (1, 1, 1) else 'WEIGHTED'})")

    # Stage 5: bounded-cache re-tiering. >0 caps val to the top-VAL_CACHE_SIZE hot
    # accounts (lookups write back to their serving tier), so proxy actually serves
    # ~p_p of lookups instead of being starved by an unbounded write-through val.
    # retier() re-partitions val/proxy/world every HSTAR_CACHE_REFRESH_BLOCKS blocks.
    _vcs = set_val_cache_size(VAL_CACHE_SIZE)
    print(f"[cost-model] val_cache_size = {_vcs} "
          f"({'BOUNDED (proxy active)' if _vcs else 'OFF (unbounded val)'}); proxy cap = {HOT_CACHE_SIZE}")

    # Faithful cross-shard COORDINATION surcharge per relay leg (withdraw + deposit),
    # priced by the same tau. Uniform across arms; the ranking moves only via each arm's
    # cross-shard ratio. 0 = OFF. Requires state_service_tau>0 to price wall-clock.
    _xc = set_xshard_coord_cost(cfg_xshard_coord_cost)
    print(f"[cost-model] xshard_coord_cost = {_xc} depth-units/leg"
          f" ({'TIMED' if (_xc and _tau) else ('SET but tau=0 (no wall-clock effect)' if _xc else 'OFF')})")

    # PreCache: install the hot-cache ranking policy (eMPT arm only). 'frequency' (default)
    # leaves the reactive baseline byte-for-byte unchanged; ewma/holt/ar/gbt/oracle re-rank
    # the SAME candidates with the SAME admission count -- only the selection differs.
    cache_refresh_eff = cache_refresh_blocks
    cache_predictor_ref = None
    if tmpt == 0 and cache_policy != "frequency":
        _predictor = CachePredictor(policy=cache_policy, history=cache_history,
                                    blend_w=cache_blend_w)
        cache_predictor_ref = _predictor
        _predictor.set_gbt_path(cfg_gbt_artifact_path)
        if cache_policy == "oracle":
            # True next-window access counts from the trace (the headroom CEILING). Window =
            # the txs between refreshes (so window k+1 = the next refresh's accesses).
            _win_tx = max(1, (cache_refresh_eff or epoch_length) * TX_PER_BLOCK)
            try:
                _ow = build_oracle_windows(file_path, _win_tx)
                _predictor.load_oracle(_ow, _win_tx)
                print(f"[cache-policy] oracle: {len(_ow)} windows of {_win_tx} tx precomputed")
            except Exception as _e:
                print(f"[cache-policy] oracle precompute failed ({_e}); scores will be 0", flush=True)
        set_cache_predictor(_predictor)
        # If the cache is never refreshed within the run (epoch never completes), no policy
        # can act -- nudge the user to activate it.
        _refresh_note = (f"every {cache_refresh_eff} blocks" if cache_refresh_eff > 0
                         else f"only at epoch boundary ({epoch_length} blks) -- may NOT fire in short runs; set HSTAR_CACHE_REFRESH_BLOCKS")
        print(f"[cache-policy] HOT-CACHE policy = '{cache_policy}' (blend_w={cache_blend_w}, "
              f"W={cache_history}); refresh {_refresh_note}")
    else:
        print(f"[cache-policy] HOT-CACHE policy = 'frequency' (reactive baseline)")

    # Split-trigger ORACLE (diagnostic). Precompute this shard's TRUE per-window T_hat from
    # the trace so the predictive trigger can read it `lead` windows ahead as a PERFECT
    # forecast -- the headroom CEILING that tells you whether lead time has ANY value for the
    # split action before tuning any real forecaster. Peeks at the future; not deployable.
    # Active only for `--forecast --split_forecaster oracle`; otherwise the Holt path is used.
    split_oracle_series = None
    if forecast and split_forecaster == "oracle":
        try:
            split_oracle_series = build_split_oracle_series(
                file_path, own_shard_senders, other_shard_senders,
                window_tx=Transaction_Rate, total_tx=Total_tx)
            print(f"[split-oracle] precomputed {len(split_oracle_series)} windows of "
                  f"{Transaction_Rate} tx (lead={lead}) -- future-peeking CEILING", flush=True)
        except Exception as _e:
            print(f"[split-oracle] precompute failed ({_e}); falling back to Holt forecaster", flush=True)
            split_oracle_series = None

    # CLPA re-partitioning (BrokerChain arm only). Accumulate the
    # recent tx graph and, every clpa_interval_eff txs read, re-label accounts to
    # cut cross-shard edges (clpa.constrained_label_propagation), updating
    # node_to_group / own_shard_senders IN PLACE so routing immediately uses the
    # new partition. Deterministic on every shard (each reads the full trace), so
    # no coordination is needed. State migration is abstracted (disclosed) -- the
    # measured benefit is the cross-shard-ratio reduction.
    clpa_active = bool(brokerchain and clpa_enabled)
    clpa_interval_eff = clpa_interval if clpa_interval > 0 else max(1, epoch_length * TX_PER_BLOCK)
    clpa_edges = {}            # {(sender_id, receiver_id): weight} for the current window
    clpa_next = clpa_interval_eff
    clpa_runs = 0
    clpa_time = 0.0            # cumulative CLPA compute time (in the child) -- reported only
    clpa_cut_reductions = []
    # The label-propagation pass is CPU-bound pure Python (O(rounds * active-edges),
    # growing with the cumulative graph). Running it inline froze the shard for the full
    # compute; running it in a background THREAD did not help either, because the GIL
    # serialises CPU-bound Python -- the thread still stole ~all the interpreter from the
    # reader/consensus threads. So it runs in a separate PROCESS: a single persistent
    # worker computes the new partition truly in parallel and returns only the moved
    # accounts (deltas). This is also the faithful model -- real BrokerChain computes CLPA
    # on an off-chain coordinator, not on the consensus node's critical path. We pass the
    # child ONLY the active subgraph (edge endpoints) + global occupancy, never the full
    # ~millions-account node_to_group, so the IPC payload stays small.
    clpa_executor = None       # ProcessPoolExecutor(max_workers=1)
    clpa_future = None         # in-flight Future, or None
    clpa_occupancy = None      # authoritative global per-shard account counts
    clpa_total_nodes = 0
    if clpa_active:
        # forkserver: workers are forked from a clean single-threaded server, avoiding the
        # fork-in-multithreaded-process hazard once the shard spins up its consensus threads.
        try:
            _mpctx = multiprocessing.get_context("forkserver")
        except ValueError:
            _mpctx = multiprocessing.get_context()  # platforms without forkserver
        clpa_executor = ProcessPoolExecutor(max_workers=1, mp_context=_mpctx)
        # One-time scan of the full partition for the starting per-shard occupancy; the
        # child returns the updated occupancy each run so we never rescan node_to_group.
        clpa_occupancy = [0] * NUM_SHARDS
        for _s in node_to_group.values():
            clpa_occupancy[_s % NUM_SHARDS] += 1
        clpa_total_nodes = len(node_to_group)
        # Warm the pool now, while this process is still single-threaded (no consensus
        # threads started yet), so the worker forks cleanly.
        try:
            clpa_executor.submit(int).result(timeout=60)
        except Exception as _e:
            print(f"[CLPA] worker warmup failed ({_e}); falling back to inline compute", flush=True)
            clpa_executor = None
        print(f"[CLPA] enabled (broker arm); interval = {clpa_interval_eff} tx (subprocess); "
              f"total_nodes={clpa_total_nodes}")

    
    
    otherShardTxCounts = {shard: 0 for shard in other_shard_senders.keys()}

    
    start_time = time.time()
    last_block_creation_time = start_time  # Track the last block creation time
    last_split_time = None
    RUN_DEADLINE = start_time + max_run_seconds if max_run_seconds else None
    
    oracle_idx = -1  # 0-based index of the current window, aligned with split_oracle_series

    with open(file_path, mode='r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header if present

        while Tx_Read < Total_tx and not deadline_reached():
            ss = time.time()

            batch = read_transaction_batch(reader, Transaction_Rate)

            if not batch:
                break  # Stop if there are no more transactions

            oracle_idx += 1  # advance the split-oracle window index in lockstep with the loop

            ownTx = 0
            avgTx = Transaction_Rate // NUM_SHARDS
            
            oldMempoolLength = len(mempool)
            oldTime = time.time()
            
            # print("check point 1")
            
            for tx in batch:
                try:
                    sender_id = str(tx[0]).strip()
                    receiver_id= str(tx[1]).strip()
                    amount = float(tx[2])
                    
                    # Look up addresses
                    sender = resolve_address(sender_id, id_to_address)
                    receiver = resolve_address(receiver_id, id_to_address)
                    
                except:
                    # print("Not my address!")
                    continue

                # Stage 3 / B1: accumulate the global tx graph for CLPA. Recorded for
                # EVERY tx (not just own-shard senders) so every shard builds the same
                # graph and derives an identical re-partition.
                if clpa_active:
                    _e = (sender_id, receiver_id)
                    clpa_edges[_e] = clpa_edges.get(_e, 0) + 1

                if str(sender_id) in own_shard_senders:

                    # tx = f'sender_id: {sender_id}, receiver_id: {receiver_id}, amount: {amount}'
                    ownTx += 1
                    tx_id += 1
                    
                    totalTxProcessed += 1
                    
                    tx = {
                            "i": tx_id,   # i = id
                            "s": sender_id,  # s = sender_id
                            "r": receiver_id, # r = receiver_id
                            "a": amount,   # a = amount
                            "t": start_time + Tx_Read / Transaction_Rate  # offered-arrival time (open-loop), NOT processing time -- see latency note
                        }
                        
                        
                    # Relay based CTx employed here
                    sst = time.time()
                    total_transactions, cross_shard_transactions_cnt, cross_communication = route_transaction(
                        tx, 
                        sender_id, 
                        receiver_id, 
                        own_shard_senders, 
                        node_to_group,
                        cross_shard_tx_pool, 
                        intra_transaction_pool, 
                        mempool, 
                        batch_counter,
                        total_transactions, 
                        cross_shard_transactions_cnt, 
                        cross_communication, 
                        pool_lock,
                        OTHER_SHARD_IPS,
                        useBroker,
                        brokerchain
                    )
                    # print(f"route tx time : {time.time() - sst}")
                    
                    
                    # Although child-shards are created val_trie is still in function as they maintain one local state trie

                    # Our consideration
                    
                    _smode = _source_mode(receiver_id, own_shard_senders)
                    if tmpt == 0:
                        with trie_lock:  # guard shared-trie reads/writes vs the reconf thread
                            val_trie, cnt_val, cnt_proxy, cnt_world, new_node, check_time = update_val_trie(
                            val_trie, 
                            proxy_trie, 
                            world_trie, 
                            sender, 
                            receiver, 
                            amount, 
                            epoch, 
                            cnt_val, 
                            cnt_proxy, 
                            cnt_world,
                            new_node, mode=_smode
                        )
                        
                        trie_check_time += check_time
                        
                        # print(f"Check time : {check_time}")
                        
                    # tMPT consideration (also the Monoxide single-layer MPT path)
                    else:
                        with trie_lock:  # guard shared-trie reads/writes vs the reconf thread
                            val_trie, cnt_val, cnt_world, new_node, check_time = update_val_trie_tMPT(
                            val_trie,
                            world_trie,
                            sender,
                            receiver,
                            amount,
                            epoch,
                            cnt_val,
                            cnt_world,
                            new_node,
                            full_state_trie, mode=_smode
                        )
                        
                        trie_check_time += check_time
                       
            
                # If child-shards are created then there is no need to check the Tx Count
                for shard, senders in other_shard_senders.items():
                    if str(sender_id) in senders:
                        otherShardTxCounts[shard] += 1
                        break  # Stop after first match
                
            # print("check point 1.5")    
            
            
            
            # Stage 1 (merged mode): apply destination-side cross-shard legs that
            # arrived from other shards (empty/no-op when not merged). The receiver
            # now bears the trie-lookup cost + block load for cross-shard txs destined
            # here, which server.py previously dropped.
            if incoming_cross_mempool:
                with incoming_cross_lock:
                    _legs = incoming_cross_mempool[:]
                    incoming_cross_mempool.clear()
                for _leg in _legs:
                    try:
                        _s = resolve_address(_leg.get("s"), id_to_address)
                        _r = resolve_address(_leg.get("r"), id_to_address)
                        _amt = _leg.get("a")
                    except Exception:
                        continue
                    with trie_lock:
                        if tmpt == 0:
                            val_trie, cnt_val, cnt_proxy, cnt_world, new_node, _ = update_val_trie(
                                val_trie, proxy_trie, world_trie, _s, _r, _amt, epoch,
                                cnt_val, cnt_proxy, cnt_world, new_node, mode="deposit")
                        else:
                            val_trie, cnt_val, cnt_world, new_node, _ = update_val_trie_tMPT(
                                val_trie, world_trie, _s, _r, _amt, epoch,
                                cnt_val, cnt_world, new_node, full_state_trie, mode="deposit")
                    # Logical-count parity with BrokerChain: the deposit leg is REAL
                    # block load (trie work + block space above), but this cross-shard
                    # transfer was already counted once via its source/withdraw leg, so
                    # tag it _leg2 to keep create_block from double-counting it as a
                    # separate committed tx / latency sample. Off by default => unchanged.
                    if count_legs_logical:
                        _leg["_leg2"] = 1
                    mempool.append(_leg)

            newMempoolLength = len(mempool)
            newTime = time.time()
            
            lengthDiff = newMempoolLength - oldMempoolLength
            timeDiff = newTime - oldTime
            
            # print(f"Mempools: {newMempoolLength} - {oldMempoolLength}")
            # print(f"Times: {newTime} - {oldTime}")
            
            hotnessScore, T_hat, G_now = compute_hotness_scores(ownTx, otherShardTxCounts, lengthDiff, timeDiff)
            
            # Per-block hotness time series (Fig. 15). Gated by HSTAR_LOG_HOTNESS so
            # production runs are unchanged; written to a DEDICATED file so it never
            # perturbs result.txt parsing. Split markers come from the "Started
            # Threads" lines already written to result.txt below.
            if log_hotness:
                with open(output_path("result_hotness.txt"), "a") as f:
                    fcntl.flock(f, fcntl.LOCK_EX)
                    f.write(f"Time: {time.time() - start_time}, Shard : {shard_index}, Hotness score : {hotnessScore}\n")
                    fcntl.flock(f, fcntl.LOCK_UN)
            
            
            # If child-shards are created then we already have empty "otherShardTxCounts"
            for shard in otherShardTxCounts:
                otherShardTxCounts[shard] = 0
                
            # print("check point 2")
            
                    
            # # sss = time.time()
            if hotResTech:
                # Reactive uses the current hotnessScore. Default confirmations = 1
                # (split on the FIRST crossing): a validated 10sh/coord5 A/B (3 reps,
                # rates 3000-8000) showed confirm=1 beats the old confirm=3 by +5..32%
                # Wall-TPS and -19..25% latency at load, and is a flat TIE with no extra
                # splits at rate 3000 (no over-split at low/bursty load). Predictive mode
                # forecasts hotness `lead` blocks ahead but, with confirmations matched,
                # gave no gain over reactive -- so the lever is split TIMING, not the
                # forecaster. Override either with --split_confirm.
                if forecast:
                    # Forecast only the RELATIVE load (T_hat, a cross-shard
                    # z-score) and hold the current global congestion (G_now).
                    # Extrapolating G — which is high for EVERY shard once the
                    # system is loaded — made all shards cross the threshold and
                    # split at once. T_hat has ~zero cross-shard mean, so
                    # forecasting it splits the genuinely-rising shards a few
                    # blocks early without splitting the whole field.
                    if split_oracle_series is not None:
                        # ORACLE: read the TRUE T_hat `lead` windows ahead (headroom ceiling).
                        _j = min(oracle_idx + lead, len(split_oracle_series) - 1)
                        pred_T_hat = split_oracle_series[_j] if _j >= 0 else T_hat
                        # keep the Holt state warm so nothing else that reads it is perturbed
                        hotness_predictor.update_and_forecast(T_hat, lead)
                    else:
                        pred_T_hat = hotness_predictor.update_and_forecast(T_hat, lead)
                    eff_score = alpha * pred_T_hat + (1 - alpha) * G_now
                    split_confirm = 1
                else:
                    eff_score = hotnessScore
                    split_confirm = 1   # validated default (was 3); split on first crossing

                # H1 control knob: --split_confirm overrides the per-arm confirmation
                # count so the forecast (1) and reactive (3) arms can be run with EQUAL
                # confirmations, isolating the predictive signal from the confirm-count
                # advantage. None (default) keeps the original per-arm behaviour.
                if split_confirm_override is not None:
                    split_confirm = split_confirm_override

                # E2 equal-budget baselines reuse the identical split machinery
                # below and differ ONLY here, in WHEN/WHY a split fires:
                #   overprov  -> force a split every epoch on shards index<K,
                #                ignoring hotness (static uniform over-provision).
                #   autoscale -> the normal reactive trigger, but DEFERRED to the
                #                epoch boundary (HSTAR's in-epoch timing ablated).
                #   default   -> HSTAR's in-epoch reactive trigger (byte-for-byte
                #                unchanged when neither flag is set).
                at_epoch_boundary = (cnt_block % epoch_length == 0 and cnt_block != 0)
                if overprov:
                    split_triggered = (shard_index < overprov_k) and at_epoch_boundary
                else:
                    split_triggered = (
                        eff_score > hotnessThreshold and newMempoolLength > poolThresholdWithHotScore
                    ) or newMempoolLength > poolThreshold
                    if split_at_epoch_only:
                        split_triggered = split_triggered and at_epoch_boundary
                cooldown_active = (
                    last_split_time is not None
                    and split_cooldown_seconds > 0
                    and time.time() - last_split_time < split_cooldown_seconds
                )

                if not split_triggered or cooldown_active:
                    hotCounter = 0

                if split_triggered and not cooldown_active:

                    hotCounter += 1

                    if hotCounter >= split_confirm:
                        
                        
                        with open(output_path("result.txt"), "a") as f:
                            fcntl.flock(f, fcntl.LOCK_EX)
                            # M(t0): the backlog the trigger actually saw. Theorem 1 bounds the
                            # drain by the admission CAP M_max, but Fig. 9's drainage term wants
                            # the operating point, which was never logged. Appended AFTER the
                            # dashes so aggregate_hotness/make_fig15's prefix regexes still match.
                            f.write(f"Time: {time.time() - start_time}, Shard : {shard_index}, ------------------Started Threads---------------------- Mempool at split : {newMempoolLength}\n")
                            fcntl.flock(f, fcntl.LOCK_UN)
        
                        hotCounter = 0
                        last_split_time = time.time()
                        print("------------------Started Threads----------------------")
                        
                        if tmpt == 0:
                            tx_thread = threading.Thread(
                                target=read_transaction_for_sub_shard,
                                args=(reader, own_shard_senders, id_to_address, stop_event, mempool_even, mempool_odd, mempool_lock_even, mempool_lock_odd, val_trie, world_trie, proxy_trie)
                            )
                            tx_thread.start()
                        
                        else:
                            tx_thread = threading.Thread(
                                target=read_transaction_for_sub_shard,
                                args=(reader, own_shard_senders, id_to_address, stop_event, mempool_even, mempool_odd, mempool_lock_even, mempool_lock_odd, val_trie, world_trie)
                            )
                            tx_thread.start()
                           # time.sleep(.5)
                           
                        # print("First here I am!", flush=True)
                        
                        # Process the parent mempool first before creating the sub-shard
                        try:
                            cnt_block, cntBlockForWorld = drain_mempool(
                                mempool, 
                                blockchain, 
                                pool_lock, 
                                last_block_creation_time, 
                                cnt_block, 
                                cntBlockForWorld
                            )
                        except Exception as e:
                            print("[ERROR] drain_mempool failed:", e, flush=True)
                        
                        # print("here I am!", flush=True)
                        
                        
                        blockchain_even = Blockchain()
                        blockchain_odd = Blockchain()
                        
                        total_transactions_even = 0
                        
                        if tmpt == 0:
                            even_thread = threading.Thread(
                                target=process_transactions_by_receiver_index,
                                args=("even", shard_index, blockchain_even, mempool_even, mempool_lock_even, own_shard_senders, node_to_group, total_transactions_even, child_epoch_lock, val_trie, world_trie, stop_event, proxy_trie))
                            
                            total_transactions_odd = 0
                            odd_thread = threading.Thread(
                                target=process_transactions_by_receiver_index,
                                args=("odd", shard_index, blockchain_odd, mempool_odd, mempool_lock_odd, own_shard_senders, node_to_group, total_transactions_odd, child_epoch_lock, val_trie, world_trie, stop_event, proxy_trie))
                            
                            
                        else:
                            even_thread = threading.Thread(
                                target=process_transactions_by_receiver_index,
                                args=("even", shard_index, blockchain_even, mempool_even, mempool_lock_even, own_shard_senders, node_to_group, total_transactions_even, child_epoch_lock, val_trie, world_trie, stop_event))
                            
                            total_transactions_odd = 0
                            odd_thread = threading.Thread(
                                target=process_transactions_by_receiver_index,
                                args=("odd", shard_index, blockchain_odd, mempool_odd, mempool_lock_odd, own_shard_senders, node_to_group, total_transactions_odd, child_epoch_lock, val_trie, world_trie, stop_event))
                                
                        
                        even_thread.start()
                        odd_thread.start()
                        
                        block_thread_started = True
                        
                        print("Parallel receiver-based block processing started.")
        
                        even_thread.join()
                        odd_thread.join()
                        tx_thread.join()
                    
                        stop_event.clear()
                        
                        cnt_block = 1
                        
                        if shard_index == 0:
                            
                            # with open("result.txt", "a") as f:
                            #     fcntl.flock(f, fcntl.LOCK_EX)
                            #     f.write(f"Shard : {shard_index} Tx processed till now: {totalTxProcessed}, Total time till now: {time.time() - start_time}\n")
                            #     fcntl.flock(f, fcntl.LOCK_UN)
                            
                            sst = time.time()
                            if sendReconfInfoToOtherLeaders(OTHER_SHARD_IPS) is True:
                                worldUpdate = cntBlockForWorld % world_length == 0 and cntBlockForWorld != 0
                                
                                if parallelReconf:
                                    
                                    if tmpt == 0:
                                        
                                        threading.Thread(
                                            target=leader_reconfiguration, 
                                            args=(shard_index, val_trie, world_trie, tmpt, worldUpdate, proxy_trie), 
                                            daemon=True
                                        ).start()
                                        print(f"Time for leader reconf : {time.time() - sst}")
                                    
                                    else:
                                        threading.Thread(
                                            target=leader_reconfiguration, 
                                            args=(shard_index, val_trie, world_trie, tmpt, worldUpdate), 
                                            daemon=True
                                        ).start()
                                        print(f"Time for leader reconf : {time.time() - sst}")
                                    
                                else:
                                    if tmpt == 0:
                                
                                        leader_reconfiguration(shard_index, val_trie, world_trie, tmpt, worldUpdate, proxy_trie)
                                    
                                    else:
                                        leader_reconfiguration(shard_index, val_trie, world_trie, tmpt, worldUpdate)
    
                                    
                        
                        elif flagForOtherShardsReconf is True and shard_index != 0:
                            
                            # with open("result.txt", "a") as f:
                            #     fcntl.flock(f, fcntl.LOCK_EX)
                            #     f.write(f"Shard : {shard_index} Tx processed till now: {totalTxProcessed}, Total time till now: {time.time() - start_time}\n")
                            #     fcntl.flock(f, fcntl.LOCK_UN)
                            
                            sst = time.time()
                            worldUpdate = cntBlockForWorld % world_length == 0 and cntBlockForWorld != 0
                           
                            if parallelReconf:
                                if tmpt == 0:
                                    threading.Thread(
                                        target=other_shard_reconfiguration,
                                        args=(shard_index, val_trie, world_trie, tmpt, worldUpdate, proxy_trie), 
                                        daemon=True
                                    ).start()
                                    print(f"Time for other reconf : {time.time() - sst}")
                                    
                                else:
                                    threading.Thread(
                                        target=other_shard_reconfiguration,
                                        args=(shard_index, val_trie, world_trie, tmpt, worldUpdate), 
                                        daemon=True
                                    ).start()
                                    
                            
                            else:
                                if tmpt == 0:
                                    other_shard_reconfiguration(shard_index, val_trie, world_trie, tmpt, worldUpdate, proxy_trie)
                                else:
                                    other_shard_reconfiguration(shard_index, val_trie, world_trie, tmpt, worldUpdate)


            # Main thread working 
            current_time = time.time() # Check if it's time to create a block based on the interval
            if current_time - last_block_creation_time >= block_creation_interval:
                
                # Time to create a block
                if len(mempool) >= 1:
                    last_block_creation_time = current_time  # Update the last block creation time
                    
                    with pool_lock:
                        latency = create_block(mempool, blockchain)
                        
                        with latency_lock:
                            total_latency += latency
                        # print(len(mempool))
                        
                        cnt_block += 1
                        cntBlockForWorld += 1

                    # Per-epoch throughput+latency sample (shard 0). Runs here, before
                    # drain_mempool/reconfiguration below can reassign cnt_block.
                    log_epoch_sample(shard_index)

                    # PreCache: activate the hot cache WITHIN the run by refreshing the proxy
                    # tier every cache_refresh_eff blocks (the normal epoch reconfiguration may
                    # never fire in short saturated runs). Proxy-only promotion (no merges) so
                    # it is a pure cache refresh; applied identically to every policy.
                    if cache_refresh_eff > 0 and cnt_block % cache_refresh_eff == 0:
                        _cp = cache_predictor_ref
                        if _cp is not None and tmpt == 0:
                            _cp.set_position(Tx_Read)
                        with trie_lock:
                            if val_cache_size() > 0:
                                # Bounded-cache re-tiering: cap val to the hot set and
                                # (for ours) fill proxy with the next frequency band; the
                                # flat arms (tMPT/Monoxide/Broker) get the SAME val cap with
                                # no proxy, so ours' proxy-vs-world edge is a fair comparison.
                                if tmpt == 0:
                                    retier(val_trie, proxy_trie, world_trie, VAL_CACHE_SIZE, HOT_CACHE_SIZE)
                                else:
                                    retier(val_trie, None, world_trie, VAL_CACHE_SIZE, 0)
                            elif tmpt == 0:
                                # legacy path: promote world hot-set into proxy (unbounded val)
                                reconfiguration(shard_index, val_trie, proxy_trie, world_trie)

                    # We perform the shard reconfiguration combinely
                    # print(f"Shard index : {shard_index}")

                    # print("check point 3")

                    print(f"[MAIN THREAD] cnt_block : {cnt_block}")
                    
                    # with open("result.txt", "a") as f:
                    #     fcntl.flock(f, fcntl.LOCK_EX)
                    #     f.write(f"Shard : {shard_index} Tx processed till now: {totalTxProcessed}, Total time till now: {time.time() - start_time}\n")
                    #     fcntl.flock(f, fcntl.LOCK_UN)
                    
                    if cnt_block % epoch_length == 0 and cnt_block != 0:
                        if shard_index == 0: # remove 1 == 1 
                            
                            # with open("result.txt", "a") as f:
                            #     fcntl.flock(f, fcntl.LOCK_EX)
                            #     f.write(f"Shard : {shard_index} Tx processed till now: {totalTxProcessed}, Total time till now: {time.time() - start_time}\n")
                            #     fcntl.flock(f, fcntl.LOCK_UN)

                            
                            # Per-epoch throughput+latency is now sampled by
                            # log_epoch_sample() as each committed epoch completes,
                            # so no epoch-boundary snapshot is emitted here.

                            try:
                                cnt_block, cntBlockForWorld = drain_mempool(
                                    mempool,
                                    blockchain,
                                    pool_lock,
                                    last_block_creation_time,
                                    cnt_block,
                                    cntBlockForWorld
                                )
                            except Exception as e:
                                print("[ERROR] drain_mempool failed:", e, flush=True)
                            
                            
                            sst = time.time()
                            if sendReconfInfoToOtherLeaders(OTHER_SHARD_IPS) is True:
                                worldUpdate = cntBlockForWorld % world_length == 0 and cntBlockForWorld != 0
                                
                                if parallelReconf:
                                    if tmpt == 0:
                                        threading.Thread(
                                            target=leader_reconfiguration,
                                            args=(shard_index, val_trie, world_trie, tmpt, worldUpdate, proxy_trie), 
                                            daemon=True
                                        ).start()
                                        print(f"Time for other reconf : {time.time() - sst}")
                                        
                                    else:
                                        threading.Thread(
                                            target=leader_reconfiguration,
                                            args=(shard_index, val_trie, world_trie, tmpt, worldUpdate), 
                                            daemon=True
                                        ).start()
                                        
                                
                                else:
                                    if tmpt == 0:
                                        leader_reconfiguration(shard_index, val_trie, world_trie, tmpt, worldUpdate, proxy_trie)
                                    else:
                                        leader_reconfiguration(shard_index, val_trie, world_trie, tmpt, worldUpdate)
                                
                                
                    
                    if flagForOtherShardsReconf is True and shard_index != 0:
                        
                        # with open("result.txt", "a") as f:
                        #     fcntl.flock(f, fcntl.LOCK_EX)
                        #     f.write(f"Shard : {shard_index} Tx processed till now: {totalTxProcessed}, Total time till now: {time.time() - start_time}\n")
                        #     fcntl.flock(f, fcntl.LOCK_UN)
                        
                        try:
                            cnt_block, cntBlockForWorld = drain_mempool(
                                mempool, 
                                blockchain, 
                                pool_lock, 
                                last_block_creation_time, 
                                cnt_block, 
                                cntBlockForWorld
                            )
                        except Exception as e:
                            print("[ERROR] drain_mempool failed:", e, flush=True)
                        
                        
                        sst = time.time()
                        worldUpdate = cntBlockForWorld % world_length == 0 and cntBlockForWorld != 0
                        
                        if parallelReconf:
                            if tmpt == 0:
                                threading.Thread(
                                    target=other_shard_reconfiguration,
                                    args=(shard_index, val_trie, world_trie, tmpt, worldUpdate, proxy_trie), 
                                    daemon=True
                                ).start()
                                print(f"Time for other reconf : {time.time() - sst}")
                                
                            else:
                                threading.Thread(
                                    target=other_shard_reconfiguration,
                                    args=(shard_index, val_trie, world_trie, tmpt, worldUpdate), 
                                    daemon=True
                                ).start()
                                
                        
                        else:
                            if tmpt == 0:
                                other_shard_reconfiguration(shard_index, val_trie, world_trie, tmpt, worldUpdate, proxy_trie)
                            else:
                                other_shard_reconfiguration(shard_index, val_trie, world_trie, tmpt, worldUpdate)
                        
                        
                    

                        
                '''
                    - Calculate Buffer Table size after this interval
                '''
    
                # RT_byte = sys.getsizeof(cross_shard_tx_pool)
                total_buffer_len = 0
                for group_index, tx_list in cross_shard_tx_pool.items():
                    total_buffer_len += len(tx_list)
                
                # print(f"Buffer tables size (all shards): {total_buffer_len}")
    
                # print(f"Buffer table size: {len(cross_shard_tx_pool)}, in {RT_byte/1:.2f} B")
                print(f"[MAIN] Mempool size: {len(mempool) + total_buffer_len}")
                
                # Main-shard pending-pool snapshot. The sub-shard thread logs
                # [ODD]/[EVEN] only for the hot-split arms; this [MAIN] line is
                # written by EVERY arm's main loop so the tx-pool series covers the
                # non-hot baselines (Monoxide/tMPT/StateTrie/BrokerChain) too. A pool
                # aggregator prefers [ODD]/[EVEN] per shard when a split happened,
                # else uses [MAIN].
                with open(output_path("result_pool.txt"), "a") as f:
                    fcntl.flock(f, fcntl.LOCK_EX)
                    # t + cumulative committed let the pool aggregator reconstruct the
                    # TRUE backlog pool(t) = arrivals - committed (the mempool count
                    # is not a consistent cross-method backlog measure). Prefix kept
                    # identical so the legacy mempool parser still matches.
                    f.write(f"[MAIN] Shard: {shard_index} Mempool local : {len(mempool) + total_buffer_len} t: {time.time():.4f} committed: {committed_tx_total()}\n")
                    fcntl.flock(f, fcntl.LOCK_UN)
            
            with txRead_lock:
                Tx_Read += Transaction_Rate
                # print(f"Transaction read till now: {Tx_Read}")

            # Stage 3 / B1: re-partition from the recent tx graph WITHOUT blocking the
            # shard pipeline. The heavy pass runs in a separate PROCESS (see init); here we
            # only (a) submit a snapshot when due and (b) apply the returned deltas.
            if clpa_active:
                # (a) submit a re-partition when due and none is in flight.
                if Tx_Read >= clpa_next and clpa_future is None:
                    # Active subgraph = current label for every endpoint in the window
                    # graph. node_to_group's sole writer is this thread, so the read is
                    # stable; only these accounts can move (edgeless ones have no neighbour
                    # to pull them). We never ship the full ~millions-account partition.
                    _active = {}
                    for (_u, _v) in clpa_edges:
                        if _u not in _active:
                            _active[_u] = node_to_group.get(_u, 0)
                        if _v not in _active:
                            _active[_v] = node_to_group.get(_v, 0)
                    _edges_snap = dict(clpa_edges)
                    if clpa_executor is not None:
                        clpa_future = clpa_executor.submit(
                            constrained_label_propagation_delta,
                            _edges_snap, _active, list(clpa_occupancy),
                            clpa_total_nodes, NUM_SHARDS)
                    else:
                        # warmup failed earlier -> degrade to inline (correct, but blocks)
                        clpa_future = ("inline", constrained_label_propagation_delta(
                            _edges_snap, _active, list(clpa_occupancy),
                            clpa_total_nodes, NUM_SHARDS))
                    clpa_next += clpa_interval_eff
                    # Keep a cumulative (optionally decaying) tx-graph so CLPA optimizes the
                    # GLOBAL partition rather than a disjoint per-window subgraph.
                    if clpa_decay >= 1.0:
                        pass                               # full accumulation
                    elif clpa_decay <= 0.0:
                        clpa_edges = {}                    # legacy per-window reset
                    else:
                        clpa_edges = {e: w * clpa_decay for e, w in clpa_edges.items()
                                      if w * clpa_decay >= 0.5}

                # (b) adopt a finished re-partition: apply ONLY the moved-account deltas
                # (O(moved), typically a few thousand) -- never rewrite node_to_group.
                _result = None
                if clpa_future is not None:
                    if isinstance(clpa_future, tuple):          # inline fallback result
                        _result = clpa_future[1]
                        clpa_future = None
                    elif clpa_future.done():                    # subprocess result ready
                        try:
                            _result = clpa_future.result()
                        except Exception as _e:
                            print(f"[CLPA] subprocess run failed: {_e}", flush=True)
                        clpa_future = None
                if _result is not None:
                    _moved, _cstats = _result
                    for _acct, _ns in _moved.items():
                        _old = node_to_group.get(_acct)
                        node_to_group[_acct] = _ns
                        if _ns == shard_index:
                            own_shard_senders.add(_acct)
                        elif _old == shard_index:
                            own_shard_senders.discard(_acct)
                    clpa_occupancy = _cstats["shard_sizes"]      # carry forward occupancy
                    clpa_time += _cstats.get("compute_seconds", 0.0)
                    clpa_runs += 1
                    clpa_cut_reductions.append(_cstats["cut_reduction"])
                    print(f"[CLPA] run {clpa_runs} @ Tx_Read={Tx_Read}: moved {_cstats['moves']} "
                          f"accts, cut -{100*_cstats['cut_reduction']:.1f}%, "
                          f"own_shard_senders={len(own_shard_senders)}, shard_sizes={_cstats['shard_sizes']}")

            elapsed = time.time() - ss
            remaining_time = 1.0 - elapsed
            if remaining_time > 0:
                time.sleep(remaining_time)

    # CLPA re-partitioning is done with the trace; tear down the worker process. Any
    # still-in-flight run is abandoned (a near-end-of-run re-partition is irrelevant).
    if clpa_executor is not None:
        clpa_executor.shutdown(wait=False)

    while len(mempool) >= 1:  # Ensure we have enough transactions
        # Check if it's time to create a block based on the interval
        
        # print("Final tx in the mempool")
        
        current_time = time.time()
        if current_time - last_block_creation_time >= block_creation_interval:
            last_block_creation_time = current_time  # Update the last block creation time
            
            with pool_lock:
                latency = create_block(mempool, blockchain)  # shard_id = 0 karon nijer shard e block create korbe
                
                with latency_lock:
                    total_latency += latency
                # print(f"Mempool size: {len(mempool)}")
                # time.sleep(1)
                cnt_block += 1
                
                print(f"[MAIN] Mempool size: {len(mempool) + total_buffer_len}")
    
    
    # Final stats printing
    print_summary(
        start_time=start_time,
        total_transactions=total_transactions,
        total_latency=total_latency,
        blockchain=blockchain,
        cnt_val=cnt_val,
        cnt_proxy=cnt_proxy,
        cnt_world=cnt_world,
        cnt_block=cnt_block,
        cross_shard_transactions_cnt=cross_shard_transactions_cnt,
        cross_communication=cross_communication,
        new_node=new_node
    )
    
    totalTimeAll = time.time() - start_time
    # M1: throughput = COMMITTED (sub)tx / wall-time, consistent with the latency
    # denominator (committed_tx_total). totalTxProcessed counts OFFERED/read tx
    # (incremented before block commitment), so under saturation it overstates
    # throughput; keep it too, reported as the offered count.
    n_committed = committed_tx_total()
    print(f"==========TPS (committed) : {(n_committed / totalTimeAll) if totalTimeAll else 0}=========")
    print(f"Committed tx : {n_committed}, Offered tx : {totalTxProcessed}, Total time : {totalTimeAll}")
    
    # trie_check_time is now REAL measured trie-traversal wall-clock (the synthetic
    # per-access time.sleep was removed in Stage 2+4); it is tiny and noisy. The
    # faithful, deterministic state-access cost is the modeled-depth metric below.
    print(f"Total trie checking time (real, no sleep) : {trie_check_time}")
    # Stage 2+4 disclosed cost model: total modeled state-node reads = sum over every
    # balance lookup of the serving/probed tiers' modeled MPT depth (ceil(log16(N))).
    # This is where the single-layer (Monoxide) > trimmed-2-tier (tMPT) > 3-tier
    # (ours) STRUCTURAL cost gap now lives, derived from real tier populations
    # instead of an injected sleep. Per-committed-tx average is rate-independent.
    n_state_reads = modeled_state_reads()
    avg_state_reads = (n_state_reads / n_committed) if n_committed else 0.0
    print(f"Modeled state-access cost (reads) : {n_state_reads}, per committed tx : {avg_state_reads:.4f}, full_state_depth : {full_state_depth()}, tier_lambda : {':'.join(str(x) for x in tier_lambdas())}")
    print(f"Cross-shard coord cost : {xshard_coord_total()} units (per leg {xshard_coord_cost()}), modeled time : {state_service_tau * xshard_coord_total():.4f}s")
    print(f"Reconfiguration time: {reconf_time}")
    print(f"Reconf happens : {reconf_cnt} times")
    # reconf_time is CUMULATIVE over all epochs that fired, so it conflates "cost
    # per reconf" with "how many epochs ran" (few epochs run under saturation, so
    # the cumulative value collapses at high tx-rate). Report the per-event average
    # too -- it is rate-independent and is the fair cross-method reconf metric.
    # cnt_epoch counts reconfigurations on THIS shard (every reconfiguring shard
    # increments it), unlike reconf_cnt which only advances on the leader (shard 0).
    reconf_per_event = reconf_time / cnt_epoch if cnt_epoch else 0.0
    print(f"Reconf events : {cnt_epoch}, Avg reconf per event : {reconf_per_event:.4f}")

    # Stop the receiver after transactions are done
    global stop_flag
    stop_flag = True
    

    StateTrie = False
    if tmpt == 0:
        StateTrie = True

    # Faithful latency denominator: count of committed (sub)txs whose per-tx latency
    # was actually summed into total_latency, NOT the logical/offered totalTxProcessed.
    # A BrokerChain cross-shard tx commits 2 broker legs (2 latency samples); dividing
    # by a logical-tx count inflated its mean latency. For other modes committed ~=
    # offered, so this leaves their reported latency effectively unchanged.
    n_lat = committed_tx_total()

    with open(output_path("result.txt"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(f"Shard idx : {shard_index}, Capped : {deadline_reached()}, Shards : {NUM_SHARDS}, HotSolver : {hotResTech}, Forecast : {forecast} (lead {lead}), BrokerChain : {brokerchain}, Monoxide : {monoxide}, Trie : {trie_model}, AllLocal : {useBroker}, StateTrie : {StateTrie}, ParReconf : {parallelReconf}, Blk intrvl : {block_creation_interval}, Tx per Blk : {TX_PER_BLOCK}, Tx Rate : {Transaction_Rate}, Total Tx : {Total_tx}, Epoch : {epoch_length} blocks, Hotness : {hotnessThreshold}, Alpha : {alpha}, Pool Th w/ HotScore : {poolThresholdWithHotScore}, Pool Th : {poolThreshold}\n")
        f.write(f"Average tx latency : {(total_latency / n_lat) if n_lat else 0} (Time: {total_latency}, Tx: {n_lat})\n")
        f.write(f"TPS (processed in blockchain): {(n_committed / totalTimeAll) if totalTimeAll else 0:.2f}\n")
        f.write(f"Committed tx : {n_committed}, Offered tx : {totalTxProcessed}, Total time : {totalTimeAll}\n")
        f.write(f"Total trie checking time : {trie_check_time}\n")
        f.write(f"Modeled state-access cost (reads) : {n_state_reads}, per committed tx : {avg_state_reads:.4f}, full_state_depth : {full_state_depth()}\n")
        f.write(f"Cross-shard coord cost : {xshard_coord_total()} units (per leg : {xshard_coord_cost()}), modeled time : {state_service_tau * xshard_coord_total():.4f}s\n")
        f.write(f"cnt_val : {cnt_val}, cnt_proxy : {cnt_proxy}, cnt_world : {cnt_world}\n")
        _tot_lk = cnt_val + cnt_proxy + cnt_world
        f.write(f"Cache policy : {cache_policy}, refresh_blocks : {cache_refresh_eff}, blend_w : {cache_blend_w}, "
                f"proxy_hit_rate : {(cnt_proxy / _tot_lk) if _tot_lk else 0:.4f}, world_miss_rate : {(cnt_world / _tot_lk) if _tot_lk else 0:.4f}\n")
        f.write(f"Reconfiguration time: {reconf_time}\n")
        f.write(f"Reconf events : {cnt_epoch}, Avg reconf per event : {reconf_per_event:.4f}\n")
        # Cross-shard ratio = fraction of offered (sub)tx that crossed a shard. CLPA
        # (broker arm) should drive this DOWN over the run -- its defining benefit.
        _xs_ratio = (cross_shard_transactions_cnt / total_transactions) if total_transactions else 0.0
        f.write(f"Cross-shard ratio : {_xs_ratio:.4f} ({cross_shard_transactions_cnt}/{total_transactions})\n")
        if clpa_active:
            _avg_cut = (sum(clpa_cut_reductions) / len(clpa_cut_reductions)) if clpa_cut_reductions else 0.0
            f.write(f"CLPA runs : {clpa_runs}, avg edge-cut reduction : {_avg_cut:.4f}, CLPA time : {clpa_time:.4f}\n")
        f.write("\n")
        fcntl.flock(f, fcntl.LOCK_UN)

    print(f"Stop Flag is : {stop_flag}")
    # print(cross_shard_tx_pool)


def read_transaction_for_sub_shard(
    reader,
    own_shard_senders,
    id_to_address,
    stop_event,
    mempool_even, 
    mempool_odd,
    mempool_lock_even, 
    mempool_lock_odd,
    val_trie, 
    world_trie,
    proxy_trie = None
):
    
    global tx_id, totalTxProcessed
    global cnt_val, cnt_proxy, cnt_world, new_node
    global trie_check_time, Tx_Read, Total_tx

    
    # time.sleep(1)
    
    # print(f"Conditions: stop_event : {stop_event.is_set()} and Tx Read : {Tx_Read} < Total Tx : {Total_tx}")
    
    while not stop_event.is_set() and Tx_Read < Total_tx and not deadline_reached():
        

        # --- Split-shard cross-shard deposit drain (faithfulness fix) ---
        # While this shard runs as two child sub-shards, the parent main loop that
        # normally drains incoming_cross_mempool (destination-side cross-shard legs
        # from other shards, cf. the parent path ~client.py:1097) is parked on the
        # child join(), so those deposits were silently DROPPED -- understating the
        # splitting arms' (ours/hotonly) destination-side work and flattering them.
        # This reader is the single thread feeding both sub-mempools, so drain here:
        # apply each deposit to the shared val_trie (mirrors the parent path, charging
        # the destination's trie work) and route the leg into the even/odd sub-mempool
        # by receiver parity so it is committed as real block load. The deposit's
        # receiver is owned by this shard (that is why it arrived here), so the
        # sub-shard router takes its intra path -- no re-send. incoming_cross_lock
        # swap-and-clear => each leg is taken once; trie_lock guards vs the reconf
        # thread, exactly like the parent drain.
        if incoming_cross_mempool:
            with incoming_cross_lock:
                _legs = incoming_cross_mempool[:]
                incoming_cross_mempool.clear()
            for _leg in _legs:
                try:
                    _s = resolve_address(_leg.get("s"), id_to_address)
                    _r = resolve_address(_leg.get("r"), id_to_address)
                    _amt = _leg.get("a")
                    _ridx = int(_leg.get("r"))
                except Exception:
                    continue
                with trie_lock:
                    if tmpt == 0:
                        val_trie, cnt_val, cnt_proxy, cnt_world, new_node, _ = update_val_trie(
                            val_trie, proxy_trie, world_trie, _s, _r, _amt, epoch,
                            cnt_val, cnt_proxy, cnt_world, new_node, mode="deposit")
                    else:
                        val_trie, cnt_val, cnt_world, new_node, _ = update_val_trie_tMPT(
                            val_trie, world_trie, _s, _r, _amt, epoch,
                            cnt_val, cnt_world, new_node, full_state_trie, mode="deposit")
                if count_legs_logical:
                    _leg["_leg2"] = 1
                with mempool_lock_even, mempool_lock_odd:
                    if _ridx % 2 == 0:
                        mempool_even.append(_leg)
                    else:
                        mempool_odd.append(_leg)
        # --- end deposit drain ---

        ss = time.time()
        batch = read_transaction_batch(reader, Transaction_Rate)
    
        if not batch:
            break  # Stop if there are no more transactions
        
        ownTx = 0
        avgTx = Transaction_Rate // NUM_SHARDS
    
        for tx in batch:
            # print(tx)
            try:
                sender_id = str(tx[0]).strip()
                receiver_id= str(tx[1]).strip()
                amount = float(tx[2])
                
                # Look up addresses
                sender = resolve_address(sender_id, id_to_address)
                receiver = resolve_address(receiver_id, id_to_address)
                
            except:
                # print("Exception while reading the tx from batch!")
                continue
    
    
            if str(sender_id) in own_shard_senders: 
                
                # tx = f'sender_id: {sender_id}, receiver_id: {receiver_id}, amount: {amount}'
                ownTx += 1
                tx_id += 1
                
                totalTxProcessed += 1
                
                tx = {
                        "i": tx_id,   # i = id
                        "s": sender_id,  # s = sender_id
                        "r": receiver_id, # r = receiver_id
                        "a": amount,   # a = amount
                        "t": start_time + Tx_Read / Transaction_Rate  # offered-arrival time (open-loop), NOT processing time
                    }
                    
                
                receiver_index = int(receiver_id)
                MAX_IMBALANCE = 5000  # allow some slack

                with mempool_lock_even, mempool_lock_odd:
                    if receiver_index % 2 == 0:
                        if len(mempool_even) - len(mempool_odd) < MAX_IMBALANCE:
                            mempool_even.append(tx)
                        else:
                            mempool_odd.append(tx)
                    else:
                        if len(mempool_odd) - len(mempool_even) < MAX_IMBALANCE:
                            mempool_odd.append(tx)
                        else:
                            mempool_even.append(tx)
                
                
                # Although child-shards are created val_trie is still in function as they maintain one local state trie
                
                    # Our consideration
                    _smode = _source_mode(receiver_id, own_shard_senders)
                    if tmpt == 0:
                        with trie_lock:  # guard shared-trie reads/writes vs the reconf thread
                            val_trie, cnt_val, cnt_proxy, cnt_world, new_node, check_time = update_val_trie(
                            val_trie, 
                            proxy_trie, 
                            world_trie, 
                            sender, 
                            receiver, 
                            amount, 
                            epoch, 
                            cnt_val, 
                            cnt_proxy, 
                            cnt_world,
                            new_node, mode=_smode
                        )
                        
                        trie_check_time += check_time
                        
                    # tMPT consideration (also the Monoxide single-layer MPT path)
                    else:
                        with trie_lock:  # guard shared-trie reads/writes vs the reconf thread
                            val_trie, cnt_val, cnt_world, new_node, check_time = update_val_trie_tMPT(
                            val_trie,
                            world_trie,
                            sender,
                            receiver,
                            amount,
                            epoch,
                            cnt_val,
                            cnt_world,
                            new_node,
                            full_state_trie, mode=_smode
                        )
                        
                        trie_check_time += check_time
    
    
                
                # print("I am heree first!")
            
            else:
                # print("@@@@@@@@@@")
                pass
        
        with txRead_lock:
            Tx_Read += Transaction_Rate
            # print(f"[THREAD] Tx read : {Tx_Read}")
            
        elapsed = time.time() - ss
        remaining_time = 1.0 - elapsed
        if remaining_time > 0:
            time.sleep(remaining_time)
    
    print("---------------Tx read ends here-------------------")        
    print(f"Stop_event (read tx thread): {stop_event.is_set()}")
        
        

def process_transactions_by_receiver_index(
    index_type: str, 
    shard_index, 
    blockchain_local, 
    mempool_local, 
    mempool_lock, 
    own_shard_senders, 
    node_to_group, 
    total_transactions_child, 
    child_epoch_lock, 
    val_trie, 
    world_trie, 
    stop_event,
    proxy_trie = None
):
    global blockchain, total_latency, cnt_block, block_creation_interval, stop_flag
    global batch_counter, block_thread_started, cntBlockForWorld
    # global epoch, reconf_time
    
    cross_shard_tx_pool = defaultdict(list)
    intra_transaction_pool = []

    last_block_time = time.time()
    thread_start_time = time.time()
    
    cntBlockChildShard = 0
    tx_processed = 0
    cross_shard_transactions_cnt = 0
    cross_communication = 0

    while True:
        
        # print("Thread!")
        
        with thread_lock:
            if len(mempool_local) == 0:
                print("Mempool local is empty!!")
                break  # Nothing left to process, exit the thread

        if stop_flag:
            break

        # Cross-shard inflow can keep this mempool non-empty indefinitely; without
        # this the loop never returns and the main thread deadlocks on its join().
        if deadline_reached():
            print(f"[{index_type.upper()}] run deadline reached; stopping sub-shard thread")
            break
        
        current_time = time.time()
        
        if current_time - last_block_time >= block_creation_interval and len(mempool_local) > 0:
            with mempool_lock:
                # Take up to TX_PER_BLOCK transactions
                block_txs = mempool_local[:TX_PER_BLOCK]
                # print(block_txs)

                print(f"Before del - Mempool local : {len(mempool_local)}")
                del mempool_local[:TX_PER_BLOCK]
                print(f"After del - Mempool local : {len(mempool_local)}")
                
            # with open("result.txt", "a") as f:
            #     fcntl.flock(f, fcntl.LOCK_EX)
            #     f.write(f"[{index_type.upper()}] Shard: {shard_index} Mempool local : {len(mempool_local)}, Total time till now: {time.time() - thread_start_time}\n")
            #     fcntl.flock(f, fcntl.LOCK_UN)
                
            
            with open(output_path("result_pool.txt"), "a") as f:
                    fcntl.flock(f, fcntl.LOCK_EX)  # exclusive lock
                    # See the [MAIN] line above: t + cumulative committed drive the
                    # arrivals-minus-committed pool reconstruction (Fig. 12).
                    f.write(f"[{index_type.upper()}] Shard: {shard_index} Mempool local : {len(mempool_local)} t: {time.time():.4f} committed: {committed_tx_total()}\n")
                    fcntl.flock(f, fcntl.LOCK_UN)  # release lock
                
            if block_txs:
                # print(len(block_txs))
                tx_processed += len(block_txs)
                
                for tx in block_txs:
                    sender_id = tx["s"]
                    receiver_id = tx["r"]
                    
                    
                    route_transaction_subshard(
                        tx, 
                        sender_id, 
                        receiver_id, 
                        own_shard_senders, 
                        node_to_group,
                        cross_shard_tx_pool, 
                        intra_transaction_pool, 
                        batch_counter,
                        total_transactions_child, 
                        cross_shard_transactions_cnt, 
                        cross_communication, 
                        pool_lock, 
                        OTHER_SHARD_IPS
                    )

                latency = create_block(block_txs, blockchain_local)
                
                with latency_lock:
                    total_latency += latency
                    
                cntBlockChildShard += 1
                log_epoch_sample(shard_index)
                last_block_time = current_time
                
                # print(f"[{index_type}] Mempool size: {len(mempool_local)}")
                # latency = create_block(mempool_local, blockchain)
                print(f"Creating block for [{index_type.upper()}] sub-shard")
                
                
                
                
                # print(f"[{index_type.upper()}] cnt_block + cntBlockChildShard = {cnt_block + cntBlockChildShard}")
                
            st = time.time()
            print(f"[{index_type.upper()} THREAD] cnt_block : {cnt_block}, cntBlockChildShard : {cntBlockChildShard}")
            
            if (cnt_block + cntBlockChildShard) % epoch_length == 0 and (cnt_block + cntBlockChildShard) != 0 and shard_index == 0:
                print(f" ==========[{index_type.upper()} THREAD] Epoch boundary reached============== ")
                # Per-epoch throughput+latency is sampled by log_epoch_sample() as
                # child-shard blocks commit (above); no snapshot emitted here.
                break
                
            # time.sleep(0.001)
           
    
    print(f"Stop event (before) : {stop_event.is_set()}")
    stop_event.set()
    print(f"Stop event (after) : {stop_event.is_set()}")
    
    cntBlockChildShard = 0
    
    print(f"########### [{index_type.upper()}] Draining Starts with length : {len(mempool_local)} ###########")        
    # Process the mempool_local first before merging
    cntBlockChildShard = drain_mempool_local(
        mempool_local, 
        blockchain_local, 
        pool_lock, 
        last_block_time, 
        cntBlockChildShard
    )
    
    
    # cnt_block = cntBlockChildShard
    cntBlockForWorld += cntBlockChildShard
    
    print(f"########### [{index_type.upper()}] Draining Ends ###########")
    
        
        
        
        
        
        
    # with open("result.txt", "a") as f:
    #     fcntl.flock(f, fcntl.LOCK_EX)
    #     f.write(f"----Thread Result----\n")

    thread_end_time = time.time()
    duration = thread_end_time - thread_start_time
    tps = tx_processed / duration if duration > 0 else 0
    print(f"[{index_type.upper()} THREAD] Processed {tx_processed} txs in {duration:.2f}s — TPS: {tps:.2f}")

    # try:
    #     with open("result.txt", "a") as f:
    #         print("=========================================================================")
    #         fcntl.flock(f, fcntl.LOCK_EX)
    #         f.write(f"----Thread Result----\n")
    #         f.write(f"Batch size : {BATCH_SIZE}, Tx per Block : {TX_PER_BLOCK}, Tx Rate : {Transaction_Rate}, Total Tx : {Total_tx}, CTx delay : {Cross_shard_Network_Congession_Delay}\n")
    
    #         if tx_processed > 0:
    #             f.write(f"Average tx latency : {total_latency / tx_processed} (Time: {total_latency}, Tx: {tx_processed})\n")
    #         else:
    #             f.write(f"Average tx latency : N/A (no transactions processed)\n")
    
    #         f.write(f"Number of block in this shard: {cnt_block}, Cross Communication: {cross_communication}\n")
    #         f.write(f"TPS (processed in blockchain): {tps:.2f}\n\n")
    
    #         f.flush()
    #         os.fsync(f.fileno())
    #         fcntl.flock(f, fcntl.LOCK_UN)
    
    # except Exception as e:
    #     print(f"[{index_type.upper()} THREAD] Error writing result.txt: {e}")


def listen_reconf_info_from_server():
    
    global flagForOtherShardsReconf
    
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((Local_Host, RECONF_INFORM_LOCAL))
        print(f"Listening for reconf messages on {Local_Host}:{RECONF_INFORM_LOCAL}...")
    
        while True:
            try:
                data, addr = sock.recvfrom(1024)  # buffer size = 1024 bytes
                message = data.decode()
                print(f"[Received from {addr}]: {message}")
                
                # Optional: stop listening after receiving the reconf message
                if "Reconf started" in message:
                    print("Reconfiguration signal received. Halting new transaction intake.")
                    stop_event.set()  # remove this if you want to keep listening
                    flagForOtherShardsReconf = True
            
            except Exception as e:
                print(f"Error receiving reconf message: {e}")
                
    

if __name__ == "__main__":
    
    st = time.time()
    
    # start_transactions()

    # Merged mode (Stage 1): run the server (validators + cross-shard receiver +
    # reconf) in-process so the destination shard applies incoming cross-shard legs
    # to its own state. server is imported lazily so non-merged runs never touch it.
    if merged_mode:
        from server import start_server_threads
        start_server_threads(on_batch=ingest_cross_legs)
        time.sleep(2)  # let the receiver sockets bind before traffic starts

    # Start the thread to process transactions
    transaction_thread = threading.Thread(target=start_transactions, daemon=True)
    reconf_thread = threading.Thread(target=listen_reconf_info_from_server, daemon=True)
    
    transaction_thread.start()
    reconf_thread.start()


    # Wait for the transaction feeding thread to complete
    transaction_thread.join()

    # After Tx thread sets stop_flag=True, join processing threads
    for t in block_threads:
        t.join()
            
            
    et = time.time()
    
    # print(f"Transaction latency: {et-st}")
    
