# mytrie/reconf.py
import heapq
import random
from concurrent.futures import ThreadPoolExecutor

from config import VALIDATORS, HOT_CACHE_SIZE

from .leaf_node import LeafNode
from .branch_node import BranchNode
from .trie import Trie
from .utils import merge_tries



def collect_leaves_by_value(node, path="", validators=None):
    if validators is None:
        validators = []

    if isinstance(node, BranchNode):
        for i in range(16):
            if node.flags[i]:
                child = node.branches[i]
                collect_leaves_by_value(child, path + f"{i:x}", validators)

    elif isinstance(node, LeafNode):
        if node.value > 0:  # Only consider validators with positive stake
            validators.append((path, node.value))  # (key, stake)

    return validators


def select_validators_by_value(trie):
    validators = collect_leaves_by_value(trie.root)

    if not validators:
        raise ValueError("No valid validators with value > 0")

    selected = []
    used_keys = set()

    for _ in range(min(VALIDATORS, len(validators))):
        total_value = sum(v for k, v in validators if k not in used_keys)
        r = random.uniform(0, total_value)
        cumulative = 0
        for k, v in validators:
            if k in used_keys:
                continue
            cumulative += v
            if r <= cumulative:
                selected.append((k, v))
                used_keys.add(k)
                break

    return selected


    
'''
    - Our consideration
    - Hot-account cache refresh. Each epoch, promote the globally-hottest
      accounts (by access frequency, already tracked on every leaf) from the
      world trie into the proxy trie. get_balance (mytrie/utils.py) checks
      proxy_trie BEFORE world_trie, so a cross-shard hot-receiver lookup then
      resolves at proxy and avoids the world fallthrough + its 1ms penalty --
      which is what drives the world-lookup straggler that caps makespan.

      The previous version was a no-op: it ran a validator selection whose
      result was discarded and copied proxy into a throwaway trie, leaving
      proxy_trie empty (~0.16% hit rate) while still costing reconfiguration
      time. See select_validators_by_value above (still used by the tMPT path).
'''

def collect_leaves_by_frequency(node, path="", out=None):
    """Collect (key_hex, value, frequency, epoch) for every leaf in a trie.

    `path` is rebuilt from the nibbles, so it is the full hex key usable
    directly with Trie.insert / Trie.get.
    """
    if out is None:
        out = []

    if isinstance(node, BranchNode):
        for i in range(16):
            if node.flags[i]:
                collect_leaves_by_frequency(node.branches[i], path + f"{i:x}", out)
    elif isinstance(node, LeafNode):
        out.append((path, node.value, node.frequency, node.epoch))

    return out


# PreCache: optional learned/forecast ranking policy for the hot-cache. None or a
# 'frequency'-policy predictor => the original behaviour (rank by frequency), byte-for-byte.
# Set once at startup by client.py via set_cache_predictor(). See cache_predictor.py.
_CACHE_PREDICTOR = None


def set_cache_predictor(predictor):
    global _CACHE_PREDICTOR
    _CACHE_PREDICTOR = predictor


def cache_predictor():
    return _CACHE_PREDICTOR


def reconfiguration(shard_id, val_trie, proxy_trie, world_trie, top_n=HOT_CACHE_SIZE):
    """Promote the top-`top_n` hottest world-trie accounts into proxy_trie.

    Ranking key = cumulative frequency by default ("what was hot stays hot"). When a
    non-'frequency' cache predictor is installed (--cache-policy), the SAME candidate set
    and SAME top_n are re-ranked by the predictor's score (ewma/holt/ar/gbt/oracle).
    Accounts are always inserted with their REAL tracked frequency, so proxy
    insertion/pruning stickiness is identical across policies -- only the chosen top-N
    differs (no capacity/stickiness confound).
    """
    if top_n <= 0:
        return proxy_trie  # disabled -> empty-proxy baseline

    leaves = collect_leaves_by_frequency(world_trie.root)
    if not leaves:
        return proxy_trie

    pred = _CACHE_PREDICTOR
    if pred is None or getattr(pred, "policy", "frequency") == "frequency":
        hottest = heapq.nlargest(top_n, leaves, key=lambda leaf: leaf[2])  # [2] = frequency
    else:
        hottest = pred.rank(leaves, top_n)   # (key, value, frequency, epoch) re-ranked by policy

    for key, value, frequency, epoch in hottest:
        proxy_trie.insert(key, value, frequency, epoch)

    return proxy_trie


def invalidate_local(val_trie, frac):
    """Reshuffle the validator set: invalidate `frac` of the local (val) tier.

    At reconfiguration validators are reassigned to different shards (Sec. III-A/III-C).
    A validator now serving this shard did not process its previous epoch, so it does
    NOT hold the outgoing validators' local tier -- that state must be re-fetched from
    the tier below. This is the ONLY place the two arms' recovery paths differ, and it
    is the mechanism Sec. III-C claims:

        tMPT : no intermediate tier -> re-fetch from WORLD  (full_state_depth * l_w)
        eMPT : re-fetch from the compact PROXY tier         (proxy_depth      * l_p)

    Callers do the merge into the recovery tier FIRST (merge_tries(proxy|world, val)),
    then call this -- so nothing is lost, it just becomes more expensive to reach.

    frac=1.0 : full reshuffle, local dropped entirely (the faithful default).
    frac=0.0 : no reshuffle -> legacy behaviour (caller keeps its epoch prune instead).
    0<frac<1 : partial reshuffle -- the surviving validators retain the HOTTEST
               (1-frac) of the local tier by tracked frequency.

    Mutates val_trie in place (see Trie.clear)."""
    if frac <= 0:
        return val_trie
    if frac >= 1.0:
        val_trie.clear()
        return val_trie

    leaves = collect_leaves_by_frequency(val_trie.root)
    keep = int(len(leaves) * (1.0 - frac))
    hottest = heapq.nlargest(keep, leaves, key=lambda leaf: leaf[2]) if keep else []
    val_trie.clear()
    for key, value, frequency, epoch in hottest:
        val_trie.insert(key, value, frequency, epoch)
    val_trie.refresh_modeled_depth()
    return val_trie


def retier(val_trie, proxy_trie, world_trie, cv, cp):
    """Bounded-cache global re-tiering (eMPT 'ours' arm).

    Rank EVERY account resident across the three tiers by cumulative frequency
    (or the installed --cache-policy predictor) and place each in EXACTLY ONE tier:
        top `cv`   -> val   (hot local)
        next `cp`  -> proxy (warm cache)
        the rest   -> world (cold full state)
    Combined with serving-tier write-back in update_val_trie (an account is updated
    in the tier that served it, NOT unconditionally promoted to val), this makes a
    val miss cascade to proxy before world -- reproducing the 3-tier hit
    distribution the cost model assumes (p_l/p_p/p_w). Balances are preserved: each
    account is kept once with its real tracked frequency and only moves DOWN a tier.

    cv<=0 -> no-op (unbounded-val baseline). cp<=0 -> val+world only (bound-val
    baseline, e.g. a fair tMPT). Call under trie_lock (mutates all three tries)."""
    if cv <= 0:
        return

    leaves = (collect_leaves_by_frequency(val_trie.root)
              + collect_leaves_by_frequency(world_trie.root))
    if proxy_trie is not None:
        leaves += collect_leaves_by_frequency(proxy_trie.root)
    if not leaves:
        return

    # One entry per account (tiers are disjoint between re-tiers, but dedup
    # defensively, keeping the highest tracked frequency).
    best = {}
    for key, value, frequency, epoch in leaves:
        cur = best.get(key)
        if cur is None or frequency > cur[1]:
            best[key] = (value, frequency, epoch)
    ranked = [(k, v, f, e) for k, (v, f, e) in best.items()]

    pred = _CACHE_PREDICTOR
    if pred is None or getattr(pred, "policy", "frequency") == "frequency":
        ranked.sort(key=lambda leaf: leaf[2], reverse=True)   # frequency desc
    else:
        ranked = pred.rank(ranked, len(ranked))               # policy re-rank

    val_trie.rebuild_from(ranked[:cv])
    if proxy_trie is not None and cp > 0:                      # eMPT: val|proxy|world
        proxy_trie.rebuild_from(ranked[cv:cv + cp])
        world_trie.rebuild_from(ranked[cv + cp:])
    else:                                                      # tMPT/Monoxide: val|world
        if proxy_trie is not None:
            proxy_trie.rebuild_from([])
        world_trie.rebuild_from(ranked[cv:])


def parallel_reconfiguration(NUM_SHARDS, val_trie, proxy_trie, world_trie):
    """Refresh this shard's hot-account cache once per epoch.

    The hot set is global (the same world_trie), so it is computed ONCE -- not
    NUM_SHARDS times as before. The old code launched a no-op reconfiguration
    per shard in parallel and discarded every result, which was pure
    reconfiguration-time overhead. A single real refresh is correct, cheaper,
    and thread-safe (no concurrent writers to the shared proxy_trie).
    """
    return [reconfiguration(0, val_trie, proxy_trie, world_trie)]
    
    
    
'''
    - For tMPT
    - As all nodes gets shuffled, there is no choice to get synced without the world shard
'''
    
def reconfiguration_tMPT(shard_id, val_trie, world_trie):
    """Faithful tMPT per-epoch reconfiguration: commit this shard's epoch state by
    merging the working tier into its world trie.

    The reconfiguration is merge_tries(world_trie, val_trie); callers do the val
    prune. No throwaway copies are made inside the timed reconfiguration window,
    so the reported cost covers only work that changes state.
    """
    return merge_tries(world_trie, val_trie)

def parallel_reconfiguration_tMPT(NUM_SHARDS, val_trie, world_trie):
    # DEPRECATED / unused: this ran NUM_SHARDS discarded reconfiguration_tMPT copies
    # in a GIL-serialized thread pool, inflating tMPT/Monoxide reconf time by
    # ~NUM_SHARDS over a faithful single-shard rebuild. The main path no longer
    # calls it (client.tmptReconfiguration does one merge under trie_lock). Kept
    # only so the import/symbol stays valid; do not reintroduce on the hot path.
    results = []

    with ThreadPoolExecutor(max_workers=NUM_SHARDS) as executor:
        futures = []
        for shard_id in range(NUM_SHARDS):
            # Launch one reconfiguration per shard
            futures.append(
                executor.submit(reconfiguration_tMPT, shard_id, val_trie, world_trie)
            )

        for future in futures:
            result = future.result()
            results.append(result)

    return results

