# clpa.py
#
# Constrained Label Propagation Algorithm (CLPA) for BrokerChain re-partitioning
# (Huang et al., INFOCOM'22), mapping-only.
#
# Goal: given the recent transaction graph, reassign accounts to shards so that
# fewer transactions cross shard boundaries, while keeping shards balanced. We
# re-partition the account->shard MAPPING only (node_to_group / own_shard_senders);
# physical account-state migration is abstracted (disclosed).
#
# Determinism: every shard process reads the full trace, so each accumulates the
# SAME edge graph and runs this SAME deterministic routine (no RNG, fixed node
# order) -> all shards derive an identical new partition with no coordination.

import math
import time


def constrained_label_propagation(edge_weights, labels, num_shards,
                                   max_rounds=5, balance_slack=0.10):
    """Re-label accounts to cut cross-shard edges, subject to a per-shard size cap.

    Args:
        edge_weights: dict {(u, v): weight} -- undirected tx-graph edge weights
            (u, v are account-id strings). Direction is ignored for locality.
        labels: dict {account_id(str): shard_index(int)} -- current partition.
            Accounts in edge_weights but missing here are seeded round-robin.
        num_shards: number of shards.
        max_rounds: max propagation sweeps (each is one pass over all accounts).
        balance_slack: a shard may hold up to ceil(N/num_shards * (1+slack)) accounts.

    Returns:
        (new_labels: dict {account: shard}, stats: dict).
        new_labels reduces the weighted cross-shard edge cut vs `labels`.
    """
    # --- build adjacency (undirected, weighted) and the node set ---------------
    adj = {}
    nodes = set(labels.keys())
    for (u, v), w in edge_weights.items():
        if u == v:
            continue
        nodes.add(u); nodes.add(v)
        adj.setdefault(u, {})
        adj.setdefault(v, {})
        adj[u][v] = adj[u].get(v, 0) + w
        adj[v][u] = adj[v].get(u, 0) + w

    nodes = sorted(nodes)  # deterministic, stable order across all shard processes
    lab = dict(labels)

    # seed any unlabeled account deterministically (round-robin by sorted index)
    for i, n in enumerate(nodes):
        if n not in lab or lab[n] is None:
            lab[n] = i % num_shards

    # --- balance cap and current shard occupancy -------------------------------
    cap = max(1, math.ceil(len(nodes) / num_shards * (1.0 + balance_slack)))
    size = [0] * num_shards
    for n in nodes:
        s = lab[n] % num_shards
        lab[n] = s
        size[s] += 1

    def cut_edges():
        c = 0.0
        for (u, v), w in edge_weights.items():
            if u != v and lab.get(u) != lab.get(v):
                c += w
        return c

    cut_before = cut_edges()

    moves = 0
    for _ in range(max_rounds):
        changed = 0
        for v in nodes:
            neigh = adj.get(v)
            if not neigh:
                continue
            cur = lab[v]
            # weighted neighbour-label tally
            tally = {}
            for u, w in neigh.items():
                lu = lab.get(u)
                if lu is not None:
                    tally[lu] = tally.get(lu, 0) + w
            if not tally:
                continue
            # pick the heaviest label that is either the current one or has room.
            # deterministic tie-break: higher weight, then keep current, then
            # lowest shard index.
            best, best_w = cur, tally.get(cur, 0)
            for s in range(num_shards):
                w = tally.get(s, 0)
                if w > best_w and (s == cur or size[s] < cap):
                    best, best_w = s, w
            if best != cur and size[best] < cap:
                size[cur] -= 1
                size[best] += 1
                lab[v] = best
                changed += 1
                moves += 1
        if changed == 0:
            break

    cut_after = cut_edges()
    stats = {
        "nodes": len(nodes),
        "edges": len(edge_weights),
        "moves": moves,
        "cut_before": cut_before,
        "cut_after": cut_after,
        "cut_reduction": (1.0 - cut_after / cut_before) if cut_before else 0.0,
        "cap": cap,
        "shard_sizes": size,
    }
    return lab, stats


def constrained_label_propagation_delta(edge_weights, active_labels, shard_sizes,
                                        total_nodes, num_shards,
                                        max_rounds=5, balance_slack=0.10):
    """Subprocess-friendly CLPA over the ACTIVE subgraph; returns only moved accounts.

    Identical algorithm to `constrained_label_propagation`, but designed to run in a
    separate PROCESS so the CPU-bound pass does not steal the GIL from the shard's
    reader/consensus threads. The full partition (`node_to_group`) is ~millions of
    accounts and must NOT be pickled across the process boundary; only the accounts that
    appear in the recent tx graph can ever move (an account with no edge has no neighbour
    label to pull it). So the caller passes:

      * edge_weights : {(u, v): w}             -- the recent (cumulative) tx graph
      * active_labels: {account: shard}        -- current label for EVERY edge endpoint
      * shard_sizes  : [int]*num_shards        -- GLOBAL per-shard occupancy of the FULL
                                                  partition (incl. accounts not in the
                                                  subgraph) -- the balance cap is global
      * total_nodes  : int                     -- total accounts in the full partition
                                                  (balance cap = ceil(total/num*(1+slack)))

    and gets back (moved, stats) where `moved` = {account: new_shard} for changed
    accounts only (typically a few thousand). Applying `moved` to node_to_group is then
    O(moved), and `stats["shard_sizes"]` is the updated global occupancy to carry forward.
    Behaviour matches the full routine because edgeless accounts never move and only
    contribute to the (pre-supplied) occupancy/cap.
    """
    _t0 = time.time()

    adj = {}
    for (u, v), w in edge_weights.items():
        if u == v:
            continue
        adj.setdefault(u, {})
        adj.setdefault(v, {})
        adj[u][v] = adj[u].get(v, 0) + w
        adj[v][u] = adj[v].get(u, 0) + w

    lab = dict(active_labels)              # working copy (subgraph nodes only)
    orig = active_labels                   # for delta extraction (read-only)
    size = list(shard_sizes)               # GLOBAL occupancy, mutated as accounts move
    cap = max(1, math.ceil(total_nodes / num_shards * (1.0 + balance_slack)))
    nodes = sorted(adj.keys())             # only nodes with neighbours can move

    def cut_edges():
        c = 0.0
        for (u, v), w in edge_weights.items():
            if u != v and lab.get(u) != lab.get(v):
                c += w
        return c

    cut_before = cut_edges()

    moves = 0
    for _ in range(max_rounds):
        changed = 0
        for v in nodes:
            neigh = adj[v]
            cur = lab[v]
            tally = {}
            for u, w in neigh.items():
                lu = lab.get(u)
                if lu is not None:
                    tally[lu] = tally.get(lu, 0) + w
            if not tally:
                continue
            best, best_w = cur, tally.get(cur, 0)
            for s in range(num_shards):
                w = tally.get(s, 0)
                if w > best_w and (s == cur or size[s] < cap):
                    best, best_w = s, w
            if best != cur and size[best] < cap:
                size[cur] -= 1
                size[best] += 1
                lab[v] = best
                changed += 1
                moves += 1
        if changed == 0:
            break

    cut_after = cut_edges()
    moved = {n: lab[n] for n in nodes if lab[n] != orig.get(n)}
    stats = {
        "nodes": len(active_labels),
        "edges": len(edge_weights),
        "moves": moves,
        "cut_before": cut_before,
        "cut_after": cut_after,
        "cut_reduction": (1.0 - cut_after / cut_before) if cut_before else 0.0,
        "cap": cap,
        "shard_sizes": size,
        "compute_seconds": time.time() - _t0,
    }
    return moved, stats
