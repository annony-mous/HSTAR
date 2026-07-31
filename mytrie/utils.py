# mytrie/utils.py

import csv
import time
import hashlib

from .trie import Trie, modeled_mpt_depth
from .leaf_node import LeafNode
from .branch_node import BranchNode


# Stage 2+4 disclosed cost model (replaces the old flat time.sleep(1ms) per state
# access). Each tier probe during a balance lookup adds that tier's modeled MPT
# depth (Trie.modeled_depth = ceil(log16(population))) here. This makes the
# single-layer (Monoxide, full-state every lookup) vs trimmed-2-tier (tMPT, cheap
# hot tier) vs 3-tier (ours) cost difference emerge from REAL tier populations
# rather than a hand-tuned sleep. Per-process counter; accumulation is single
# -threaded because every get_balance call runs under client.trie_lock.
_modeled_state_reads = 0

# Modeled depth of the FULL state trie this shard is responsible for. A miss in the
# cache tiers (and EVERY Monoxide single-layer lookup) traverses the full state, so
# its cost must reflect the shard's whole account universe -- NOT world_trie, which
# initialize_trie* only preload from the first ~1000 trace rows (so world_trie ends
# up SMALLER than the val working set and made Monoxide look cheapest, the inverted
# result the first HPC run exposed). client.set_full_state_depth(len(own_shard_senders))
# sets this once at startup. Floor 1 until set.
_full_state_depth = 1
# Full-state account COUNT (not depth): the shard's whole account universe. Used as the
# reconfiguration SYNC VOLUME for the full-state arms (tMPT/Monoxide/BrokerChain): a
# RANDOM reshuffle leaves their trimmed/flat local tier stale, so a reassigned validator
# resyncs the full shard state via the world/witness tier. Set alongside the depth.
_full_state_n = 1


def set_full_state_depth(n_accounts):
    """Set the modeled full-state MPT depth AND the full-state account count from the
    shard's owned-account count. Call once at startup with len(own_shard_senders)."""
    global _full_state_depth, _full_state_n
    _full_state_n = max(int(n_accounts), 1)
    _full_state_depth = modeled_mpt_depth(_full_state_n)
    return _full_state_depth


def full_state_depth():
    return _full_state_depth


def full_state_n():
    """Shard's full-state account count = the reconfiguration full-sync volume."""
    return _full_state_n


# Stage 4 (timed state-access cost). When >0, each balance lookup additionally costs
# a REAL service time of _state_service_tau * (modeled depth charged) seconds, so the
# disclosed depth model actually prices wall-clock latency/throughput instead of being
# an inert counter. ONE global tau for ALL arms (set from config.state_service_tau at
# startup); the arms differ only via their structural depth. 0.0 = OFF = unchanged.
_state_service_tau = 0.0


def set_state_service_tau(tau):
    """Set the per-modeled-depth-unit state service time (seconds). Call once at
    startup with config.state_service_tau. 0.0 disables the timed cost."""
    global _state_service_tau
    _state_service_tau = float(tau) if tau else 0.0
    return _state_service_tau


# Reconfiguration SYNC-VOLUME cost. Unlike a per-lookup depth charge, a reconfiguration
# resynchronizes state to reshuffled validators, so its cost scales with the VOLUME (node
# count) of the tier transferred, NOT a single lookup depth:
#   full-state arms (tMPT / Monoxide / BrokerChain): resync the whole shard state
#       (volume = full_state_n, medium = lambda_world) -- a random reshuffle leaves their
#       trimmed/flat local tier stale, forcing the world/witness full sync;
#   eMPT (StateTrie / HSTAR): resync only the compact PROXY tier
#       (volume = proxy size, medium = lambda_proxy), world untouched.
# HSTAR additionally pays this FEWER times (it reconfigures via splitting, not every epoch).
# Priced by _reconf_sync_tau seconds per (volume * medium) unit; 0.0 = OFF (inert counter,
# reconf cost unchanged). Calibrate HSTAR_RECONF_TAU relative to the block interval.
_reconf_sync_tau = 0.0


def set_reconf_sync_tau(tau):
    """Set seconds per (sync-volume * tier-medium) unit for the reconf sync cost. 0 disables."""
    global _reconf_sync_tau
    _reconf_sync_tau = float(tau) if tau else 0.0
    return _reconf_sync_tau


def reconf_sync_tau():
    return _reconf_sync_tau


def reconf_sync_seconds(volume, lam):
    """Modeled seconds to resync `volume` state nodes at tier medium `lam` during one
    reconfiguration event = _reconf_sync_tau * volume * lam. 0 when tau is 0."""
    return _reconf_sync_tau * max(0, int(volume)) * lam


# Stage 4 (disclosed per-tier MEDIUM factor lambda_x). The depth charged at each tier
# probe below is the STRUCTURAL factor D(N_x)=ceil(log16 N); lambda_x is the paper's
# MEDIUM factor for WHERE a tier lives (local memory-resident ~1, warm proxy cache
# ~1.5-2, cold/secondary-storage world ~5-10). Charged cost per served lookup becomes
# modeled_depth * lambda_tier, realizing the paper's ell_x = D(N_x)*lambda_x*t_o. Default
# 1:1:1 = neutral: charged cost stays the raw integer modeled depth, so existing runs are
# byte-for-byte unchanged unless the lambdas are explicitly set.
_lambda_local = 1
_lambda_proxy = 1
_lambda_world = 1


def set_tier_lambdas(local=1.0, proxy=1.0, world=1.0):
    """Set the per-tier medium factors (lambda_l, lambda_p, lambda_w) from
    config.lambda_local/proxy/world. 1:1:1 disables the weighting (charged cost = raw
    modeled depth). Integral values are kept as int so the reported reads stay integers
    (the grounded 1:2:10 point included); fractional values yield float costs."""
    global _lambda_local, _lambda_proxy, _lambda_world

    def _coerce(x):
        v = float(x) if x else 1.0
        return int(v) if v.is_integer() else v

    _lambda_local, _lambda_proxy, _lambda_world = _coerce(local), _coerce(proxy), _coerce(world)
    return _lambda_local, _lambda_proxy, _lambda_world


def tier_lambdas():
    """Current per-tier medium factors (lambda_l, lambda_p, lambda_w)."""
    return _lambda_local, _lambda_proxy, _lambda_world


# Faithful cross-shard COORDINATION cost (what a cross-shard transfer pays that an
# intra-shard tx does not: destination-block confirmation + relay/withdraw Merkle-proof
# verification + cross-shard 2PC messaging). Charged as a fixed modeled-cost surcharge on
# every cross-shard LEG -- mode "withdraw" on the source shard AND mode "deposit" on the
# destination shard -- and priced by the SAME _state_service_tau as the depth cost, so it
# lives on one calibrated time scale. It is UNIFORM for all arms (ours/tmpt/monoxide/
# broker): the arms differ only by their cross-shard RATIO, which is exactly what account
# partitioning (CLPA) moves -- so BrokerChain's lower ratio earns a real, defensible edge
# over the high-ratio relay arms instead of an injected per-arm penalty. Kept SEPARATE
# from _modeled_state_reads so the reads/tx metric stays a pure state-access number.
# 0 = OFF = unchanged. Set from config.xshard_coord_cost at startup.
_xshard_coord_cost = 0
_xshard_coord_total = 0


def set_xshard_coord_cost(c):
    """Set the per-cross-shard-leg coordination surcharge (modeled-cost units, priced by
    state_service_tau). Call once at startup with config.xshard_coord_cost. 0 disables."""
    global _xshard_coord_cost
    _xshard_coord_cost = float(c) if c else 0
    return _xshard_coord_cost


def xshard_coord_cost():
    """Current per-cross-shard-leg coordination surcharge (modeled-cost units)."""
    return _xshard_coord_cost


def xshard_coord_total():
    """Total cross-shard coordination units charged this process (for reporting)."""
    return _xshard_coord_total


def modeled_state_reads():
    """Total modeled state-node reads charged this process (disclosed cost model).
    Reported by client.py as 'Modeled state-access cost'."""
    return _modeled_state_reads


def resolve_address(account_id, id_to_address):
    """Resolve a trace account id to its 40-hex address (lowercased, no '0x').

    L1 fix: when the id is unknown, fall back to a DETERMINISTIC unique synthetic
    address derived from the id, NOT one of two fixed constants. The old fixed
    fallback collapsed every unknown sender into one account and every unknown
    receiver into another, corrupting their balances/frequencies. sha1 is stable
    across the per-shard processes (Python's built-in hash is per-process salted).
    """
    addr = id_to_address.get(account_id)
    if addr is None:
        addr = hashlib.sha1(str(account_id).encode()).hexdigest()[:40]
    if addr.startswith("0x") or addr.startswith("0X"):
        addr = addr[2:]
    return addr.lower()


def merge_tries(target_trie, source_trie):
    new_nodes = 0

    def traverse_and_insert(node, path=""):
        nonlocal new_nodes
        if isinstance(node, BranchNode):
            for i in range(16):
                if node.flags[i]:
                    child = node.branches[i]
                    traverse_and_insert(child, path + f"{i:x}")
        
        elif isinstance(node, LeafNode):
            # Check if this key exists in the target trie
            if target_trie.get_for_merge(path) is None:
                new_nodes += 1
            target_trie.insert(path, node.value, node.frequency, node.epoch)

    traverse_and_insert(source_trie.root)
    return new_nodes
    
def initialize_trie(world_trie, proxy_trie, file_path, id_to_address, epoch=1):
    
    cnt = 0
    with open(file_path, mode='r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header if present
        
        ln = 0
        
        
        for tx in reader:
            ln += 1
            
            if ln > 1000:
                break
            
            try:
                sender_id = str(tx[0]).strip()
                receiver_id = str(tx[1]).strip()
                value = float(tx[2])
                
                # Look up addresses
                sender = resolve_address(sender_id, id_to_address)
                receiver = resolve_address(receiver_id, id_to_address)
                
            except:
                continue
            
            

            # Get current balances
            result = world_trie.get(sender, epoch)
            if result is None or result[0] is None:
                sender_balance, frequency_s = 0, 0
            else:
                sender_balance, frequency_s = result
            
            result = world_trie.get(receiver, epoch)
            if result is None or result[0] is None:
                receiver_balance, frequency_r = 0, 0
            else:
                receiver_balance, frequency_r = result



            # Update balances
            world_trie.insert(sender, sender_balance - value, frequency_s + 1, epoch)
            world_trie.insert(receiver, receiver_balance + value, frequency_r + 1, epoch)
            
            # Update balances
            proxy_trie.insert(sender, sender_balance - value, frequency_s + 1, epoch)
            proxy_trie.insert(receiver, receiver_balance + value, frequency_r + 1, epoch)
    
    return world_trie, proxy_trie   
    
    

def initialize_trie_tMPT(world_trie, file_path, id_to_address, epoch=1):
    
    cnt = 0
    with open(file_path, mode='r') as file:
        reader = csv.reader(file)
        next(reader)  # Skip header if present
        
        ln = 0
        
        
        for tx in reader:
            ln += 1
            
            if ln > 1000:
                break
            
            try:
                sender_id = str(tx[0]).strip()
                receiver_id = str(tx[1]).strip()
                value = float(tx[2])
                
                # Look up addresses
                sender = resolve_address(sender_id, id_to_address)
                receiver = resolve_address(receiver_id, id_to_address)
                
            except:
                continue
            
            

            # Get current balances
            result = world_trie.get(sender, epoch)
            if result is None or result[0] is None:
                sender_balance, frequency_s = 0, 0
            else:
                sender_balance, frequency_s = result
            
            result = world_trie.get(receiver, epoch)
            if result is None or result[0] is None:
                receiver_balance, frequency_r = 0, 0
            else:
                receiver_balance, frequency_r = result



            # Update balances
            world_trie.insert(sender, sender_balance - value, 10000, epoch)  # very high freq set (no working of it)
            world_trie.insert(receiver, receiver_balance + value, 10000, epoch)
            
    
    return world_trie         
    

# Stage 5 (bounded-cache re-tiering). When >0, val_trie is a size-capped HOT tier
# and get_balance writes each account back to the tier that SERVED it (not always
# val), so warm accounts stay in proxy and the proxy tier actually serves lookups.
# reconf.retier (called at the refresh cadence) re-partitions val/proxy/world by
# frequency into cv=_val_cache_size / cp=HOT_CACHE_SIZE / rest. 0 = OFF = the old
# always-write-through-to-val behaviour (existing runs stay byte-for-byte unchanged).
_val_cache_size = 0


def set_val_cache_size(n):
    """Enable the bounded-cache lookup path when n>0 (val is hot-capped and lookups
    write back to their serving tier). Call once at startup from config.VAL_CACHE_SIZE."""
    global _val_cache_size
    _val_cache_size = int(n) if n else 0
    return _val_cache_size


def val_cache_size():
    return _val_cache_size


def update_val_trie(val_trie, proxy_trie, world_trie, sender, receiver, value, epoch, cnt_val, cnt_proxy, cnt_world, new_node, mode="full"):

    global _modeled_state_reads, _xshard_coord_total
    read_cost = 0  # modeled state-node reads charged for this tx's lookups

    def get_balance(address):
        nonlocal cnt_val, cnt_proxy, cnt_world, new_node, read_cost

        # 3-tier (ours), disclosed cost model: charge the depth of the tier that
        # SERVES the lookup -- a hot-account hit in the shallow val/proxy tier is
        # cheap precisely because the deep full-state traversal is avoided. Only a
        # true miss pays the full-state depth (_full_state_depth, the shard's whole
        # account universe), NOT world_trie.modeled_depth (under-populated by the
        # 1000-row init cap). This is what makes the layered cache pay off: every
        # lookup the proxy catches is a deep full-state traversal that ours avoids
        # and the flat tMPT/Monoxide tiers do not.
        # Returns (balance, frequency, serving_tier): in bounded-cache mode the
        # caller writes the update BACK to serving_tier (not always val), so warm
        # accounts stay in proxy and the proxy tier actually serves repeat lookups.
        balance, frequency = val_trie.get(address, epoch)
        if balance is not None:
            cnt_val += 1
            read_cost += val_trie.modeled_depth * _lambda_local
            return balance, frequency, val_trie

        balance, frequency = proxy_trie.get(address, epoch)
        if balance is not None:
            cnt_proxy += 1
            read_cost += proxy_trie.modeled_depth * _lambda_proxy
            return balance, frequency, proxy_trie

        balance, frequency = world_trie.get(address, epoch)
        read_cost += _full_state_depth * _lambda_world
        cnt_world += 1

        if balance is None:
            new_node += 1
            return 0, 0, world_trie

        return balance, frequency, world_trie

    # Retrieve + apply only the side(s) this shard owns (faithful relay / eventual
    # atomicity, Stage 2): "withdraw" debits the sender on the SOURCE shard,
    # "deposit" credits the receiver on the DESTINATION shard, "full" (intra-shard,
    # or non-merged where the source applies both) does both. Each side touched is
    # one real state lookup, so a cross-shard tx costs 1 lookup on the source + 1 on
    # the destination instead of 2 on the source.
    st = time.time()
    if mode != "deposit":
        sender_balance, frequency_s, tier_s = get_balance(sender)
    if mode != "withdraw":
        receiver_balance, frequency_r, tier_r = get_balance(receiver)
    et = time.time()
    _modeled_state_reads += read_cost
    # Stage 4: price the disclosed modeled depth as REAL wall-clock so it moves
    # latency/throughput (single global tau, all arms; 0.0 = OFF = unchanged).
    # Cross-shard coordination surcharge: a relay leg ("withdraw" on the source /
    # "deposit" on the destination) also pays the cross-shard confirmation cost an
    # intra-shard tx ("full") does not. Same tau, uniform across arms.
    _coord = _xshard_coord_cost if mode in ("withdraw", "deposit") else 0
    if _coord:
        _xshard_coord_total += _coord
    if _state_service_tau and (read_cost + _coord):
        time.sleep(_state_service_tau * (read_cost + _coord))

    # Bounded-cache mode (val_cache_size>0): write the updated balance back to the
    # tier that SERVED the read, so val stays hot-capped and proxy keeps warm
    # accounts (retier re-partitions by frequency each refresh). Baseline (0): the
    # original always-write-through-to-val behaviour -- byte-for-byte unchanged.
    if mode != "deposit":
        (tier_s if _val_cache_size > 0 else val_trie).insert(sender, sender_balance - value, frequency_s + 1, epoch)
    if mode != "withdraw":
        (tier_r if _val_cache_size > 0 else val_trie).insert(receiver, receiver_balance + value, frequency_r + 1, epoch)

    return val_trie, cnt_val, cnt_proxy, cnt_world, new_node, et - st

    

def update_val_trie_tMPT(val_trie, world_trie, sender, receiver, value, epoch, cnt_val, cnt_world, new_node, full_state=False, mode="full"):

    global _modeled_state_reads, _xshard_coord_total
    read_cost = 0  # modeled state-node reads charged for this tx's lookups

    def get_balance(address):
        nonlocal cnt_val, cnt_world, new_node, read_cost

        balance, frequency = val_trie.get(address, epoch)
        if balance is not None:
            cnt_val += 1
            # Stage 4 structural cost (serving-tier, disclosed cost model):
            # full_state=True (a regular single-layer FULL-state MPT, e.g. Monoxide or
            # faithful BrokerChain) has no trimmed top tier, so even a locally-resident
            # account costs a full-state traversal (_full_state_depth). tMPT
            # (full_state=False) keeps a small trimmed hot tier (val), so a hot hit costs
            # only the shallow trimmed depth. Both lack ours' proxy cache, so neither can
            # avoid the full-state depth on a cold account.
            read_cost += (_full_state_depth * _lambda_world) if full_state else (val_trie.modeled_depth * _lambda_local)
            return balance, frequency, val_trie

        # Miss in the trimmed tier -> full-state traversal. (Monoxide already paid
        # full depth on the val hit above; here it pays it on the miss too.)
        balance, frequency = world_trie.get(address, epoch)
        read_cost += _full_state_depth * _lambda_world
        cnt_world += 1

        if balance is None:
            new_node += 1
            return 0, 0, world_trie

        return balance, frequency, world_trie

    # Retrieve + apply only the side(s) this shard owns (faithful relay / eventual
    # atomicity, Stage 2): "withdraw" debits the sender on the SOURCE shard,
    # "deposit" credits the receiver on the DESTINATION shard, "full" (intra-shard,
    # or non-merged where the source applies both) does both. Each side touched is
    # one real state lookup, so a cross-shard tx costs 1 lookup on the source + 1 on
    # the destination instead of 2 on the source.
    st = time.time()
    if mode != "deposit":
        sender_balance, frequency_s, tier_s = get_balance(sender)
    if mode != "withdraw":
        receiver_balance, frequency_r, tier_r = get_balance(receiver)
    et = time.time()
    _modeled_state_reads += read_cost
    # Stage 4: price the disclosed modeled depth as REAL wall-clock so it moves
    # latency/throughput (single global tau, all arms; 0.0 = OFF = unchanged).
    # For a full-state MPT (full_state=True; Monoxide or faithful BrokerChain) read_cost
    # is the flat full-state depth on every lookup, so this is what makes its single-layer
    # cost exceed tMPT in TIME, not just in the reported state-reads column.
    # Cross-shard coordination surcharge: a relay leg ("withdraw"/"deposit") also pays the
    # cross-shard confirmation cost an intra-shard tx ("full") does not. Same tau, uniform.
    _coord = _xshard_coord_cost if mode in ("withdraw", "deposit") else 0
    if _coord:
        _xshard_coord_total += _coord
    if _state_service_tau and (read_cost + _coord):
        time.sleep(_state_service_tau * (read_cost + _coord))

    # Bounded-cache mode (val_cache_size>0): write back to the serving tier (val or
    # world) so val stays hot-capped -- fair vs ours' bounded val. Baseline (0):
    # original always-write-through-to-val (byte-for-byte unchanged).
    if mode != "deposit":
        (tier_s if _val_cache_size > 0 else val_trie).insert(sender, sender_balance - value, frequency_s + 1, epoch)
    if mode != "withdraw":
        (tier_r if _val_cache_size > 0 else val_trie).insert(receiver, receiver_balance + value, frequency_r + 1, epoch)

    return val_trie, cnt_val, cnt_world, new_node, et - st
    
    
# # Check if sender exist in the validator trie
    # sender_balance = val_trie.get(sender, epoch)
    # if sender_balance is not None:
    #     # print(f"Sender {sender} exists in the validator trie.")
    #     cnt_val += 1

    # else:
    #     # Fallback to proxy trie if not found in validator trie
    #     sender_balance = proxy_trie.get(sender, epoch)
    #     if sender_balance is not None:
    #         # print(f"Sender {sender} exists in the proxy trie.")
    #         cnt_proxy += 1
        
    #     else:
    #         # Fallback to world trie if not found in validator trie
    #         sender_balance = world_trie.get(sender, epoch)
    #         cnt_world += 1
    #         time.sleep(.005)
            
    #         if sender_balance is None:
    #             new_node += 1
    #             sender_balance = 0


    # # Check if receiver exists in the validator trie
    # receiver_balance = val_trie.get(receiver, epoch)
    # if receiver_balance is not None:
    #     # print(f"Receiver {receiver} exists in the validator trie.")
    #     cnt_val += 1

    # else:
    #     # Fallback to proxy trie if not found in validator trie
    #     receiver_balance = proxy_trie.get(receiver, epoch)
    #     if receiver_balance is not None:
    #         # print(f"Sender {sender} exists in the validator trie.")
    #         cnt_proxy += 1
        
    #     else:
    #         # Fallback to world trie if not found in validator trie
    #         receiver_balance = world_trie.get(receiver, epoch)
    #         cnt_world += 1
    #         time.sleep(.005)
            
    #         if receiver_balance is None:
    #             new_node += 1
    #             receiver_balance = 0
