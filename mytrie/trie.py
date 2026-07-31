# mytrie/trie.py

from .leaf_node import LeafNode
from .branch_node import BranchNode


def modeled_mpt_depth(n_entries):
    """Modeled depth of a balanced 16-ary (hex-nibble) MPT holding `n_entries`
    accounts = ceil(log16(n_entries)), floored at 1.

    Stage 2+4 disclosed cost model: a real account lookup in a Merkle-Patricia
    trie over N accounts touches ~log16(N) state nodes. We charge this as the
    per-lookup state-access cost (mytrie/utils.py) INSTEAD of the old flat
    time.sleep(1ms) -- so the single-layer (Monoxide, full-state every lookup) vs
    trimmed-2-tier (tMPT, small hot tier) vs 3-tier (ours) cost difference is
    derived from each tier's REAL population, not a hand-tuned constant. Computed
    with an integer loop to avoid float log() rounding at exact powers of 16.
    """
    d, cap = 1, 16
    while cap < n_entries:
        cap *= 16
        d += 1
    return d


class Trie:
    def __init__(self, frequency=0, epoch=0):
        self.root = BranchNode(frequency, epoch)
        # Cached modeled MPT depth (ceil(log16(RESIDENT leaves))) for the disclosed
        # state-access cost model. Refreshed from the actual resident size every
        # _REFRESH_EVERY inserts (see insert) rather than a live cumulative counter:
        # the cache tiers (val/proxy) are pruned each epoch, so a cumulative count
        # would grow toward the full-state size and erase the depth advantage that
        # makes the layered cache pay off. Floor 1 until the first refresh.
        self._modeled_depth = 1
        self._inserts_since_refresh = 0

    # Recompute the cached depth at most once per this many inserts. size() is
    # O(resident leaves); amortized this is a few ops per insert.
    _REFRESH_EVERY = 2048

    @property
    def modeled_depth(self):
        """Cached ceil(log16(resident leaves)) -- modeled state-node reads per
        lookup in this tier. See modeled_mpt_depth and refresh_modeled_depth."""
        return self._modeled_depth

    def refresh_modeled_depth(self):
        """Recompute the cached modeled depth from the current resident leaf count.
        O(resident tree); safe to call any time (e.g. per epoch in reconfiguration)."""
        self._modeled_depth = modeled_mpt_depth(self.size())
        self._inserts_since_refresh = 0
        return self._modeled_depth

    def clear(self):
        """Drop every resident node, IN PLACE.

        Used to model validator reshuffling at reconfiguration: the incoming
        validators of a shard do not hold the outgoing validators' local tier, so
        it cannot serve their lookups and must be re-fetched from the tier below
        (proxy for eMPT, world for tMPT -- Sec. III-C State Synchronization).

        In place because leader_reconfiguration/other_shard_reconfiguration discard
        the return value (client.py:753) -- rebinding a fresh Trie would be lost."""
        self.root = BranchNode(0, 0)
        self._modeled_depth = 1
        self._inserts_since_refresh = 0

    def insert(self, key: str, value, frequency: int, epoch: int):
        node = self.root
        nibbles = [int(c, 16) for c in key]

        # print(nibbles)

        for i, nibble in enumerate(nibbles):
            # Update the epoch of the current branch node
            if isinstance(node, BranchNode):
                node.frequency = max(node.frequency, frequency)
                node.epoch = max(node.epoch, epoch)

            if i == len(nibbles) - 1:
                # Last nibble → insert leaf
                node.branches[nibble] = LeafNode(nibble, value, frequency, epoch)
                node.flags[nibble] = True
                # Periodically re-derive the modeled depth from the resident size so
                # it tracks growth (and post-prune shrinkage) on every code path
                # (main + child shards) without threading refresh calls everywhere.
                self._inserts_since_refresh += 1
                if self._inserts_since_refresh >= self._REFRESH_EVERY:
                    self.refresh_modeled_depth()
            else:
                # Intermediate nibble → ensure branch
                if not node.flags[nibble]:
                    node.branches[nibble] = BranchNode(frequency, epoch)
                    node.flags[nibble] = True

                child = node.branches[nibble]
                if isinstance(child, LeafNode):
                    raise ValueError(f"Conflict: expected branch, found leaf at nibble {nibble:x}")
                node = child

    def get(self, key_hex: str, epoch: int):
        node = self.root
        nibbles = [int(c, 16) for c in key_hex]

        for i, nibble in enumerate(nibbles):
            if not node.flags[nibble]:
                return None, None  # No such path

            node = node.branches[nibble]

            if i == len(nibbles) - 1:
                if isinstance(node, LeafNode):
                    node.epoch = epoch  # Update epoch on access
                    return node.value, node.frequency
                else:
                    return None, None  # Found a branch at the last nibble – should be leaf

            if not isinstance(node, BranchNode):
                return None, None  # Structure violation

        return None, None  # Should not reach here
    
    def prune_by_branch_epoch(self, node=None, parent=None, idx=None, current_epoch=0):
        if node is None:
            node = self.root
            
        if isinstance(node, BranchNode):
            # Prune if both conditions are met
            if node.epoch < current_epoch - 1 and node.frequency < 2:
                if parent is not None and idx is not None:
                    parent.flags[idx] = False
                    parent.branches[idx] = None
                    return  # Skip children since this branch is pruned
    
            # Recurse into children
            for i in range(16):
                if node.flags[i]:
                    child = node.branches[i]
                    self.prune_by_branch_epoch(child, node, i, current_epoch)
    
        elif isinstance(node, LeafNode):
            if node.epoch < current_epoch - 1 and node.frequency < 2:
                if parent is not None and idx is not None:
                    parent.flags[idx] = False
                    parent.branches[idx] = None
    
    def prune_by_branch_epoch_tmpt(self, node=None, parent=None, idx=None, current_epoch=0):
        if node is None:
            node = self.root
            
        if isinstance(node, BranchNode):
            # Prune if both conditions are met
            if node.epoch < current_epoch:
                if parent is not None and idx is not None:
                    parent.flags[idx] = False
                    parent.branches[idx] = None
                    return  # Skip children since this branch is pruned
    
            # Recurse into children
            for i in range(16):
                if node.flags[i]:
                    child = node.branches[i]
                    self.prune_by_branch_epoch_tmpt(child, node, i, current_epoch)
    
        elif isinstance(node, LeafNode):
            if node.epoch < current_epoch:
                if parent is not None and idx is not None:
                    parent.flags[idx] = False
                    parent.branches[idx] = None

    def print_trie(self, node=None, depth=0, path=""):
        if node is None:
            node = self.root

        indent = "  " * depth

        if isinstance(node, BranchNode):
            # Only print this branch if it has at least one True flag
            if any(node.flags):
                print(f"{indent}{path or 'root'}: Branch(epoch={node.epoch})")
                for i in range(16):
                    if node.flags[i]:
                        child = node.branches[i]
                        self.print_trie(child, depth + 1, path + f"{i:x}")
            
            if node.flags.count(True) == 0 and all(b == None or b is None for b in node.branches):
                print(f"{indent}{node}{path or 'root'}: Empty Branch(epoch={node.epoch})")


        elif isinstance(node, LeafNode):
            print(f"{indent}{path}: Leaf(key={node.key:x}, value={node.value}, epoch={node.epoch})")
        # Do not print unknown or pruned nodes

    def size(self, node=None):
        if node is None:
            node = self.root
        count = 0
        if isinstance(node, BranchNode):
            for i in range(16):
                if node.flags[i]:
                    child = node.branches[i]
                    count += self.size(child)
        elif isinstance(node, LeafNode):
            count += 1  # count this leaf node
        return count

    def rebuild_from(self, leaves):
        """Reset this trie to contain exactly `leaves`, an iterable of
        (key_hex, value, frequency, epoch). Used by the bounded-cache re-tiering
        (mytrie/reconf.retier) to make val/proxy/world size-capped hot/warm/cold
        tiers: each account is placed in exactly one tier by frequency, so a
        lookup that misses val cascades to proxy (warm) before world (cold).
        Balances are preserved (they move DOWN a tier, never dropped)."""
        self.root = BranchNode(0, 0)
        for key, value, frequency, epoch in leaves:
            self.insert(key, value, frequency, epoch)
        self.refresh_modeled_depth()

    def get_for_merge(self, key_hex: str):
        node = self.root
        nibbles = [int(c, 16) for c in key_hex]

        for i, nibble in enumerate(nibbles):
            if not node.flags[nibble]:
                return None  # No such path

            node = node.branches[nibble]

            if i == len(nibbles) - 1:
                if isinstance(node, LeafNode):
                    return node.value
                else:
                    return None  # Found a branch at the last nibble – should be leaf

            if not isinstance(node, BranchNode):
                return None  # Structure violation

        return None  # Should not reach here