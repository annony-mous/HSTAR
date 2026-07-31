# transaction/helper.py

import csv
import json
import time
import random
import fcntl

from config import (
    BATCH_SIZE,
    Transaction_Rate,
    TX_PER_BLOCK,
    Total_tx,
    Cross_shard_Network_Congession_Delay,
    hotnessThreshold,
    BROKER_IDS,
    broker_hop_delay,
    broker_count_legs_logical,
    merged_mode,
)

from mytrie import (
    Trie,
    initialize_trie, 
    initialize_trie_tMPT,
    update_val_trie, 
    merge_tries,
)

from blockchain import (
    create_block,
)

from networking import (
    intra_send_transaction,  
    broadcast_tx_to_shard,
    cross_send_transaction,
)

from utils import (
    get_group_set, 
    build_node_to_group_index,
    get_local_ip, 
    get_global_ip,
)

def initialize_environment(
    json_path, 
    shard_index, 
    json_path_id_to_node, 
    file_path, 
    NUM_SHARDS
):
    own_shard_senders = get_group_set(
        json_path, index=shard_index
    )
    
    # Get all other shard senders
    other_shard_senders = {
        i: get_group_set(json_path, index=i)
        for i in range(NUM_SHARDS) if i != shard_index
    }
    
    node_to_group = build_node_to_group_index(json_path)

    with open(json_path_id_to_node, 'r') as f:
        id_to_address = json.load(f)

    world_trie = Trie()
    proxy_trie = Trie()
    val_trie = Trie()
    
    world_trie, proxy_trie = initialize_trie(
        world_trie, 
        proxy_trie, 
        file_path, 
        id_to_address, 
        epoch=1
    )

    return (
        own_shard_senders, 
        other_shard_senders,
        node_to_group, 
        id_to_address, 
        world_trie, 
        proxy_trie, 
        val_trie
    )
    

def initialize_environment_tMPT(
    json_path, 
    shard_index, 
    json_path_id_to_node, 
    file_path, 
    NUM_SHARDS
):
    own_shard_senders = get_group_set(
        json_path, index=shard_index
    )
    
    # Get all other shard senders
    other_shard_senders = {
        i: get_group_set(json_path, index=i)
        for i in range(NUM_SHARDS) if i != shard_index
    }
    
    node_to_group = build_node_to_group_index(json_path)

    with open(json_path_id_to_node, 'r') as f:
        id_to_address = json.load(f)

    world_trie = Trie()
    val_trie = Trie()
    
    world_trie = initialize_trie_tMPT(
        world_trie, file_path, id_to_address, epoch=1
    )

    return (
        own_shard_senders, 
        other_shard_senders,
        node_to_group, 
        id_to_address, 
        world_trie, 
        val_trie
    )


def read_transaction_batch(reader, tx_rate):
    batch = [next(reader, None) for _ in range(tx_rate)]
    return [tx for tx in batch if tx is not None]


def clean_address(addr):
    return addr[2:].lower() if addr.startswith("0x") or addr.startswith("0X") else addr.lower()


def pick_broker(receiver_id):
    """Deterministically route a cross-shard tx through one of the global broker
    accounts (BROKER_IDS, replicated in every shard). Spreading by receiver id
    mirrors BrokerChain's broker assignment and stays reproducible across the
    distributed shard processes (Python's str hash is per-process salted)."""
    if not BROKER_IDS:
        return "broker_0"
    try:
        h = int(receiver_id)
    except (TypeError, ValueError):
        h = sum(ord(c) for c in str(receiver_id))
    return BROKER_IDS[h % len(BROKER_IDS)]


def route_transaction(
    tx, sender_id, receiver_id, group0_senders, node_to_group,
    cross_shard_tx_pool, intra_transaction_pool, mempool, batch_counter,
    total_transactions, cross_shard_transactions_cnt, cross_communication, pool_lock, OTHER_SHARD_IPS,
    useBroker, brokerchain=False
):
    if brokerchain:
        # --- BrokerChain baseline (Huang et al., INFOCOM'22) ----------------
        # A cross-shard transfer A->B is settled as TWO independent intra-shard
        # transactions through a broker account replicated in every shard:
        # leg1 (A -> broker) in the sender shard and leg2 (broker -> B) in the
        # receiver shard. There is no atomic cross-shard commit and no blocking
        # cross-shard ACK -- the cost is (i) 2x intra-shard tx volume and (ii)
        # one non-blocking inter-shard hop to hand leg2 to the destination shard.
        #
        # Modeled at the SAME sender-side abstraction as the relay baseline
        # below: legs are added to this shard's block load (mempool) and the net
        # A->B balance transition is applied once by the caller's update_val_trie
        # (A->broker->B nets to A->B; brokers carry standing liquidity). We do
        # NOT implement BrokerChain's CLPA re-partitioning -- the account->shard
        # partition is held fixed (identical to HSTAR), so the comparison
        # isolates the cross-shard MECHANISM, not the partitioner.
        if str(receiver_id) in group0_senders:
            # Genuinely intra-shard: one ordinary intra-shard transaction.
            mempool.append(tx)
            broadcast_tx_to_shard(tx)
            intra_transaction_pool.append(tx)
            total_transactions += 1
        else:
            # Cross-shard (Stage 3 / A1): leg1 (A->broker) settles locally in the
            # SENDER shard; leg2 (broker->B) is relayed to B's shard over the REAL
            # cross-shard path -- the same batched cross_send_transaction + bounded
            # ACK wait that "ours" pays -- instead of a time.sleep abstraction. So
            # the broker arm no longer escapes the cross-shard network/ACK cost.
            # Balance stays net A->B applied once by the caller (brokers carry
            # standing liquidity); this assumes the non-merged path (the broker arm
            # runs HSTAR_MERGED=0) -- destination-side leg2 execution is A2 (future).
            # Legs inherit the original tx's offered-arrival time so latency is
            # measured from when the logical tx was offered.
            amount = tx.get("a")
            broker = pick_broker(receiver_id)
            leg1 = {"i": tx.get("i"), "s": str(sender_id), "r": broker,
                    "a": amount, "t": tx.get("t")}
            leg2 = {"i": tx.get("i"), "s": broker, "r": str(receiver_id),
                    "a": amount, "t": tx.get("t")}
            if broker_count_legs_logical:
                # leg2 stays in the block as REAL load but is tagged so create_block
                # does not count it as a separate committed logical tx / latency
                # sample -> a cross-shard transfer = ONE committed tx (leg1),
                # comparable to the other arms (see config.broker_count_legs_logical).
                leg2["_leg2"] = 1

            # leg1: committed in this (sender) shard.
            mempool.append(leg1)
            broadcast_tx_to_shard(leg1)
            intra_transaction_pool.append(leg1)
            total_transactions += 1

            # leg2: relayed to the receiver shard over the real cross-shard path.
            sender_shard_index = node_to_group.get(str(sender_id))
            receiver_shard_index = node_to_group.get(str(receiver_id))
            if receiver_shard_index is None:
                receiver_shard_index = random.choice(list(set(node_to_group.values())))
            cross_shard_tx_pool[receiver_shard_index].append(leg2)
            total_transactions += 1            # BrokerChain's 2x tx-volume cost
            cross_shard_transactions_cnt += 1  # logical cross-shard tx (for ratio)

            if len(cross_shard_tx_pool[receiver_shard_index]) >= BATCH_SIZE - 1 or (
                len(cross_shard_tx_pool[receiver_shard_index]) >= BATCH_SIZE and BATCH_SIZE == 1):
                with pool_lock:
                    batch_counter[sender_shard_index][receiver_shard_index] += 1
                    batch_id = batch_counter[sender_shard_index][receiver_shard_index]
                    batched_tx = cross_shard_tx_pool[receiver_shard_index][:BATCH_SIZE]
                    # Faithful split relay (merged mode): leg2 (broker->B) executes in
                    # B's shard -- exactly like Monoxide's deposit -- so it is NOT committed
                    # here on the sender; only relayed. The destination's in-process
                    # receiver ingests it and bears the deposit-side trie + block cost
                    # (client.py incoming_cross path). In the legacy non-merged mode leg2
                    # stays on the sender (the old behaviour that DOUBLE-LOADED the source
                    # shard and made BrokerChain artificially the slowest -- merged=0 only).
                    if not merged_mode:
                        mempool.extend(batched_tx)
                    cross_shard_tx_pool[receiver_shard_index] = cross_shard_tx_pool[receiver_shard_index][BATCH_SIZE:]
                    cross_communication += 1
                # Network send + bounded ACK wait OUTSIDE pool_lock (snapshot).
                cross_send_transaction(
                    batched_tx, receiver_shard_index, batch_id, OTHER_SHARD_IPS
                )


    elif useBroker:
        # Legacy "all-local" workload (HSTAR_MODE=intra): keep every accepted
        # sender tx local to the shard, ignoring shard boundaries, so there is no
        # cross-shard traffic or ACK wait. This is NOT BrokerChain (that is the
        # brokerchain branch above) -- it is an intra-shard-only workload.
        mempool.append(tx)
        broadcast_tx_to_shard(tx)
        intra_transaction_pool.append(tx)
        total_transactions += 1
        time.sleep(Cross_shard_Network_Congession_Delay * 0.01)

    else:
        if str(receiver_id) in group0_senders:
            mempool.append(tx)
            broadcast_tx_to_shard(tx)
            intra_transaction_pool.append(tx)
            total_transactions += 1
        else:
            sender_shard_index = node_to_group.get(str(sender_id))
            receiver_shard_index = node_to_group.get(str(receiver_id))
            if receiver_shard_index is None:
                receiver_shard_index = random.choice(list(set(node_to_group.values())))
    
            cross_shard_tx_pool[receiver_shard_index].append(tx)
            cross_shard_transactions_cnt += 1
            total_transactions += 1
    
            if len(cross_shard_tx_pool[receiver_shard_index]) >= BATCH_SIZE - 1 or (
                len(cross_shard_tx_pool[receiver_shard_index]) >= BATCH_SIZE and BATCH_SIZE == 1):
                with pool_lock:
                    batch_counter[sender_shard_index][receiver_shard_index] += 1
                    batch_id = batch_counter[sender_shard_index][receiver_shard_index]
                    batched_tx = cross_shard_tx_pool[receiver_shard_index][:BATCH_SIZE]
                    mempool.extend(batched_tx)
                    cross_shard_tx_pool[receiver_shard_index] = cross_shard_tx_pool[receiver_shard_index][BATCH_SIZE:]
                    cross_communication += 1
                # Network send + bounded ACK wait OUTSIDE pool_lock: a slow or
                # dropped cross-shard ACK must not block block production (which
                # also acquires pool_lock). batched_tx is a local snapshot.
                cross_send_transaction(
                    batched_tx, receiver_shard_index, batch_id, OTHER_SHARD_IPS
                )

    return total_transactions, cross_shard_transactions_cnt, cross_communication
    
def route_transaction_subshard(
    tx, sender_id, receiver_id, group0_senders, node_to_group,
    cross_shard_tx_pool, intra_transaction_pool, batch_counter,
    total_transactions, cross_shard_transactions_cnt, cross_communication, pool_lock, OTHER_SHARD_IPS
):
    if str(receiver_id) in group0_senders:
        broadcast_tx_to_shard(tx)
        intra_transaction_pool.append(tx)
        total_transactions += 1
    else:
        sender_shard_index = node_to_group.get(str(sender_id))
        receiver_shard_index = node_to_group.get(str(receiver_id))
        if receiver_shard_index is None:
            receiver_shard_index = random.choice(list(set(node_to_group.values())))

        cross_shard_tx_pool[receiver_shard_index].append(tx)
        cross_shard_transactions_cnt += 1
        total_transactions += 1

        if len(cross_shard_tx_pool[receiver_shard_index]) >= BATCH_SIZE - 1 or (
            len(cross_shard_tx_pool[receiver_shard_index]) >= BATCH_SIZE and BATCH_SIZE == 1):
            with pool_lock:
                batch_counter[sender_shard_index][receiver_shard_index] += 1
                batch_id = batch_counter[sender_shard_index][receiver_shard_index]
                batched_tx = cross_shard_tx_pool[receiver_shard_index][:BATCH_SIZE]
                cross_shard_tx_pool[receiver_shard_index] = cross_shard_tx_pool[receiver_shard_index][BATCH_SIZE:]
                cross_communication += 1
            # Network send + bounded ACK wait OUTSIDE pool_lock (see above).
            cross_send_transaction(
                batched_tx, receiver_shard_index, batch_id, OTHER_SHARD_IPS
            )

    return total_transactions, cross_shard_transactions_cnt, cross_communication


def print_summary(
    start_time, total_transactions, total_latency,
    blockchain, cnt_val, cnt_proxy, cnt_world, cnt_block,
    cross_shard_transactions_cnt, cross_communication, new_node
):
    end_time = time.time()
    total_time = end_time - start_time

    print(f"Latency: {total_time}")

    # shard_tps, block_generated, total_tx = blockchain.calculate_tps(start_time)
    # print(f"Average tx latency : {total_latency / total_tx} (Time: {total_latency}, Tx: {total_tx})")
    print(f"----------------------------------------------")
    print(f"Val lookup: {cnt_val}, Proxy lookup: {cnt_proxy}, World lookup: {cnt_world}")
    print(f"New node: {new_node}")
    # print(f"Number of block in this shard: {block_generated}")
    # print(f"TPS (processed in blockchain): {shard_tps:.2f}")

    # with open("result.txt", "a") as f:
    #     fcntl.flock(f, fcntl.LOCK_EX)
    #     f.write(f"Batch size : {BATCH_SIZE}, Tx per Block : {TX_PER_BLOCK}, Tx Rate : {Transaction_Rate}, Total Tx : {Total_tx}, CTx delay : {Cross_shard_Network_Congession_Delay}, Hotness Threshold : {hotnessThreshold}\n")
    #     f.write(f"Average tx latency : {total_latency / total_tx} (Time: {total_latency}, Tx: {total_tx})\n")
    #     f.write(f"Number of block in this shard: {block_generated}, Cross Communication: {cross_communication}\n")
    #     f.write(f"TPS (processed in blockchain): {shard_tps:.2f}\n\n")
    #     fcntl.flock(f, fcntl.LOCK_UN)

    if total_transactions > 0:
        cross_shard_ratio = cross_shard_transactions_cnt / total_transactions
        print(f"Cross-communication count: {cross_communication} ({cross_communication / total_transactions})")
        print(f"Cross-shard Ratio: {cross_shard_ratio:.2f} ({cross_shard_transactions_cnt}/{total_transactions})")
