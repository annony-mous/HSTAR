# networking/cross_shard.py

import socket
import json
import time

from blockchain.hashing import get_merkle_root
from config import (
    Cross_shard_Network_Congession_Delay,
    LEADER_PORT_FOR_BATCH_RCV,
    ack_timeout,
    ack_retries,
    wait_for_batch_ack,
)


def cross_send_transaction(batch, receiver_shard, id, OTHER_SHARD_IPS):
    """Send a cross-shard batch, optionally waiting for the receiver leader's ACK.

    When HSTAR_WAIT_FOR_BATCH_ACK is true, returns True iff the receiver ACKed
    THIS batch (matched by id) within the deadline, else False. When it is
    false, returns True once the UDP datagram is handed to the kernel.

    One UDP socket both sends the batch and receives the ACK: the receiver
    replies to the datagram's source address (this socket's ephemeral port), so
    there is no fixed ACK port to bind and therefore no need to serialize sends
    across a node's threads. Every call uses its own socket, so a node's main
    and sub-shard sender threads run fully concurrently -- which is what keeps a
    hot shard's ACKs arriving in time instead of timing out. The wait is bounded
    by an absolute deadline and the ACK id is matched to this batch's id so a
    late/stray datagram cannot end the wait early or be mistaken for our ACK.
    """

    # Calculate the Merkle root of the batch
    merkle_root = get_merkle_root(batch)
    batch_with_merkle_root = {"B": batch, "MR": merkle_root, "I": id}
    # receiver_shard - 1 -> karon OTHER_SHARD_IPS list e nij shard er IP nai
    receiver_shard_ip = OTHER_SHARD_IPS[receiver_shard - 1]

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)  # Increase send buffer size
        try:
            transaction_batch = json.dumps(batch_with_merkle_root)
            # incorporate some time as network congestion
            time.sleep(Cross_shard_Network_Congession_Delay)
            # First sendto auto-binds this socket to an ephemeral port; the
            # receiver replies there, so we receive the ACK on this same socket.
            sock.sendto(transaction_batch.encode(), (receiver_shard_ip, LEADER_PORT_FOR_BATCH_RCV))
        except Exception as e:
            print(f"Error sending transaction batch: {str(e)}")
            return False

        if not wait_for_batch_ack:
            return True

        # Wait for THIS batch's ACK, bounded by an absolute deadline.
        attempts = max(1, ack_retries)
        deadline = time.monotonic() + ack_timeout * attempts
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print(f"Batch: Timeout for ACK after {attempts} attempt(s)")
                return False
            sock.settimeout(remaining)
            try:
                data, addr = sock.recvfrom(1024)
            except socket.timeout:
                print(f"Batch: Timeout for ACK after {attempts} attempt(s)")
                return False
            except (ConnectionResetError, OSError):
                # A send to a receiver that is briefly down can surface here as an
                # ICMP port-unreachable (e.g. Windows WinError 10054). Treat it as
                # "no ACK yet" and keep waiting until the bounded deadline.
                continue

            if not data:
                continue
            ack_message = data.decode().strip()

            if not ack_message.startswith("Batch received"):
                print("BLock invalid!")
                return False  # Invalid block

            try:
                ack_id = int(ack_message.split(":")[1].strip())
            except (ValueError, IndexError):
                print(f"Invalid batch ID format in message: '{ack_message}'")
                continue

            if ack_id == id:
                return True
            # Otherwise a stray/late datagram -> keep waiting (bounded by deadline).
