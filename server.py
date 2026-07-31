import socket
import threading
import time
import hashlib
import json

from utils import (
    get_local_ip, 
    get_global_ip,
)

from config import (
    SHARD_IPS,
    LEADER_PORT_FOR_BATCH_RCV,
    LEADER_PORT_FOR_ACK_RCV,
    cross_rcvbuf_bytes,
    cross_debug,
    cross_recv_threads,
    RECONF_SENDING_PORT,
    RECONF_ACK_RECEIVE_PORT,
    RECONF_INFORM_LOCAL,
    BASE_PORT,
    BLOCK_RCV_PORT,
    CROSS_SHARD_PORT,
    VALIDATORS,
    Local_Host,
    Any_Host,
    USE_GLOBAL_IP,
)

from blockchain import (
    hash_string, 
    hash_dict,
    get_merkle_root,
)

MY_IP = get_global_ip() if USE_GLOBAL_IP else get_local_ip()
OTHER_SHARD_IPS = [ip for ip in SHARD_IPS if ip != MY_IP]  # Exclude MY_IP


cross_shard_tx_count = 0

# List to store cross-shard transactions
cross_shard_transactions = []

lock = threading.Lock()


def verify_transaction_batch(batch):
    """Verify the batch of transactions by checking the Merkle root."""
    
    # Extract the Merkle root from the received batch
    received_merkle_root = batch.get('MR')  
    transactions = batch.get('B')
    
    if not received_merkle_root or not transactions:
        print("Invalid batch: Missing transactions or Merkle root.")
        return False
    
    # Recompute the Merkle root from the transactions
    recomputed_merkle_root = get_merkle_root(transactions)
    
    # print(recomputed_merkle_root)
    
    # Compare the recomputed Merkle root with the received Merkle root
    if recomputed_merkle_root == received_merkle_root:
        if cross_debug:
            print("Batch verification successful. Merkle roots match.")
        return True
    else:
        print("Batch verification failed. Merkle roots do not match.")
        return False


# -------------------------- Validator Node Server ----------------------------
def node_server(validator):
    global cross_shard_tx_count
    validator_port = BASE_PORT + validator

    '''
        - server for receiving intra_shard tx and block
    '''

    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        server.bind((Any_Host, validator_port))  # Bind each server to a unique port
        print(f'Validator {validator} listening on {Any_Host}:{validator_port}')

    except OSError as e:
        print(f"Error binding to port {validator_port}: {e}")
        return

    while True:
        try:
            data, addr = server.recvfrom(1024)
            # print(data)
            if data:
                data_str = data.decode()
                data_json = json.loads(data_str)
                '''
                jodi Tx (either intra or cross) receive kore tahole, response pathanor kicu nai
                '''
                if"Tx:" in data_json:
                    sender_ip = addr[0]
                    sender_shard_id = OTHER_SHARD_IPS.index(sender_ip) if sender_ip in OTHER_SHARD_IPS else -1
                    # print(data_str)

                    '''
                    Target: Other shard er tx gula process korbe
                    --------------------------------------------
                    condition: sender_shard_id != -1
                    ei condition deya jeno unknown kono shard asle handle kore (in case)
                    '''
                    
                    if sender_shard_id != -1:  
                        transaction = data.decode()  # Get the transaction data
                        with lock:
                            cross_shard_tx_count += 1
                            cross_shard_transactions.append(transaction)  # Store the transaction
                        # print(f'Node {node_id} received CTx from Shard {sender_shard_id}: {data.decode()}')
                
                # jodi block (cross-shard er jonne broadcast) receive kore tahole response pathabe 
                elif "Block" in data_json:
                    sender_ip = addr[0]
                    ack = "Block received"
                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
                        try:
                            client.sendto(ack.encode(), (Local_Host, BLOCK_RCV_PORT))
                            print(f"Sent block ack from Server - {Local_Host}: {BLOCK_RCV_PORT}")

                        except Exception as e:
                            print(f"Error sending block to Shard : {e}")

            else:
                print("Data is not valid!")

        except Exception as e:
            print(f'Error on Node {validator}: {str(e)}')
            break

    server.close()
    print(f'Validator Node {validator} shutting down.')

# -------------------------- Batch Handling Server ----------------------------
def batch_handling(on_batch=None):
        
    """
        - This server handles incoming batches from other shards.
        - When another shard sends a batch to this shard, it verifies the batch and sends back an acknowledgment.
        - In this context, this shard acts as the **receiver**, and the other shard acts as the **sender**.
        - Do not confuse this with the batch sending function in "networking/cross_shard.py".
        - That function is responsible for sending a batch to another shard, not receiving one.
    """


    server_cross = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server_cross.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        # Larger kernel datagram backlog so the receiver can absorb cross-shard
        # bursts instead of silently dropping them (which the sender then sees as
        # an ACK timeout). May be clamped by net.core.rmem_max.
        server_cross.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, cross_rcvbuf_bytes)
    except OSError:
        pass  # not fatal if the kernel rejects/clamps the requested size
    try:
        server_cross.bind((Any_Host, LEADER_PORT_FOR_BATCH_RCV))  # Bind each server to a unique port
        workers = max(1, cross_recv_threads)
        print(f'Leader listening on {Any_Host}:{LEADER_PORT_FOR_BATCH_RCV} ({workers} workers)')

    except OSError as e:
        print(f"Error binding to (Leader) port {LEADER_PORT_FOR_BATCH_RCV}: {e}")
        return

    def _serve():
        # One receive loop; `workers` of these run concurrently on the SAME UDP
        # socket so a hot shard's bursts are verified+ACKed in parallel rather
        # than one-at-a-time (the cause of the residual ACK timeouts). recvfrom
        # on a shared UDP socket is safe: the kernel hands each datagram to one
        # worker. Per-datagram errors are isolated and the loop continues -- the
        # old single loop `break`-ed on ANY exception, permanently killing batch
        # handling for the whole shard.
        while True:
            try:
                # 65535 (not 1024): a batch of BATCH_SIZE tx serializes well past
                # 1 KB, and UDP silently DROPS bytes beyond the recv buffer, which
                # would truncate the JSON -> decode failure -> no ACK -> sender
                # timeout. Size the buffer for the largest datagram we ever send.
                data, addr = server_cross.recvfrom(65535)
            except OSError:
                return  # socket closed -> stop this worker
            try:
                if addr[0] == MY_IP:
                    continue
                if not data:
                    print("Data is not valid!")
                    continue
                try:
                    data_json = json.loads(data.decode())
                except json.JSONDecodeError as e:
                    print(f"Error decodin JSON: {e}")
                    continue

                if "B" in data_json and verify_transaction_batch(data_json):
                    if cross_debug:
                        print("Batch Valid!")
                    batch_id = data_json.get('I')  # I = ID
                    # Merged mode (Stage 1): hand the verified cross-shard legs to the
                    # state-owning client so the DESTINATION shard applies them
                    # (deposit + block load). on_batch is None in standalone server.py.
                    if on_batch is not None:
                        try:
                            on_batch(data_json.get('B', []))
                        except Exception as e:
                            print(f"Error ingesting cross-shard batch: {e}")
                    ack = f"Batch received: {batch_id}"
                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
                        try:
                            # Reply to the sender's actual socket (addr), not a
                            # fixed port -- lets each sender use its own ephemeral
                            # socket and send concurrently (no ACK-port lock).
                            client.sendto(ack.encode(), addr)
                            if cross_debug:
                                print(f"Sent batch ack to {addr}")
                        except Exception as e:
                            print(f"Error sending batch to Shard : {e}")
            except Exception as e:
                print(f'Error on Leader Node: {str(e)}')
                # keep serving; a transient error must not kill the worker

    threads = [threading.Thread(target=_serve, daemon=True) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    server_cross.close()
    print(f'Leader node shutting down.')


# -------------------------- Reconfiguration Receiver -------------------------
def receiveReconfInfo():
    """
    Listens for reconfiguration start notifications from shard leaders.
    Upon receiving a valid message, sends an acknowledgment back to the sender.
    """
    BUFFER_SIZE = 1024
    VALID_MESSAGE = "Reconfiguration started"
    ACK_MESSAGE = "ACK: Reconfiguration received".encode('utf-8')

    # Create UDP socket
    serverReceiverFromFirstShard = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    
    try:
        serverReceiverFromFirstShard.bind((Any_Host, RECONF_SENDING_PORT))
        print(f'Listening for the reconf from {Any_Host}:{RECONF_SENDING_PORT}')

    except OSError as e:
        print(f"Error binding to (Leader) port {RECONF_SENDING_PORT}: {e}")
        return
    

    print(f"[INFO] Listening for reconfiguration messages on port {RECONF_SENDING_PORT}...")

    while True:
        print("I am here!")
        try:
            # Receive message
            data, addr = serverReceiverFromFirstShard.recvfrom(BUFFER_SIZE)
            
            print(f"Received data : {data}")
            message = data.decode('utf-8').strip()
            # time.sleep(2)
            print(f"Extracted message: {message}")
            # time.sleep(2)

            # Validate the message
            if message == VALID_MESSAGE:
                
                print(f"[INFO] Valid reconfiguration signal received from {addr}")
                # time.sleep(5)
                
                # Send acknowledgment back to that leader
                serverReceiverFromFirstShard.sendto(ACK_MESSAGE, (addr[0], RECONF_ACK_RECEIVE_PORT))
                # time.sleep(5)
                
                '''
                    - Now we have to send the information to it's client 
                    - I mean to stop accepting the new transactions, we need to update the "stop_event" to stop it.
                '''
                MSG_FOR_OWN_CLIENT = "Reconf started from Reconf committee. Stop accepting new tx!"
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as serverSenderInformOwnClient:
                    try:
                        serverSenderInformOwnClient.sendto(MSG_FOR_OWN_CLIENT.encode(), (Local_Host, RECONF_INFORM_LOCAL))
                        print(f"Inform reconf info from Server - {Local_Host}: {RECONF_INFORM_LOCAL}")

                    except Exception as e:
                        print(f"Error sending reconf info to Shard : {e}")

                
            else:
                print(f"[WARNING] Ignoring unexpected message from {addr}: {message}")

        except Exception as e:
            print(f"[ERROR] Error while receiving message: {e}")





def start_server_threads(on_batch=None):
    """Start the validator, cross-shard-receiver, and reconf-receiver threads as
    daemons and RETURN immediately (no blocking loop). Used when client.py runs the
    server in-process (merged mode, config.merged_mode). on_batch(transactions) is
    invoked for each verified cross-shard batch so the state-owning client applies
    the destination-side legs."""
    for validator in range(VALIDATORS):
        threading.Thread(target=node_server, args=(validator,), daemon=True).start()
    threading.Thread(target=batch_handling, kwargs={"on_batch": on_batch}, daemon=True).start()
    threading.Thread(target=receiveReconfInfo, daemon=True).start()


def start_nodes():
    threads = []
    for validator in range(VALIDATORS):
        thread = threading.Thread(target=node_server, args=(validator,))
        thread.daemon = True
        thread.start()
        threads.append(thread)

    # Start sending cross-shard tx count
    threading.Thread(target=batch_handling, daemon=True).start()
    
    # Start reconfiguration listener
    threading.Thread(target=receiveReconfInfo, daemon=True).start()

    time.sleep(2)

    try:
        while True:
            time.sleep(5)
            with lock:
                print(f'Total Cross-Shard Transactions so far: {cross_shard_tx_count}')
    except KeyboardInterrupt:
        print("Stopping servers...")

    for thread in threads:
        thread.join()
    print("All nodes stopped.")

if __name__ == "__main__":
    start_nodes()