# HSTAR

Reference implementation of **HSTAR: Hot-Shard Resolution and Layered Trie-Aware
Reconfiguration for Scalable Blockchain**.

HSTAR is a trace-driven blockchain sharding testbed. It replays an Ethereum
transaction trace across one process per shard, keeps per-shard state in a
three-tier enhanced Merkle Patricia Trie (local / proxy / world), detects shards
that become hot, and resolves them by splitting the shard and reconfiguring
validators and state at epoch boundaries. The same code base implements the
baselines used in the paper (single-layer MPT with relay cross-shard transfers,
trimmed two-tier MPT, and a broker-account cross-shard baseline with CLPA
re-partitioning), selectable by command-line flags.

The simulator uses `fcntl` file locking and one OS process per shard, so it runs
on Linux (single machine or a cluster). It is not intended for Windows.

## Layout

```
client.py            leader/orchestrator: replays the trace, routes transactions,
                     computes hotness, triggers splits and reconfiguration
server.py            validator-node servers: batch/block receipt, Merkle-root
                     verification, cross-shard receive, reconfiguration signalling
config.py            all tunable parameters (also settable via HSTAR_* env vars)
clpa.py              constrained label propagation re-partitioning (BrokerChain arm)
cache_predictor.py   predictive hot-account cache policies for the proxy tier
predictor.py         online Holt forecaster for the predictive split trigger
blockchain/          block creation, chain, hashing and Merkle roots
mytrie/              layered eMPT: trie nodes, tiered lookup, reconfiguration
networking/          intra-shard and cross-shard transports (UDP)
helper/              environment init, trace batch reading, transaction routing
utils/               CLI flags, partition helpers, host-IP helpers
```

## Requirements

Python 3.9+ and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Inputs

Three files, whose locations are set by `HSTAR_TRACE`, `HSTAR_PARTITION_JSON` and
`HSTAR_ID2ADDR` (defaults in `config.py` point at `data/`):

1. **Transaction trace** (CSV, one row per transaction, with a header):

   ```
   sender,receiver,transaction_value
   7965475,21,0
   ```

   Sender and receiver are integer account ids; the value is an integer in wei.
   The paper replays the last 2M transactions of an Ethereum trace.

2. **Account-to-shard partition** (JSON), one entry per shard. Each key is an
   account id and its value lists the other account ids in that shard:

   ```json
   {"12": [7, 44, 91], "5": [3, 18, 76]}
   ```

   The paper uses a GraphSAGE partition; any partition in this format works.

3. **Id-to-address map** (JSON) mapping the numeric account ids used in the trace
   to account addresses: `{"12": "0xabc...", "5": "0xdef..."}`.

## Running

One `client.py` and one `server.py` per shard, with `--shard_index` set to that
shard's index and `HSTAR_SHARD_IPS_JSON` listing every shard host in index order.
Each host must appear under the address it reports for itself, that is
`socket.gethostbyname(socket.gethostname())` (or its public IP when
`HSTAR_USE_GLOBAL_IP=1`), because a shard recognises its own entry in that list
and treats the remaining entries as the other shards.

For a 4-shard run on hosts `10.0.0.1 .. 10.0.0.4`, on host *i*:

```bash
export HSTAR_SHARD_IPS_JSON='["10.0.0.1","10.0.0.2","10.0.0.3","10.0.0.4"]'
export HSTAR_TRACE=data/transactions.csv
export HSTAR_PARTITION_JSON=data/4_shards.json
export HSTAR_ID2ADDR=data/id_to_address.json
export HSTAR_OUTPUT_DIR=runs/hstar_4shard

python server.py &
python client.py --shard_index i
```

With `HSTAR_MERGED=1` the validator, cross-shard receiver and reconfiguration
threads run inside `client.py`, and `server.py` is not started separately.

### Arms

```bash
# HSTAR (layered eMPT + hot-shard resolution)
python client.py --shard_index i --trie empt --hotResTech --parallelReconf --no-useBroker

# Single-layer MPT with relay cross-shard transfers, no hot-shard splitting
HSTAR_MERGED=1 python client.py --shard_index i --monoxide --no-useBroker --no-hotResTech

# Trimmed two-tier MPT
python client.py --shard_index i --trie tmpt --no-useBroker --no-hotResTech

# Broker-account cross-shard baseline (add HSTAR_CLPA=1 for CLPA re-partitioning)
python client.py --shard_index i --brokerchain --no-useBroker --no-hotResTech

# Predictive split trigger instead of the reactive one
python client.py --shard_index i --forecast --lead 10
```

`python client.py --help` lists every flag.

### Frequently used environment variables

| Variable | Meaning |
| --- | --- |
| `HSTAR_TX_RATE` | offered transaction arrival rate (tx/s) |
| `HSTAR_TOTAL_TX` | number of transactions to replay |
| `HSTAR_EPOCH_LENGTH`, `HSTAR_WORLD_LENGTH` | blocks per epoch, blocks per world-trie refresh |
| `HSTAR_HOTNESS_THRESHOLD`, `HSTAR_ALPHA` | hot-shard trigger threshold and hotness-score weight |
| `HSTAR_STATE_TAU`, `HSTAR_RECONF_TAU` | modeled per-node state-access and reconfiguration-sync costs |
| `HSTAR_VAL_CACHE_SIZE`, `HSTAR_HOT_CACHE_SIZE` | local-trie and hot-account cache sizes |
| `HSTAR_MERGED` | run validator/receiver threads inside `client.py` |
| `HSTAR_LOG_HOTNESS`, `HSTAR_LOG_EPOCH` | enable the per-block and per-epoch time-series logs |
| `HSTAR_OUTPUT_DIR` | directory for the run's output files |

`config.py` documents the full set. Stable per-machine settings can go in an
optional `config_local.py` next to `config.py`, which overrides the defaults.

## Output

Every shard process appends to shared files in `HSTAR_OUTPUT_DIR`:

- `result.txt` — per-shard committed transactions, latency, block counts,
  cross-shard counts, state-read cost, reconfiguration times, and (when the
  time-series logs are enabled) per-epoch throughput samples.
- `result_pool.txt` — pending-pool samples over time, per shard and sub-shard.
- `result_hotness.txt` — hotness score per shard over time, with split markers.

Throughput, latency, cross-shard ratio, state-read and reconfiguration-cost
numbers are computed from these files after a run.

## License

MIT. See [LICENSE](LICENSE).
