import argparse

def create_parser():
    """Create and return the argument parser."""
    parser = argparse.ArgumentParser(description="Transaction Processing Script")
    # parser.add_argument('--target_shard', type=int, default=1, help='Machine-specific target_shard value')
    parser.add_argument('--shard_index', type=int, default=0, help='Specify shard index number for choosing nodes from the "x_shards.json" file')
    parser.add_argument('--tmpt', type=int, default=0, help='Set to 1 to enable tMPT; 0 to disable (default: 0)')
    # Clearer successor to --tmpt/--monoxide: name the state-trie structure directly.
    parser.add_argument('--trie', dest='trie_model', choices=['empt', 'tmpt', 'full'], default=None,
                        help="State-trie structure: 'empt' (3-tier layered eMPT, ours), "
                             "'tmpt' (trimmed 2-tier), 'full' (regular single-layer MPT). "
                             "Overrides --tmpt/--monoxide; if omitted, derived from them.")

    parser.add_argument('--hotResTech', dest='hotResTech', action='store_true', help='Enable hot resolution technique')
    parser.add_argument('--no-hotResTech', dest='hotResTech', action='store_false', help='Disable hot resolution technique')
    parser.set_defaults(hotResTech=True)

    
    parser.add_argument('--parallelReconf', dest='parallelReconf', action='store_true', help='Enable parallel reconfiguration')
    parser.add_argument('--no-parallelReconf', dest='parallelReconf', action='store_false', help='Disable parallel reconfiguration')
    parser.set_defaults(parallelReconf=True)  # Default is True
    
    # Legacy "all-local" intra-shard-only workload (HSTAR_MODE=intra). NOTE: this
    # is NOT BrokerChain -- it keeps every tx local to the shard. Use --brokerchain
    # for the BrokerChain baseline.
    parser.add_argument('--useBroker', dest='useBroker', action='store_true', help='Enable legacy all-local (intra-only) workload')
    parser.add_argument('--no-useBroker', dest='useBroker', action='store_false', help='Disable legacy all-local workload')
    parser.set_defaults(useBroker=True)

    # BrokerChain baseline (Huang et al., INFOCOM'22): settle each cross-shard tx
    # as two intra-shard legs through a replicated broker account.
    parser.add_argument('--brokerchain', dest='brokerchain', action='store_true', help='Enable the BrokerChain broker-account cross-shard baseline')
    parser.add_argument('--no-brokerchain', dest='brokerchain', action='store_false', help='Disable the BrokerChain baseline')
    parser.set_defaults(brokerchain=False)

    # Monoxide baseline (Wang & Wang, NSDI'19): relay / eventual-atomicity cross-shard
    # transfers (withdraw on source, deposit on destination -- needs HSTAR_MERGED=1)
    # over a single-layer full-state MPT (no trimmed/proxy cache tier, so every lookup
    # is charged the full-state modeled depth via the disclosed cost model in
    # mytrie/utils.py -- a real log16(population) cost, not an injected sleep) with no
    # adaptive hot-shard splitting. Distinct from StateTrie (3-tier) and tMPT (2-tier).
    parser.add_argument('--monoxide', dest='monoxide', action='store_true', help='Enable the Monoxide relay + single-layer-MPT baseline (use with --no-useBroker --no-hotResTech and HSTAR_MERGED=1)')
    parser.add_argument('--no-monoxide', dest='monoxide', action='store_false', help='Disable the Monoxide baseline')
    parser.set_defaults(monoxide=False)

    # Phase 2: predictive (forecast) hot-shard split trigger vs the reactive baseline.
    parser.add_argument('--forecast', dest='forecast', action='store_true', help='Use the predictive (forecast) split trigger')
    parser.add_argument('--no-forecast', dest='forecast', action='store_false', help='Use the reactive split trigger (baseline)')
    parser.set_defaults(forecast=False)
    parser.add_argument('--lead', type=int, default=None, help='Forecast lead time k (blocks ahead) for the predictive trigger')

    # Oracle split test (diagnostic). Which forecaster feeds the predictive split trigger
    # when --forecast is set. 'holt' = the deployed causal Holt smoother (predictor.py).
    # 'oracle' = the TRUE future relative-hotness (T_hat) read `lead` windows ahead straight
    # from the trace -- a PERFECT predictor, the headroom CEILING. It answers the branch-
    # deciding question: does knowing the future help THIS split action at all? oracle >> reactive
    # => forecaster is the bug (fix it); oracle ~= reactive => lead time is worthless (pivot to
    # hardened reactive); oracle < reactive => the split action itself is too costly to do early.
    # Peeks at the future -> diagnostic only, NOT a deployable policy.
    parser.add_argument('--split_forecaster', dest='split_forecaster',
                        choices=['holt', 'oracle'], default='holt',
                        help="Forecaster feeding the predictive split trigger (requires --forecast): "
                             "'holt' (deployed causal smoother) or 'oracle' (true future T_hat from the "
                             "trace = headroom ceiling, diagnostic only).")

    # H1 control knob: by default the split trigger needs 1 consecutive crossing
    # under --forecast and 3 under the reactive baseline. That asymmetry confounds
    # "forecast beats reactive" (forecast also gets to split sooner just by needing
    # fewer confirmations). Set --split_confirm equal across both arms to isolate
    # the predictive signal. None (default) preserves the original per-arm values.
    parser.add_argument('--split_confirm', type=int, default=None, help='Override the consecutive-crossing confirmation count before a hot split (default: 1 for --forecast, 3 for reactive). Set equal across arms to isolate the forecast effect.')

    # PreCache: predictive hot-account cache policy for the eMPT proxy tier. Picks how the
    # proxy refresh RANKS world-trie accounts for promotion. 'frequency' = reactive
    # baseline (unchanged). ewma/holt/ar = causal per-account forecasts; gbt = trained
    # Phase-1 model (best-effort, falls back to ar); oracle = true next-window count
    # (headroom CEILING, diagnostic only). Default None => use config/env HSTAR_CACHE_POLICY.
    parser.add_argument('--cache-policy', dest='cache_policy',
                        choices=['frequency', 'ewma', 'holt', 'ar', 'gbt', 'oracle'],
                        default=None,
                        help="Hot-cache ranking policy (default 'frequency' = reactive baseline). "
                             "ewma/holt/ar/gbt = predictive; oracle = future-peeking headroom ceiling.")
    parser.add_argument('--cache-blend-w', dest='cache_blend_w', type=float, default=None,
                        help='Blend weight (0..1) mixing the predictive score with normalized frequency. 0 = pure policy.')
    parser.add_argument('--cache-refresh-blocks', dest='cache_refresh_blocks', type=int, default=None,
                        help='Refresh the hot cache every N blocks (activates the cache within short runs). 0 = off.')
    parser.add_argument('--cache-history', dest='cache_history', type=int, default=None,
                        help='Per-account history ring-buffer length W for the forecast policies.')

    return parser
