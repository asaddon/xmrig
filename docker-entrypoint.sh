#!/bin/sh
set -e

# If the command passed is 'xmrig', shift it away to process arguments
if [ "$1" = "xmrig" ]; then
    shift
fi

# If direct flags or arguments are supplied, pass them straight to xmrig
if [ $# -gt 0 ]; then
    exec /usr/local/bin/xmrig "$@"
fi

CONFIG_FILE="${CONFIG_FILE:-/xmrig/config.json}"

# Check if the user already specified -c / --config in EXTRA_ARGS
case " ${EXTRA_ARGS} " in
    *" -c "*|*" --config "*|*" --config="*) CUSTOM_CONFIG=1 ;;
    *) CUSTOM_CONFIG=0 ;;
esac

# Auto-seed config.json if missing or empty so XMRig persists algo-perf benchmarks
# and enables persistent huge-page scratchpad pooling across MoneroOcean algo switches
if [ "$CUSTOM_CONFIG" -eq 0 ]; then
    CONFIG_DIR="$(dirname "$CONFIG_FILE")"
    mkdir -p "$CONFIG_DIR" 2>/dev/null || true
    if [ ! -s "$CONFIG_FILE" ] && [ -w "$CONFIG_DIR" ]; then
        echo '{"cpu":{"memory-pool":true}}' > "$CONFIG_FILE"
    fi
fi

# If pool and wallet address are provided via environment variables, construct the CLI command
if [ -n "$POOL_URL" ] && [ -n "$WALLET_ADDRESS" ]; then
    ARGS=""
    # Pass -c FIRST so saved algo-perf is loaded while env vars & EXTRA_ARGS still take precedence
    if [ "$CUSTOM_CONFIG" -eq 0 ] && [ -s "$CONFIG_FILE" ]; then
        ARGS="-c ${CONFIG_FILE}"
    fi
    ARGS="${ARGS} -o ${POOL_URL} -u ${WALLET_ADDRESS} -p ${POOL_PASS:-${PASSWORD:-x}} --keepalive --donate-level ${DONATE_LEVEL:-1} --http-host 0.0.0.0 --http-port ${HTTP_PORT:-18080}"
    case " ${EXTRA_ARGS} " in
        *" --cpu-memory-pool "*) ;;
        *" --cpu-memory-pool="*) ;;
        *) ARGS="${ARGS} --cpu-memory-pool=-1" ;;
    esac
    # Enable TLS when POOL_TLS is true, or auto-enable on MoneroOcean TLS ports (443, 20001-28192) / stratum+ssl://
    ENABLE_TLS=0
    case "${POOL_TLS}" in
        true|TRUE|1|yes|YES) ENABLE_TLS=1 ;;
        false|FALSE|0|no|NO) ENABLE_TLS=0 ;;
        "")
            case "${POOL_URL}" in
                *:443|*:20001|*:20002|*:20004|*:20008|*:20016|*:20032|*:20064|*:20128|*:20256|*:20512|*:21024|*:22048|*:24096|*:28192|stratum+ssl://*) ENABLE_TLS=1 ;;
            esac
            ;;
    esac
    if [ "$ENABLE_TLS" -eq 1 ]; then
        case " ${EXTRA_ARGS} " in
            *" --tls "*) ;;
            *) ARGS="${ARGS} --tls" ;;
        esac
    fi
    [ -n "$RIG_ID" ] && ARGS="${ARGS} --rig-id ${RIG_ID}"
    [ -n "$ALGO" ] && ARGS="${ARGS} -a ${ALGO}"
    [ -n "$COIN" ] && ARGS="${ARGS} --coin ${COIN}"
    [ -n "$RANDOMX_PREFETCH_MODE" ] && ARGS="${ARGS} --randomx-scratchpad-prefetch-mode ${RANDOMX_PREFETCH_MODE}"
    [ -n "$EXTRA_ARGS" ] && ARGS="${ARGS} ${EXTRA_ARGS}"
    # shellcheck disable=SC2086
    exec /usr/local/bin/xmrig $ARGS
fi

# Fallback: run xmrig with persistent/local config.json if present
if [ -s "$CONFIG_FILE" ]; then
    exec /usr/local/bin/xmrig -c "$CONFIG_FILE" "$@"
fi
exec /usr/local/bin/xmrig "$@"
