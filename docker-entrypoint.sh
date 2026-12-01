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

# Auto-seed config.json if missing or empty so XMRig persists algo-perf benchmarks across restarts
if [ "$CUSTOM_CONFIG" -eq 0 ]; then
    CONFIG_DIR="$(dirname "$CONFIG_FILE")"
    mkdir -p "$CONFIG_DIR" 2>/dev/null || true
    if [ ! -s "$CONFIG_FILE" ] && [ -w "$CONFIG_DIR" ]; then
        echo "{}" > "$CONFIG_FILE"
    fi
fi

# If pool and wallet address are provided via environment variables, construct the CLI command
if [ -n "$POOL_URL" ] && [ -n "$WALLET_ADDRESS" ]; then
    ARGS=""
    # Pass -c FIRST so saved algo-perf is loaded while env vars & EXTRA_ARGS still take precedence
    if [ "$CUSTOM_CONFIG" -eq 0 ] && [ -s "$CONFIG_FILE" ]; then
        ARGS="-c ${CONFIG_FILE}"
    fi
    ARGS="${ARGS} -o ${POOL_URL} -u ${WALLET_ADDRESS} -p ${POOL_PASS:-${PASSWORD:-x}} --donate-level ${DONATE_LEVEL:-1} --http-host 0.0.0.0 --http-port ${HTTP_PORT:-18080}"
    [ -n "$RIG_ID" ] && ARGS="${ARGS} --rig-id ${RIG_ID}"
    [ -n "$ALGO" ] && ARGS="${ARGS} -a ${ALGO}"
    [ -n "$COIN" ] && ARGS="${ARGS} --coin ${COIN}"
    [ -n "$EXTRA_ARGS" ] && ARGS="${ARGS} ${EXTRA_ARGS}"
    # shellcheck disable=SC2086
    exec /usr/local/bin/xmrig $ARGS
fi

# Fallback: run xmrig with persistent/local config.json if present
if [ -s "$CONFIG_FILE" ]; then
    exec /usr/local/bin/xmrig -c "$CONFIG_FILE" "$@"
fi
exec /usr/local/bin/xmrig "$@"
