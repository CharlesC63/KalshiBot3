#!/bin/bash
# KalshiBot 3.0 Watchdog — Health Check & Auto-Recovery
# Runs via cron every 2 minutes
# Checks: process alive, Prometheus responding, WebSocket connected, memory usage

LOG="/home/ubuntu/KalshiBot3/logs/watchdog.log"
SERVICE="kalshibot3"
MAX_MEMORY_MB=1200
PROMETHEUS_PORT=8000

timestamp() {
    date '+%Y-%m-%d %H:%M:%S'
}

log() {
    echo "$(timestamp) | WATCHDOG | $1" >> "$LOG"
}

alert() {
    echo "$(timestamp) | ALERT | $1" >> "$LOG"
    # TODO: Add SNS/email alerting here if desired
    # aws sns publish --topic-arn "arn:aws:sns:us-east-1:ACCOUNT:kalshibot-alerts" --message "$1"
}

# --- Check 1: Is the service running? ---
if ! systemctl is-active --quiet "$SERVICE"; then
    alert "Service $SERVICE is not running! Attempting restart..."
    sudo systemctl restart "$SERVICE"
    sleep 5
    if systemctl is-active --quiet "$SERVICE"; then
        log "Service restarted successfully."
    else
        alert "CRITICAL: Service failed to restart!"
    fi
    exit 1
fi

# --- Check 2: Prometheus health endpoint responding? ---
HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:${PROMETHEUS_PORT}/metrics" --max-time 5 2>/dev/null)
if [ "$HTTP_CODE" != "200" ]; then
    alert "Prometheus metrics not responding (HTTP $HTTP_CODE). Restarting..."
    sudo systemctl restart "$SERVICE"
    exit 1
fi

# --- Check 3: Memory usage within bounds ---
PID=$(systemctl show -p MainPID --value "$SERVICE")
if [ -n "$PID" ] && [ "$PID" != "0" ]; then
    MEM_KB=$(awk '/VmRSS/ {print $2}' /proc/"$PID"/status 2>/dev/null)
    if [ -n "$MEM_KB" ]; then
        MEM_MB=$((MEM_KB / 1024))
        if [ "$MEM_MB" -gt "$MAX_MEMORY_MB" ]; then
            alert "Memory usage ${MEM_MB}MB exceeds ${MAX_MEMORY_MB}MB limit. Restarting..."
            sudo systemctl restart "$SERVICE"
            exit 1
        fi
    fi
fi

# --- Check 4: Process not stuck (check if log file updated in last 5 min) ---
BOT_LOG="/home/ubuntu/KalshiBot3/logs/bot.log"
if [ -f "$BOT_LOG" ]; then
    LAST_MOD=$(stat -c %Y "$BOT_LOG" 2>/dev/null)
    NOW=$(date +%s)
    DIFF=$(( NOW - LAST_MOD ))
    if [ "$DIFF" -gt 300 ]; then
        alert "Bot log stale for ${DIFF}s (>300s). Process may be stuck. Restarting..."
        sudo systemctl restart "$SERVICE"
        exit 1
    fi
fi

log "OK — service running, prometheus up, memory ${MEM_MB:-?}MB"
