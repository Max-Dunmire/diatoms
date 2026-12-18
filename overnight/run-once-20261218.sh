#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /home/max/Projects/diatoms
# Cron uses UTC: 03:00 America/Los_Angeles is 11:00 UTC on this date.
[[ "$(date -u +%F)" == 2026-12-18 ]] || exit 0
# Remove this one-shot entry before starting, so it cannot recur next year.
(crontab -l 2>/dev/null | grep -v '# DIATOMS_OVERNIGHT_ONCE_20261218' || true) | crontab -
[[ ! -e overnight/STOP && ! -e overnight/PLAN_COMPLETE ]] || exit 0
exec /usr/bin/timeout --signal=INT 6h /home/max/Projects/diatoms/overnight/run.sh start
