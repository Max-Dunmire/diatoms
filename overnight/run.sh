#!/bin/bash
set -euo pipefail
umask 077
export PATH="$HOME/.local/bin:$PATH"
cd /home/max/Projects/diatoms
exec 9>overnight/lock
if [[ ${1:-} == continue ]]; then flock 9; else flock -n 9 || { echo 'Overnight worker already active'; exit 0; }; fi
[[ ! -f overnight/PLAN_COMPLETE && ! -f overnight/STOP ]] || exit 0
slot=${1:?missing slot}
case "$slot" in
  check) task='Read-only preflight. Read PLAN.md, name the next run, and verify the Colab MCP connection using list_runtimes. Do not start work, modify files, print credentials or create a runtime. Answer in one line.' ;;
  continue|start|2h|4h|6h|8h) task="$(cat overnight/task.md) Current slot: $slot. The 8h slot is the last scheduled wakeup." ;;
  *) exit 2 ;;
esac
exec /home/max/.local/bin/codex exec --skip-git-repo-check --approve-for-me \
  -c 'sandbox_workspace_write.network_access=true' \
  -c 'mcp_servers.colab.url="https://colaboratory.googleapis.com/mcp"' \
  -c 'mcp_servers.colab.http_headers_helper="/home/max/.local/bin/skynet-colab --headers skynet-515823"' \
  -c 'mcp_servers.colab.disabled_tools=["delete_runtime"]' \
  --output-last-message "overnight/$slot.md" "$task" >"overnight/$slot.log" 2>&1
