#!/usr/bin/env bash
# Restart only this checkout's loopback Uvicorn on the assigned course port.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export TZ=Asia/Shanghai QUANTA_RETRY_CITATIONS=1
python -m unittest discover -s tests -v
log="$HOME/quanta-21782.log"
url=http://127.0.0.1:21782
listeners=$(ss -H -ltnp 'sport = :21782')
if [[ -n "$listeners" ]]; then
  if [[ "$listeners" == *$'\n'* || ! "$listeners" =~ pid=([0-9]+), ]]; then
    echo '无法唯一确认 21782 端口的进程，未重启。' >&2
    exit 1
  fi
  old_pid=${BASH_REMATCH[1]}
  python - "$old_pid" <<'PY'
import os, sys, signal
from pathlib import Path
pid = int(sys.argv[1])
proc = Path("/proc") / str(pid)
args = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
expected = ["-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "21782"]
if proc.stat().st_uid != os.getuid() or (proc / "cwd").resolve() != Path.cwd() or args[1:] != expected:
    sys.exit("端口由其他服务占用，未停止任何进程。")
os.kill(pid, signal.SIGTERM)
PY
  for i in {1..45}; do
    if ! kill -0 "$old_pid" 2>/dev/null; then break; fi
    sleep 1
  done
  if kill -0 "$old_pid" 2>/dev/null; then
    echo '旧进程仍在完成请求，稍后仅重新执行本脚本。'
    exit 1
  fi
fi
nohup python -m uvicorn backend.main:app --host 127.0.0.1 --port 21782 >> "$log" 2>&1 </dev/null &
new_pid=$!
for i in {1..30}; do
  sleep 1
  if ! kill -0 "$new_pid" 2>/dev/null; then break; fi
  if curl --noproxy '*' -fsS --max-time 2 "$url/api/health" >/dev/null 2>&1 &&
     curl --noproxy '*' -fsS --max-time 3 "$url/openapi.json" 2>/dev/null | python -c 'import json,sys;sys.exit("/api/analysis-jobs/{symbol}" not in json.load(sys.stdin)["paths"])' 2>/dev/null &&
     curl --noproxy '*' -fsS --max-time 3 "$url/" | grep 'function watchAnalysis' >/dev/null; then
    echo "QUANTA 加速版已启动，首页和任务接口检查通过，PID=$new_pid"
    exit 0
  fi
done
echo "启动检查未通过，请查看 $log" >&2
exit 1
