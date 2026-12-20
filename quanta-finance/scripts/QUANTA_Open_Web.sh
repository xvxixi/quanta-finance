#!/usr/bin/env bash
# Run on the course server: bash -s -- open   (or: bash -s -- local)
set -euo pipefail
umask 077
mode=${1:-open}
case "$mode" in
  open) bind=0.0.0.0; target=quanta_campus_21782:app ;;
  local) bind=127.0.0.1; target=backend.main:app ;;
  *) echo '用法：open 或 local'; exit 2 ;;
esac
cd "$HOME/apps/quanta-deepseek/quanta-finance"
if [[ -x /opt/miniconda3/bin/python ]]; then export PATH="/opt/miniconda3/bin:$PATH"; fi
export TZ=Asia/Shanghai QUANTA_RETRY_CITATIONS=1
for name in ss python curl flock; do command -v "$name" >/dev/null || { echo "缺少 $name"; exit 1; }; done
if [[ ! -f backend/web_jobs.py || ! -f frontend/index.html ]]; then
  echo '未找到 QUANTA 加速版，未重启。'; exit 1
fi
run_dir="$HOME/.local/share/quanta-21782"
mkdir -p "$run_dir"
chmod 700 "$run_dir"
exec 9>"$run_dir/change.lock"
flock -n 9 || { echo '已有部署进行中，请稍候。'; exit 1; }
log="$HOME/quanta-21782.log"
touch "$log"
chmod 600 "$log"
export PYTHONPATH="$run_dir${PYTHONPATH:+:$PYTHONPATH}"
# Server-only entry point. Do not change the project, Git, .env or SSH.
cat > "$run_dir/quanta_campus_21782.py.tmp" <<'PY'
from backend.main import app as site
from starlette.responses import JSONResponse

async def app(scope, receive, send):
    if scope["type"] == "http":
        path = scope["path"].rstrip("/")
        if path.startswith("/api/intel/scheduler/") or path == "/api/intel/crawl":
            denied = JSONResponse({"error": "访客无法修改服务器定时任务或手动启动批量采集。"}, status_code=403)
            return await denied(scope, receive, send)
    return await site(scope, receive, send)
PY
mv "$run_dir/quanta_campus_21782.py.tmp" "$run_dir/quanta_campus_21782.py"
echo '正在验证项目与运行环境，不调用模型。'
python -m unittest discover -s tests -q
python - <<'PY'
from quanta_campus_21782 import site
from backend.fusion_engine import _get_llm_config
_get_llm_config()
assert "/api/analysis-jobs/{symbol}" in site.openapi()["paths"]
PY
listeners=$(ss -H -ltnp 'sport = :21782')
if [[ -n "$listeners" ]]; then
  if [[ "$listeners" == *$'\n'* || ! "$listeners" =~ pid=([0-9]+), ]]; then
    echo '无法唯一识别 21782 的服务，未停止任何进程。'; exit 1
  fi
  old=${BASH_REMATCH[1]}
  python - "$old" <<'PY'
import os, signal, sys
from pathlib import Path
pid = int(sys.argv[1])
proc = Path("/proc") / str(pid)
args = (proc / "cmdline").read_bytes().decode().rstrip("\0").split("\0")[1:]
known = [
    ["-m","uvicorn","backend.main:app","--host","127.0.0.1","--port","21782"],
    ["-m","uvicorn","quanta_campus_21782:app","--host","0.0.0.0","--port","21782"],
]
if proc.stat().st_uid != os.getuid() or (proc / "cwd").resolve() != Path.cwd() or args not in known:
    sys.exit("21782 由其他服务占用，未停止任何进程。")
print("已确认当前 QUANTA 进程，正在切换访问方式。")
os.kill(pid, signal.SIGTERM)
PY
  for i in {1..90}; do
    if ! kill -0 "$old" 2>/dev/null; then break; fi
    sleep 1
  done
  if kill -0 "$old" 2>/dev/null; then
    echo '旧服务尚未退出，请等待当前请求结束后再执行同一命令。'; exit 1
  fi
fi
start_web() {
  nohup python -m uvicorn "$1" --host "$2" --port 21782 >>"$log" 2>&1 </dev/null 9>&- &
  pid=$!
  for i in {1..30}; do
    sleep 1
    kill -0 "$pid" 2>/dev/null || return 1
    if curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:21782/api/health 2>/dev/null | grep '"status":"ok"' >/dev/null &&
       curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:21782/ 2>/dev/null | grep 'function watchAnalysis' >/dev/null; then
      sockets=$(ss -H -ltnp 'sport = :21782')
      if [[ "$sockets" == *"$2:21782"* && "$sockets" == *"pid=$pid,"* ]]; then return 0; fi
    fi
  done
  return 1
}
if ! start_web "$target" "$bind"; then
  if [[ "$mode" == open ]] && ! kill -0 "$pid" 2>/dev/null && [[ -z "$(ss -H -ltnp 'sport = :21782')" ]]; then
    if start_web backend.main:app 127.0.0.1; then echo '公开启动失败，已恢复本机访问。'; fi
  fi
  echo "未能确认启动成功，请查看 $log"; exit 1
fi
echo "首页、健康检查通过，监听 $bind:21782，PID=$pid"
if [[ "$mode" == open ]]; then
  echo '免登录服务已启动。请从另一台设备用课程服务器的主机名和 21782 端口访问 /api/health'
else
  echo '已切回仅服务器本机访问。'
fi
