#!/usr/bin/env bash
# quil-ml.sh -- train quantum layers and check them in QVM
#
# Usage:
#   ./quil-ml.sh start [options]    Train in the background; prints the run id
#   ./quil-ml.sh train [options]    Train and wait
#   ./quil-ml.sh status [ID]        Status of a run as JSON, or of all runs
#   ./quil-ml.sh stop ID            End training early; the layer is still saved
#   ./quil-ml.sh verify ID          Compare the saved layer with QVM again
#   ./quil-ml.sh quil ID BLOCK      Print one block as a Quil program
#   ./quil-ml.sh build              Rebuild the executable
#   ./quil-ml.sh test               Run the tests
#
# Options: --blocks N (1024)  --steps N (500)  --learning-rate X (0.02)
#          --batch-size N (64)  --seed N (0)  --data FILE.safetensors
#
# Runs are kept in ~/.quil-ml/runs, or in $QUIL_ML_HOME/runs.

set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$DIR/quil-ml"
RUNS="${QUIL_ML_HOME:-$HOME/.quil-ml}/runs"
export MLX_ENABLE_TF32=0

die() { echo "quil-ml.sh: $*" >&2; exit 1; }

build() {
  echo "Building $BIN ..." >&2
  sbcl --non-interactive --load "$DIR/build.lisp" > "$DIR/build.log" 2>&1 \
    || die "build failed; see $DIR/build.log"
  mv -f "$BIN.new" "$BIN"
}

ensure_built() {
  local file
  [[ -x "$BIN" ]] || { build; return; }
  for file in "$DIR"/{package,cayley,circuit,train,runs,main,build}.lisp "$DIR/quil-ml.asd"; do
    if [[ "$file" -nt "$BIN" ]]; then build; return; fi
  done
}

run_dir() {
  [[ "${1:-}" =~ ^[A-Za-z0-9-]+$ ]] || die "not a run id: ${1:-}"
  [[ -d "$RUNS/$1" ]] || die "no run $1"
  echo "$RUNS/$1"
}

# A run whose process has gone without writing a result is reported as "died".
show_status() {
  local file="$1/status.json" text pid
  text="$(cat "$file" 2>/dev/null)" || { echo "{\"id\":\"${1##*/}\",\"state\":\"starting\"}"; return; }
  pid="$(sed -nE 's/.*"pid":([0-9]+).*/\1/p' <<< "$text")"
  if [[ "$text" == *'"state":"running"'* ]] && ! ps -p "$pid" -o command= 2>/dev/null | grep -q quil-ml; then
    text="$(cat "$file")"   # it may have finished in the meantime
    text="${text/\"state\":\"running\"/\"state\":\"died\"}"
  fi
  echo "$text"
}

new_id() { echo "$(date +%Y%m%d-%H%M%S)-$$"; }

command="${1:-help}"; shift || true
case "$command" in
  start)
    ensure_built; id="$(new_id)"; mkdir -p "$RUNS/$id"
    nohup "$BIN" train "$id" "$@" > "$RUNS/$id/log" 2>&1 < /dev/null &
    sleep 0.5   # catch mistakes in the options
    text="$(show_status "$RUNS/$id")"
    [[ "$text" != *'"state":"failed"'* ]] || die "$text"
    echo "$id" ;;
  train)  ensure_built; exec "$BIN" train "$(new_id)" "$@" ;;
  status)
    if [[ $# -gt 0 ]]; then d="$(run_dir "$1")"; show_status "$d"
    else for d in "$RUNS"/*/; do [[ ! -d "$d" ]] || show_status "${d%/}"; done; fi ;;
  stop)   d="$(run_dir "${1:-}")"; touch "$d/stop"; echo "Run $1 will stop at its next report." ;;
  verify) d="$(run_dir "${1:-}")"; ensure_built; exec "$BIN" verify "$1" ;;
  quil)   d="$(run_dir "${1:-}")"; ensure_built; exec "$BIN" quil "$1" "${2:-0}" ;;
  build)  build ;;
  test)   exec sbcl --non-interactive --load "$HOME/quicklisp/setup.lisp" \
            --eval '(ql:quickload :quil-ml/tests :silent t)' --eval '(asdf:test-system :quil-ml)' ;;
  *)      sed -n '2,/^$/s/^# \{0,1\}//p' "${BASH_SOURCE[0]}" ;;
esac
