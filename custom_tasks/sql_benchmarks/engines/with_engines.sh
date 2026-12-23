#!/bin/bash
# Start read-only database servers, run a command, stop the servers.
#
#   bash engines/with_engines.sh beaver-mysql -- python rescore.py beaver --samples ... --out ...
#   bash engines/with_engines.sh minidev-mysql,minidev-pg -- python rescore.py conversion --samples ... --out ...
#
# Each <engine>.tar from build_datadir.sh is unpacked to node-local disk and served on a unix socket only,
# read-only, with the server-side statement limit of the reference setup. The command sees
#   SQLB_MYSQL_SOCKET (beaver-mysql or minidev-mysql) and SQLB_PG_HOST (minidev-pg),
# which rescore.py uses as defaults. RUNTIME=pyxis (default, inside a Slurm allocation) or docker.
set -euo pipefail

export SQL_BENCHMARKS_DATA=/lustre/scratch/shared-folders/investllm-project/data/benchmarks/sql_benchmarks

ENGINES=${1:?usage: with_engines.sh ENGINE[,ENGINE] -- COMMAND...}; shift
[ "${1:-}" = "--" ] && shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATA=${SQL_BENCHMARKS_DATA:-$HERE/../data}
RUNTIME=${RUNTIME:-pyxis}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/sqlbench-serve-XXXXXX")
PIDS=() NAMES=()
cleanup() {
  for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
  for n in "${NAMES[@]}"; do docker stop "$n" >/dev/null 2>&1 || true; done
  wait 2>/dev/null || true
  rm -rf "$WORK"
}
trap cleanup EXIT
mkdir -p "$WORK/tmp" "$WORK/pg_sock"
[ "$RUNTIME" = pyxis ] && mkdir -p "/tmp/$(id -u)/enroot_data"

start() {  # image, command...
  local image=$1; shift
  if [ "$RUNTIME" = pyxis ]; then
    srun --overlap --container-image="$image" --container-mounts="$WORK:/work" --no-container-mount-home "$@" &
    PIDS+=($!)
  else
    local name="sqlbench-$$-${#NAMES[@]}"
    docker run -d --rm --name "$name" -u "$(id -u):$(id -g)" -v "$WORK:/work" --entrypoint "$1" "$image" "${@:2}" >/dev/null
    NAMES+=("$name")
  fi
}

mysql_opts() {  # engine, max execution time (ms)
  echo "--datadir=/work/$1 --socket=/work/$1.sock --pid-file=/work/$1.pid --tmpdir=/work/tmp --log-error=/work/$1.err \
    --skip-networking --mysqlx=OFF --lower-case-table-names=1 --innodb-buffer-pool-size=${MYSQL_BUFFER_POOL:-16G} \
    --super-read-only=ON --max-execution-time=$2 --max-connections=400"
}

WAIT=()
IFS=, read -ra LIST <<< "$ENGINES"
for e in "${LIST[@]}"; do
  tar=$DATA/engines/$e.tar
  [ -f "$tar" ] || { echo "$tar not found (run engines/build_datadir.sh $e)" >&2; exit 1; }
  tar -C "$WORK" -xf "$tar"
  case "$e" in
    beaver-mysql)  start mysql:9.3.0 mysqld $(mysql_opts "$e" 12000);  export SQLB_MYSQL_SOCKET=$WORK/$e.sock; WAIT+=("$WORK/$e.sock") ;;
    minidev-mysql) start mysql:8.4.11 mysqld $(mysql_opts "$e" 35000); export SQLB_MYSQL_SOCKET=$WORK/$e.sock; WAIT+=("$WORK/$e.sock") ;;
    minidev-pg)
      start postgres:14.24 /usr/lib/postgresql/14/bin/postgres -D "/work/$e" -k /work/pg_sock -c listen_addresses= \
        -c max_connections=400 -c shared_buffers=4GB -c default_transaction_read_only=on -c statement_timeout=35000
      export SQLB_PG_HOST=$WORK/pg_sock; WAIT+=("$WORK/pg_sock/.s.PGSQL.5432") ;;
    *) echo "unknown engine $e" >&2; exit 2 ;;
  esac
done
for s in "${WAIT[@]}"; do
  for _ in $(seq 1 300); do [ -S "$s" ] && break; sleep 1; done
  [ -S "$s" ] || { echo "server socket $s did not appear" >&2; cat "$WORK"/*.err 2>/dev/null || true; exit 1; }
done
sleep 3
echo "servers up: $ENGINES (SQLB_MYSQL_SOCKET=${SQLB_MYSQL_SOCKET:-} SQLB_PG_HOST=${SQLB_PG_HOST:-})"
"$@"
