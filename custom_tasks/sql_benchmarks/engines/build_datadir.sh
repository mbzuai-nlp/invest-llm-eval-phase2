#!/bin/bash
# Build a database server's data directory from the prepared dumps and save it as
#   $SQL_BENCHMARKS_DATA/engines/<ENGINE>.tar
#
#   bash engines/build_datadir.sh beaver-mysql    # MySQL 9.3.0, databases dw, nova, neutron (after prepare_beaver.py)
#   bash engines/build_datadir.sh minidev-mysql   # MySQL 8.4.11, database BIRD          (after prepare_minidev.py)
#   bash engines/build_datadir.sh minidev-pg      # PostgreSQL 14.24, database bird      (after prepare_minidev.py)
#
# RUNTIME=pyxis (default: Slurm + pyxis/enroot, run inside an allocation, e.g. an sbatch job on a CPU node)
# or RUNTIME=docker. Work happens on node-local disk ($TMPDIR, default /tmp). The BEAVER import reads a 2 GB
# dump; give the job ~32 GB of memory and ~20 GB of local disk.
set -euo pipefail
ENGINE=${1:?usage: build_datadir.sh beaver-mysql|minidev-mysql|minidev-pg}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATA=${SQL_BENCHMARKS_DATA:-$HERE/../data}
RUNTIME=${RUNTIME:-pyxis}
case "$ENGINE" in
  beaver-mysql)  IMAGE=mysql:9.3.0;    DUMPS=$DATA/beaver/dumps/beaver_db ;;
  minidev-mysql) IMAGE=mysql:8.4.11;   DUMPS=$DATA/minidev/minidev/MINIDEV_mysql ;;
  minidev-pg)    IMAGE=postgres:14.24; DUMPS=$DATA/minidev/minidev/MINIDEV_postgresql ;;
  *) echo "unknown engine $ENGINE" >&2; exit 2 ;;
esac
[ -d "$DUMPS" ] || { echo "dumps not found: $DUMPS (run the prepare script first)" >&2; exit 1; }
WORK=$(mktemp -d "${TMPDIR:-/tmp}/sqlbench-build-$ENGINE-XXXXXX")
trap 'rm -rf "$WORK"' EXIT
echo "building $ENGINE from $DUMPS with $IMAGE ($RUNTIME) in $WORK"

if [ "$RUNTIME" = pyxis ]; then
  mkdir -p "/tmp/$(id -u)/enroot_data"  # harmless; needed where ~/.local/share/enroot points there
  srun --overlap --container-image="$IMAGE" --container-mounts="$WORK:/work,$DUMPS:/dumps:ro,$HERE:/engines:ro" \
       --no-container-mount-home bash /engines/import.sh "$ENGINE"
else
  docker run --rm -u "$(id -u):$(id -g)" -e MYSQL_BUFFER_POOL -v "$WORK:/work" -v "$DUMPS:/dumps:ro" -v "$HERE:/engines:ro" \
       --entrypoint bash "$IMAGE" /engines/import.sh "$ENGINE"
fi

mkdir -p "$DATA/engines"
OUT=$DATA/engines/$ENGINE.tar
tar -C "$WORK" -cf "$OUT.partial" "$ENGINE" && mv "$OUT.partial" "$OUT"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
