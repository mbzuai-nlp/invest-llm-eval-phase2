#!/bin/bash
# Runs INSIDE the database container (called by build_datadir.sh). /work = node-local scratch,
# /dumps = the prepared dump directory (read-only). Builds the server's data directory under /work/$1.
set -eo pipefail
ENGINE=$1
ts() { date +%s; }
mkdir -p /work/tmp

mysql_build() {  # $1 = extra server options
  local D=/work/$ENGINE S=/work/$ENGINE.sock
  local OPTS="--datadir=$D --socket=$S --pid-file=/work/$ENGINE.pid --tmpdir=/work/tmp --log-error=/work/$ENGINE.err \
    --skip-networking --mysqlx=OFF --lower-case-table-names=1 --innodb-buffer-pool-size=${MYSQL_BUFFER_POOL:-16G} \
    --innodb-flush-log-at-trx-commit=2 --skip-log-bin $1"
  mysqld --version
  mysqld --initialize-insecure $OPTS
  mysqld $OPTS &
  for _ in $(seq 1 180); do mysqladmin --socket=$S -uroot ping >/dev/null 2>&1 && break; sleep 1; done
  mysqladmin --socket=$S -uroot ping
}

case "$ENGINE" in
  beaver-mysql)
    mysql_build ""
    for db in dw neutron nova; do  # each dump creates its own database
      t=$(ts); mysql --socket=/work/$ENGINE.sock -uroot < /dumps/$db.sql; echo "import $db: $(( $(ts) - t ))s"
    done
    mysql --socket=/work/$ENGINE.sock -uroot -N -e "SELECT table_schema, COUNT(*) FROM information_schema.tables \
      WHERE table_schema IN ('dw','nova','neutron') GROUP BY table_schema ORDER BY 1; SELECT @@version, @@lower_case_table_names;"
    mysqladmin --socket=/work/$ENGINE.sock -uroot shutdown; wait ;;
  minidev-mysql)
    mysql_build "--max-allowed-packet=1G"
    mysql --socket=/work/$ENGINE.sock -uroot -e "CREATE DATABASE BIRD"
    t=$(ts); mysql --socket=/work/$ENGINE.sock -uroot --max-allowed-packet=1G BIRD < /dumps/BIRD_dev.sql
    echo "import BIRD: $(( $(ts) - t ))s"
    mysql --socket=/work/$ENGINE.sock -uroot -N -e "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='BIRD'; \
      SELECT @@version, @@lower_case_table_names;"
    mysqladmin --socket=/work/$ENGINE.sock -uroot shutdown; wait ;;
  minidev-pg)
    export PATH=/usr/lib/postgresql/14/bin:$PATH  # pyxis passes the host PATH, which hides the image's PG binaries
    P=/work/$ENGINE; mkdir -p /work/pg_sock
    postgres --version
    initdb -D $P -U postgres --auth=trust > /work/initdb.log
    pg_ctl -D $P -l /work/pg_build.log -o "-k /work/pg_sock -c listen_addresses='' -c shared_buffers=4GB -c max_wal_size=8GB" -w start
    psql -h /work/pg_sock -U postgres -q -c "CREATE ROLE xiaolongli"   # owner named in the official dump
    createdb -h /work/pg_sock -U postgres bird
    t=$(ts); psql -h /work/pg_sock -U postgres -d bird -q -v ON_ERROR_STOP=1 -f /dumps/BIRD_dev.sql > /work/pg_import.log
    echo "import bird: $(( $(ts) - t ))s"
    psql -h /work/pg_sock -U postgres -d bird -At -c "SELECT COUNT(*) FROM information_schema.tables \
      WHERE table_schema='public' AND table_type='BASE TABLE';" -c "SHOW server_version;"
    pg_ctl -D $P -m fast -w stop ;;
  *) echo "unknown engine $ENGINE" >&2; exit 2 ;;
esac
echo "=== import $ENGINE done ==="
