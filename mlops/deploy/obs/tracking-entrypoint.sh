#!/bin/bash
set -u
docker-entrypoint.sh postgres -c listen_addresses='*' &
PG=$!
export PGPASSWORD="$POSTGRES_PASSWORD"
until pg_isready -h 127.0.0.1 -U "$POSTGRES_USER" -q; do
  kill -0 "$PG" 2>/dev/null || exit 1; sleep 1
done
for db in ${EXTRA_DBS:-}; do
  psql -h 127.0.0.1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -tAc "select 1 from pg_database where datname='$db'" | grep -q 1 \
    || createdb -h 127.0.0.1 -U "$POSTGRES_USER" "$db"
done
gosu postgres /opt/mlflow/bin/mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri "postgresql+psycopg2://$POSTGRES_USER:$POSTGRES_PASSWORD@127.0.0.1:5432/$POSTGRES_DB" \
  --serve-artifacts --artifacts-destination /artifacts --allowed-hosts "${ALLOWED_HOSTS:-localhost:*,127.0.0.1:*,tracking:*}" \
  --cors-allowed-origins "${CORS_ORIGINS:-http://127.0.0.1:19101}" --workers 2 &
ML=$!
trap 'kill -TERM $ML $PG 2>/dev/null; wait' TERM INT
wait -n "$PG" "$ML"
kill -TERM "$ML" "$PG" 2>/dev/null; wait; exit 1
