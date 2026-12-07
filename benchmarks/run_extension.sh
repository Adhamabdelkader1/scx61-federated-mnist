#!/usr/bin/env bash
# OUR EXTENSION - non-IID severity sweep.
#
# Question: how much accuracy does federation lose as each client sees fewer
# digit classes? The course labs always used one fixed split; nobody in the
# labs swept the non-IID severity, so this is our addition.
#
# classes/client = 10  every client holds all ten digits (IID-ish)   <- easiest
# classes/client =  5  each client holds half the digits
# classes/client =  3  each client holds three digits
# classes/client =  2  each client holds two digits (pathological non-IID) <- hardest
#
# Everything else is held fixed: same data, same number of clients, same
# rounds, same seed. The only thing that changes is how skewed the shards are.
#
# Run inside the cluster:   make extension
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

CLIENTS="${CLIENTS:-5}"
ROUNDS="${ROUNDS:-20}"
SUBSET="${SUBSET:-20000}"
TEST_SUBSET="${TEST_SUBSET:-5000}"
LOCAL_EPOCHS="${LOCAL_EPOCHS:-2}"
SEED="${SEED:-42}"
OUT_CSV="${OUT_CSV:-benchmarks/extension_results.csv}"
MPIRUN="${MPIRUN:-mpirun}"
command -v "$MPIRUN" >/dev/null 2>&1 || { echo "ERROR: $MPIRUN not found. Run inside node0 (make extension)." >&2; exit 1; }

HOSTARGS=()
[ -f src/distributed/hostfile ] && HOSTARGS=(--hostfile src/distributed/hostfile)

echo "classes_per_client,accuracy,seconds,clients,rounds,subset" > "$OUT_CSV"
mkdir -p results

for k in 10 5 3 2; do
  log="results/extension_k${k}.log"
  echo "== classes/client=$k"
  "$MPIRUN" "${HOSTARGS[@]}" -n "$((CLIENTS + 1))" \
    python3 src/distributed/fedavg_mpi.py \
      --clients "$CLIENTS" --rounds "$ROUNDS" --subset "$SUBSET" \
      --test-subset "$TEST_SUBSET" --classes-per-client "$k" \
      --local-epochs "$LOCAL_EPOCHS" --seed "$SEED" --quiet \
      --out "extension_k${k}.npz" > "$log" 2>&1 || { echo "   failed, see $log" >&2; continue; }
  acc=$(grep -E '^ACCURACY_FINAL=' "$log" | tail -1 | cut -d= -f2)
  secs=$(grep -E '^TIME_TRAIN_SECONDS=' "$log" | tail -1 | cut -d= -f2)
  echo "$k,$acc,$secs,$CLIENTS,$ROUNDS,$SUBSET" >> "$OUT_CSV"
  echo "   accuracy $acc   (${secs}s)"
done

echo ""
echo "chart: python3 benchmarks/plot_extension.py"
