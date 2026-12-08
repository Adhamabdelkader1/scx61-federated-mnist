# Federated learning on handwritten digits, across a 3-node MPI cluster

**Federated averaging (FedAvg) of a digit classifier over 5 non-IID MNIST clients on a Docker cluster, with partial participation by `Comm.Split` — measured against a serial baseline that produces the same model.**

SCx61 Distributed Computing capstone — team **MPI Ay7aga** — BFCAI, Benha University, Fall 2026.

> **Status: the code is complete, and the distributed run is verified against the serial oracle (`make test` prints PASS).** The 3-node cluster starts, the serial baseline runs, the FedAvg run happens on MPI, and the correctness test compares the two. Still open before submission: the benchmark numbers (`make bench`) and the non-IID extension sweep (`make extension`), which have to be run on the cluster. No number in this file is an estimate: each one either comes from a run, or the text says it has not been measured.

---

## 1. Title and pitch

Federated learning trains one model on data that never leaves the machine that
holds it. This project does it on real MNIST digits split so that **no client
has ever seen most of the digits**, aggregates the client models with FedAvg
over MPI on the course's 3-node Docker cluster, and proves the distributed
result is the same model a single process computes from the same shards.

One-line pitch: *five non-IID MNIST clients, one FedAvg model, MPI on a 3-node
Docker cluster — verified against a serial oracle to 1e-16.*

---

## 2. Team

| Name | GitHub | Part owned |
|---|---|---|
| Doaa Ahmed | @DoaaAhmed91 | cluster and build |
| Bassant Mostafa | @bassant-eldemerdash22-lab | data pipeline and the non-IID split |
| Mohamed Ebrahim | @ghonimoo | model, schedule and seeding |
| Adham Abdelkader | @Adhamabdelkader1 | serial baseline and correctness test |
| Sama Mohamed | @samamohammed556 | MPI federated version |
| Zahraa Mohamed Ragab | @Zahraa-028 | benchmarks, extension and docs |


**SCx61 Distributed Computing — BFCAI (Faculty of Computers and Artificial Intelligence), Benha University — Fall 2026.**


> Six parts, one owner each. The split, the files and the percentages are in
> CONTRIBUTIONS.md, and each owner can explain, run and answer questions about
> their own part without needing another member's files.

---

## 3. Demo

No demo video is recorded yet. The quick start in section 6 reproduces the
whole run from a clean machine, and `docs/screenshots/README.md` lists the
terminal captures that go with it.

---

## 4. The problem

A hospital, a bank or a phone keyboard maker wants a better model but cannot
collect the raw data: it is private, it is regulated, or moving it is simply too
expensive. Federated learning keeps the data where it is and moves only the
model.

One machine is not enough because the training data is already spread across
machines that will never pool it — so the work has to happen *where the data
lives*, and only small model updates may cross the network.

The hard part is not "add more machines". It is that the clients are **not
alike**: each one has seen only a slice of the world (here, two or three of the
ten digits), and in any given round only some of them are available. A naive
implementation deadlocks on the first round where a client is missing.

---

## 5. Architecture

![architecture](docs/architecture.png)

- **node0 / node1 / node2** — three containers on one Docker bridge network
  (`clusternet`), each running `sshd`, all built from one image. They find each
  other by name through Docker's embedded DNS; no IP is ever typed.
- **Rank 0 (on node0) is the server.** It holds no training rows. It owns the
  test set, the global model, the participation schedule and the aggregation.
- **Ranks 1-5 are the clients**, two per node. Each owns one non-IID shard of
  MNIST and trains locally.
- **What moves between them, per round:** the global model vector (7 850
  float64 = 63 KB) is broadcast to the selected clients; each client returns
  `(n_k · θ_k, n_k)`; the server sums and divides. That is the only traffic —
  the 20 000 training images never leave the node they were scattered to.
- **`Comm.Split` builds a fresh communicator each round** containing only the
  server and that round's selected clients. A client that was not selected gets
  `MPI.COMM_NULL` and skips the round instead of waiting inside a collective.

Data flow: `data/download.sh` → `data/mnist/raw/` → rank 0 partitions into
non-IID shards → `Scatterv` to the clients → local SGD → `Reduce` → averaged
model → test accuracy printed each round.

---

## 6. Quick start

From a clean machine with Docker running:

```bash
git clone https://github.com/Adhamabdelkader1/scx61-federated-mnist.git
cd scx61-federated-mnist

docker compose up -d --build     # builds the image, starts node0/node1/node2
make data                        # downloads MNIST (11 MB, checksums verified)
make run                         # serial centralized baseline, timed
make test                        # serial oracle vs distributed -> PASS/FAIL
make bench                       # 1/2/4 workers x 3 runs -> benchmarks/results.csv
make plot                        # -> docs/speedup.png
docker compose down
```

No download, no internet? The committed sample still runs the whole path:

```bash
make up
docker compose exec -u student -w /home/student/app node0 \
  python3 src/distributed/fedavg_mpi.py --sample --clients 3 --rounds 3
```

Useful extras: `make shell` (a shell inside node0 as `student`), `make
run-dist` (the federated run with the default configuration), `make extension`
(our extension sweep), `make status`, `make logs`, `make down`.

**Requirements:** Docker with the `compose` plugin, 8 GB RAM recommended (4 GB
floor), ~2 GB free disk. Tested on Linux and Windows/WSL2 with Docker Desktop.

---

## 7. Results

> **Not measured yet.** The table comes from `make bench` on the cluster, and
> `docs/speedup.png` is drawn from the same `results.csv`. Until that run
> exists, this file reports no timing and no speedup: the cells below say
> "not measured yet" rather than hold an estimate.

| Workers | Median time (s) | Speedup | Efficiency |
|---|---|---|---|
| 1 | not measured yet | 1.00 | 1.00 |
| 2 | not measured yet | not measured yet | not measured yet |
| 4 | not measured yet | not measured yet | not measured yet |

![speedup](docs/speedup.png)

`docs/speedup.png` carries a placeholder frame until `make bench` writes
`results.csv`.

Why it stops scaling, to be confirmed by the measured curve:

- **Communication** — every round ships the model twice (broadcast + reduce);
  with 7 850 parameters that is small, but it is per round and it grows with
  the number of rounds, while the per-client compute shrinks as workers are
  added.
- **Shrinking per-client work** — the dataset is fixed, so 4 workers means each
  does a quarter of the rows; below a certain size the MPI call overhead is
  comparable to the local training time.
- **Non-IID drift** — with two digit classes per client the local models pull
  in different directions, so accuracy needs more rounds than an IID split
  would; more rounds means more communication.

---

## Our extension

**Problem it solves:** Federated learning quietly assumes clients are roughly
alike. Here they are not — each client holds only a couple of digits — and
nobody in the labs measured what that costs. We measure how much accuracy
federation loses as the shards get more skewed.

**Course concept used:** Week 3 (FedAvg: `Bcast` + `Reduce`) and Week 4
(`Comm.Split` for partial participation).

**What we built:** a sweep that reruns the same federated job with
`--classes-per-client` set to 10, 5, 3 and 2, holding the data, the number of
clients, the rounds and the seed fixed, and writes `benchmarks/extension_results.csv`
plus `docs/extension_noniid.png`.

**Baseline:** the same cluster and the same rounds with
`--classes-per-client 10` — every client holds all ten digits (IID-ish).

**Result:** not measured yet. `make extension` runs the sweep and prints the accuracy for each setting; the drop is reported from that output, and it is not estimated here.

**Proof:** `make extension` then `python3 benchmarks/plot_extension.py`, chart
in `docs/extension_noniid.png`.

**Limits:** until the sweep runs, how much of any drop is skew and how much is
under-training is open. Accuracy at 2 classes/client also depends on how many
rounds the run can afford, and the sweep holds the rounds fixed.

---

## 8. Correctness

`tests/test_correctness.py` runs two things and compares them:

1. **the serial oracle** (`src/serial/fedavg_oracle.py`) — the same shards, the
   same schedule, the same per-client seeds, the same weighted aggregation,
   executed in one process;
2. **the distributed version** (`src/distributed/fedavg_mpi.py`) — the same
   computation, on 1 server rank + 4 client ranks, with `Comm.Split`.

It prints `PASS` only if the final model vectors agree to `atol=1e-6` and the
accuracies agree within 0.5 percentage points. On this machine the measured
maximum weight difference is **1.1e-16** — floating-point noise from summing in
a different order, i.e. the two programs compute the same model.

The script also prints centralized accuracy next to federated accuracy. That gap
is **not** a bug and is not part of PASS/FAIL: it is the cost of non-IID
federation, and it is what "Our extension" measures.

```bash
make test        # -> RESULT: PASS
```

---

## 9. What broke and how we fixed it

[`docs/FAILURE_LOG.md`](docs/FAILURE_LOG.md) holds the real bug found while
building this repo (a `Scatterv` layout mistake that silently gave every client
the wrong rows — the distributed model disagreed with the oracle by 0.13), with
its symptom, hypotheses, tests, root cause, fix and verification. The entry for
the bug from the cluster run is still empty.

---

## 10. Limitations and next steps

- **Non-IID hurts, and we do not fix it.** Two digit classes per client costs
  accuracy against centralized training; FedProx or a shared-data trick would
  narrow it, and we do not implement either.
- **Client dropout is not handled.** A rank that dies mid-round still breaks the
  job. Only *scheduled* absence (not selected) is handled, by design.
- **Scaling is bounded by the fixed dataset.** At 20 000 rows, adding workers
  shrinks each client's share until communication dominates.
- **CPU only.** No GPU path; the model is a linear softmax, not a CNN, so
  absolute accuracy is below what MNIST allows.
- **Next:** client dropout with re-selection, FedProx, a CNN client model, and
  a sixth node.

---

## 11. Tech stack

| Piece | Version | Where it comes from |
|---|---|---|
| Python | 3.11 | Debian bookworm base image |
| numpy | 1.24.2 | `python3-numpy` (see `requirements.txt`) |
| mpi4py | 3.1.4 | `python3-mpi4py`, linked against the Open MPI below |
| Open MPI | 4.1.4 | `openmpi-bin` (`mpirun`) |
| matplotlib | 3.6.3 | `python3-matplotlib` (charts only) |
| Docker | Compose v2 (`docker compose`) | host |
| Base image | `debian:bookworm-slim` | Docker Hub |

The image prints these versions at the end of `docker compose build`, so the
build log is the evidence. `requirements.txt` pins the same versions for a
non-Docker (venv) run.

---

## 12. Acknowledgements

- **Course:** SCx61 Distributed Computing, Faculty of Computers and Artificial
  Intelligence, Benha University, Fall 2026.
- **Cluster design:** the Week 1 lab (Docker 3-node cluster, healthchecks,
  Docker DNS), reused as the course asks. The `Comm.Split` partial-participation
  pattern and the FedAvg round come from the Week 3 and Week 4 labs.
- **Dataset:** MNIST, Yann LeCun, Corinne Cortes and Christopher Burges. Fetched
  from the Google Cloud public mirror; see `data/README.md` for the licence note.

---

## Repository layout

```
.
├── README.md                  this file (12 required sections)
├── docker-compose.yml         3-node cluster, one command
├── Dockerfile                 the single image all three nodes share
├── entrypoint.sh              fixes results/ ownership before sshd starts
├── requirements.txt           pinned python stack
├── Makefile                   up / data / run / test / bench / plot / down
├── .gitignore                 no datasets, no .env, no keys
├── src/
│   ├── common/
│   │   ├── fl_config.py       shapes and paths shared by everything
│   │   ├── fl_data.py         MNIST loader + the non-IID split
│   │   └── fl_common.py       model, schedule, seeding (no MPI)
│   ├── serial/
│   │   ├── train_centralized.py   E1: the plain one-process baseline
│   │   └── fedavg_oracle.py       the serial FedAvg oracle
│   └── distributed/
│       ├── fedavg_mpi.py      the MPI federated version
│       └── hostfile           2 slots on each of node0/node1/node2
├── data/
│   ├── README.md              source, size, licence, checksums
│   ├── download.sh            fetches + verifies MNIST (never committed)
│   └── sample/                tiny committed slice, runs offline
├── tests/test_correctness.py  E2: oracle vs distributed -> PASS/FAIL
├── benchmarks/
│   ├── run_benchmarks.sh      E3: 1/2/4 workers x 3 runs
│   ├── results.csv            raw timings
│   ├── plot_speedup.py        E4: results.csv -> docs/speedup.png
│   ├── run_extension.sh       our extension: non-IID severity sweep
│   └── plot_extension.py      -> docs/extension_noniid.png
├── docs/
│   ├── architecture.png       system diagram
│   ├── speedup.png            speedup vs workers
│   ├── extension_noniid.png   our extension chart
│   ├── screenshots/           terminal evidence, cluster running
│   ├── FAILURE_LOG.md         E5: the real bug, as a debugging report
│   └── slides.pdf             the 10-slide deck
└── CONTRIBUTIONS.md           who did what, agreed by the team
```

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `docker compose up` leaves a node `unhealthy` | first build is slow, or sshd not up yet | `docker compose logs node0`; wait for `start_period`; retry |
| `mpirun: command not found` | shell opened on the host, not in a node | `make shell` |
| `Permission denied` writing `results/` | host UID is not 1000 and the bind mount is read-only for `student` | the entrypoint warns; run `docker compose exec -u root node0 chown -R student:student /home/student/app/results` |
| a round hangs forever | a rank skipped a collective another rank entered | see `docs/FAILURE_LOG.md` |
| `MNIST is not downloaded` | `data/download.sh` not run | `make data` |
