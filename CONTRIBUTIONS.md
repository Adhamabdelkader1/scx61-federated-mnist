# Contributions

Six members, six parts. Each part is a complete slice of the system: the owner
can explain it, run it and answer questions about it without needing another
member's files. The team agrees the percentages, and the git history must match
this table - a repo where one account made every commit loses the individual
contribution marks.

| # | Member | GitHub | Part owned | Files | % |
|---|---|---|---|---|---|
| 1 | `<name 1>` | `@<handle>` | **Cluster and build** - the 3-node Docker cluster, the image, the one-command entry points | `docker-compose.yml`, `Dockerfile`, `entrypoint.sh`, `Makefile`, `.env.example` | 17 |
| 2 | **Bassant** | `@bassant_demerdash` | **Data pipeline and the non-IID split** - how MNIST is fetched and verified, and why each client holds only 2-3 digits | `data/download.sh`, `data/README.md`, `data/sample/`, `.gitignore`, `src/common/fl_data.py` | 17 |
| 3 | `<name 3>` | `@<handle>` | **Model, schedule and seeding** - the softmax model, the local training step, who takes part in which round, and why two runs give the same numbers | `src/common/fl_common.py`, `src/common/fl_config.py` | 17 |
| 4 | `<name 4>` | `@<handle>` | **Serial baseline and correctness** - the one-process baseline, the serial oracle, and the PASS/FAIL test that compares them | `src/serial/train_centralized.py`, `src/serial/fedavg_oracle.py`, `tests/test_correctness.py` | 17 |
| 5 | `<name 5>` | `@<handle>` | **The MPI federated version** - server and client ranks, `Comm.Split` partial participation, broadcast and weighted aggregation | `src/distributed/fedavg_mpi.py`, `src/distributed/hostfile` | 16 |
| 6 | `<name 6>` | `@<handle>` | **Benchmarks, extension and docs** - the worker sweep, the speedup chart, the non-IID severity extension, README and slides | `benchmarks/`, `docs/`, `README.md` | 16 |
| | | | | **Total** | **100** |

## Who can answer what (Q&A preparation)

The TA picks the person, so everyone must be able to answer about their own part
*and* explain how it connects to the next one.

| Question | Owner | One-line answer to be able to give |
|---|---|---|
| Why a bridge network and not host networking? | 1 | It gives us Docker's embedded DNS, so nodes are reached by name and an IP is never hard-coded. |
| Why is the healthcheck `ssh-keyscan` and not a TCP probe? | 1 | "Started" is not "ready": a real SSH handshake proves sshd actually accepts connections. |
| What does `make run` do that `docker compose up` does not? | 1 | `up` only starts the cluster; `make run` executes the training job inside node0 as the `student` user. |
| Why is the dataset not in the repo? | 2 | 11 MB of data does not belong in git; `data/download.sh` fetches it and verifies every checksum, and `data/sample/` keeps the demo runnable offline. |
| What is non-IID here, exactly? | 2 | Each client holds two or three digit classes only, so no client has ever seen most of the digits. |
| Why hand leftover classes to the first clients? | 2 | Otherwise some digits would be missing from training altogether and accuracy would collapse for a reason that has nothing to do with distribution. |
| Why does the model fit in 7850 numbers? | 3 | It is softmax regression: 784 pixels x 10 classes plus 10 biases, so a whole model is 63 KB and moves in one MPI message. |
| Why seed each client per round instead of once? | 3 | So a client's shuffle depends only on (seed, round, client) - the same in the oracle and in MPI, whatever the number of workers. |
| Why compare against a serial oracle and not against centralized training? | 4 | Centralized training is a different algorithm; the oracle runs the same algorithm in one process, so any difference is a bug. |
| What does PASS actually require? | 4 | Final models equal to 1e-6 and accuracies within 0.5 pp. |
| What does `Comm.Split` do in one sentence? | 5 | It cuts one communicator into a smaller one containing only the server and this round's selected clients. |
| What happens to a client that is not selected? | 5 | It gets `MPI.COMM_NULL` from `Split` and skips the round - it never enters a collective, so nothing can hang. |
| Why is the model broadcast rather than the data? | 5 | The data is the private part and it never moves; the model is 63 KB, so moving it every round is cheap. |
| Why median and not mean for the benchmark? | 6 | One slow run (another process on the laptop) should not move the reported number. |
| What does the extension measure? | 6 | How much accuracy federation loses as clients hold fewer digit classes, with everything else fixed. |
| Where does speedup stop, and why? | 6 | At 4 workers each client's share is small enough that the per-round model exchange is no longer negligible. |
