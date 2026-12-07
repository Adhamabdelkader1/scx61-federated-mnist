
# Contributions

Six members, six parts. Each part is a complete slice of the system: the owner
can explain it, run it and answer questions about it without needing another
member's files. The team agrees the percentages, and the git history must match
this table - a repo where one account made every commit loses the individual
contribution marks.

| # | Member | GitHub | Part owned | Files | % |
|---|---|---|---|---|---|
| 1 | Doaa Ahmed | @DoaaAhmed91 | *Cluster and build* - the 3-node Docker cluster, the image, the one-command entry points | docker-compose.yml, Dockerfile, entrypoint.sh, Makefile, .env.example | 17 |
| 2 | Bassant Mostafa | @bassant_demerdash | *Data pipeline and the non-IID split* - how MNIST is fetched and verified, and why each client holds only 2-3 digits | data/download.sh, data/README.md, data/sample/, .gitignore, src/common/fl_data.py | 17 |
| 3 | Mohamed Ebrahim | @ghonimoo | *Model, schedule and seeding* - the softmax model, the local training step, who takes part in which round, and why two runs give the same numbers | src/common/fl_common.py, src/common/fl_config.py | 17 |
| 4 | Adham Abdelkader | @Adhamabdelkader1 | *Serial baseline and correctness* - the one-process baseline, the serial oracle, and the PASS/FAIL test that compares them | src/serial/train_centralized.py, src/serial/fedavg_oracle.py, tests/test_correctness.py | 17 |
| 5 | Sama Mohamed | @Sama M.Saber-50 | *The MPI federated version* - server and client ranks, Comm.Split partial participation, broadcast and weighted aggregation | src/distributed/fedavg_mpi.py, src/distributed/hostfile | 16 |
| 6 | Zahraa Mohamed | @Zahraa-028 | *Benchmarks, extension and docs* - the worker sweep, the speedup chart, the non-IID severity extension, README and slides | benchmarks/, docs/, README.md | 16 |
| | | | | *Total* | *100* |
