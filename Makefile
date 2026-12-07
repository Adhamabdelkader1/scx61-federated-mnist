# SCx61 federated MNIST - one entry point for everything.
#
# Every target except `up`, `down`, `build`, `shell` and `logs` runs INSIDE
# node0, where python3, mpirun and the data all are. That is deliberate: the
# reviewer's quick start is `docker compose up -d --build` then `make run`,
# with no "now ssh into the container" step in between.
#
# Override any knob on the command line, e.g.
#     make run SUBSET=60000 ROUNDS=20
#     make bench WORKERS="1 2 4 5" REPS=3

COMPOSE   ?= docker compose
SERVICE   ?= node0
APP       ?= /home/student/app
RUN       = $(COMPOSE) exec -T -u student -w $(APP) $(SERVICE)
PY        ?= python3

SUBSET        ?= 20000
TEST_SUBSET   ?= 5000
ROUNDS        ?= 20
CLIENTS       ?= 5
CLASSES       ?= 2
PARTICIPATION ?= 0.8
LOCAL_EPOCHS  ?= 2
SEED          ?= 42
WORKERS       ?= 1 2 4
REPS          ?= 3

.PHONY: help up down build shell status logs data run run-dist test bench plot extension clean

help:
	@echo "make up         build the image and start node0/node1/node2"
	@echo "make data       download MNIST into data/mnist/raw (never committed)"
	@echo "make run        E1: the serial centralized baseline, timed"
	@echo "make run-dist   the MPI federated version on the cluster"
	@echo "make test       E2: serial oracle vs distributed -> PASS/FAIL"
	@echo "make bench      E3: 1/2/4 workers x 3 runs -> benchmarks/results.csv"
	@echo "make plot       E4: results.csv -> docs/speedup.png"
	@echo "make extension  our extension: non-IID severity sweep"
	@echo "make shell      a shell inside node0 as the student user"
	@echo "make down       stop and remove the cluster"

up:
	$(COMPOSE) up -d --build
	@echo "waiting for the cluster to report healthy..."
	@for i in $$(seq 1 60); do \
	  n=$$($(COMPOSE) ps --format '{{.Health}}' 2>/dev/null | grep -c healthy || true); \
	  [ "$$n" = "3" ] && break; sleep 1; done
	$(COMPOSE) ps
	@echo "cluster is up. Next: make data && make run"

build:
	$(COMPOSE) build

down:
	$(COMPOSE) down

status:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs --tail=40

shell:
	$(COMPOSE) exec -u student -w $(APP) $(SERVICE) bash

data:
	bash data/download.sh

run:
	$(RUN) $(PY) src/serial/train_centralized.py \
	    --subset $(SUBSET) --test-subset $(TEST_SUBSET) --rounds $(ROUNDS) \
	    --local-epochs $(LOCAL_EPOCHS) --seed $(SEED)

run-dist:
	$(RUN) mpirun --hostfile src/distributed/hostfile -n $$(( $(CLIENTS) + 1 )) \
	    $(PY) src/distributed/fedavg_mpi.py \
	    --clients $(CLIENTS) --rounds $(ROUNDS) --subset $(SUBSET) \
	    --test-subset $(TEST_SUBSET) --classes-per-client $(CLASSES) \
	    --participation $(PARTICIPATION) --local-epochs $(LOCAL_EPOCHS) \
	    --seed $(SEED)

test:
	$(RUN) $(PY) tests/test_correctness.py

bench:
	$(RUN) env WORKERS="$(WORKERS)" REPS=$(REPS) SUBSET=$(SUBSET) \
	    TEST_SUBSET=$(TEST_SUBSET) ROUNDS=$(ROUNDS) CLASSES=$(CLASSES) \
	    LOCAL_EPOCHS=$(LOCAL_EPOCHS) SEED=$(SEED) \
	    bash benchmarks/run_benchmarks.sh

plot:
	$(RUN) $(PY) benchmarks/plot_speedup.py

extension:
	$(RUN) env CLIENTS=$(CLIENTS) ROUNDS=$(ROUNDS) SUBSET=$(SUBSET) \
	    bash benchmarks/run_extension.sh

clean:
	rm -f results/*.npz results/*.log
	$(COMPOSE) down -v
