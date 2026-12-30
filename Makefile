DOCS ?= 2000
WORKERS ?= 2
VECTORS ?= 100000
TO ?= rag_chunks_v2
export UID := $(shell id -u)
TOOLS = docker compose run --rm --no-deps tools python -m

.PHONY: up scale corpus wait status eval cache-eval cdc load bench size reindex test integration k8s-check down clean
up:          ; docker compose build setup && docker compose up -d --wait --scale worker=$(WORKERS)
scale:       ; docker compose up -d --no-recreate --scale worker=$(WORKERS) worker
corpus:      ; $(TOOLS) lab.corpus --docs $(DOCS)
wait:        ; $(TOOLS) rag.admin wait
status:      ; $(TOOLS) rag.admin status
eval:        ; $(TOOLS) lab.evaluate --min-recall 0.9
cache-eval:  ; $(TOOLS) lab.cache_eval
cdc:         ; $(TOOLS) lab.cdc_drill
load:        ; $(TOOLS) lab.loadtest --url http://api:8000
bench:       ; $(TOOLS) lab.vector_bench --vectors $(VECTORS)
size:        ; $(TOOLS) lab.sizing
# Build a new collection from the Kafka topic while the live one keeps serving, then switch.
# For the next one: make reindex TO=rag_chunks_v3
reindex:
	$(TOOLS) rag.admin create $(TO)
	docker compose run -d --no-deps --name rag-reindex -e COLLECTION=$(TO) worker
	$(TOOLS) rag.admin wait --collection $(TO)
	$(TOOLS) rag.admin switch $(TO)
	@echo "$(TO) is live. rag-reindex must keep running: it keeps $(TO) fresh. See docs/GUIDE.md."
test:        ; ruff check . && pytest -m "not integration"
integration: ; pytest tests/test_integration.py
k8s-check:
	kubectl kustomize deploy/k8s | docker run --rm -i ghcr.io/yannh/kubeconform:latest -strict -summary -ignore-missing-schemas
down:        ; docker compose down
clean:       ; docker rm -f rag-reindex 2>/dev/null; docker compose down --volumes
