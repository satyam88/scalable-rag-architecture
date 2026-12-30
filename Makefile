DOCS ?= 2000
WORKERS ?= 2
VECTORS ?= 100000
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
# Build rag_chunks_v2 from the Kafka topic while v1 keeps serving, then switch.
reindex:
	$(TOOLS) rag.admin create rag_chunks_v2
	docker compose run -d --no-deps --name rag-reindex -e COLLECTION=rag_chunks_v2 worker
	$(TOOLS) rag.admin wait --collection rag_chunks_v2
	$(TOOLS) rag.admin switch rag_chunks_v2
	@echo "v2 is live. rag-reindex must keep running: it keeps v2 fresh. See docs/GUIDE.md."
test:        ; ruff check . && pytest -m "not integration"
integration: ; pytest tests/test_integration.py
k8s-check:
	kubectl kustomize deploy/k8s | docker run --rm -i ghcr.io/yannh/kubeconform:latest -strict -summary -ignore-missing-schemas
down:        ; docker compose down
clean:       ; docker rm -f rag-reindex 2>/dev/null; docker compose down --volumes
