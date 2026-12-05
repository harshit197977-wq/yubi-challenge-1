IMAGE ?= yubi-bond
.PHONY: build run test test-deep bench all docker parity-arm64

build:
	docker build -t $(IMAGE) .
run:
	docker run --rm $(IMAGE)
docker: build run
test:
	PYTHONPATH=src python -m pytest tests -q -p no:cacheprovider --hypothesis-profile=ci -m "not perf"
test-deep:
	PYTHONPATH=src python -m pytest tests -q -p no:cacheprovider --hypothesis-profile=deep -m "not perf"
bench:
	PYTHONPATH=src python -m yubi_bond run --seed 20261205 --out artifacts/report.json
all:
	bash scripts/run_all.sh
parity-arm64:
	docker buildx build --platform linux/arm64 --load -t $(IMAGE):arm64 . && docker run --rm --platform linux/arm64 $(IMAGE):arm64
