# Reproducibility entry points.
#
# The test suite auto-selects its execution mode in tests/conftest.py:
#   * CUDA present      -> real Triton kernels on the GPU
#   * no CUDA           -> the same @triton.jit kernels through TRITON_INTERPRET=1
#
# `make bench` deliberately refuses to run without a CUDA device: CPU timings would
# not be HBM measurements and this repo does not publish invented numbers.
PYTHON ?= python

.PHONY: help test test-correctness test-gradcheck bench bench-quick plots static profile nsys clean

help:
	@echo "make test        # correctness + float64 gradcheck (<60 s)"
	@echo "make bench       # shape x dtype sweep, then roofline/speedup plots (CUDA only)"
	@echo "make bench-quick # 100 iters, no inductor"
	@echo "make static      # offline ptxas register/shared-memory/occupancy table"
	@echo "make plots       # regenerate plots from committed CSVs"
	@echo "make profile     # ncu reports (needs ncu on PATH)"
	@echo "make nsys        # decode-regime nsys timeline"

test:
	$(PYTHON) -m pytest -q tests

test-correctness:
	$(PYTHON) -m pytest -q tests/test_correctness.py

test-gradcheck:
	$(PYTHON) -m pytest -q tests/test_gradcheck.py

bench:
	$(PYTHON) benchmarks/bench.py
	$(PYTHON) benchmarks/roofline.py

bench-quick:
	$(PYTHON) benchmarks/bench.py --quick
	$(PYTHON) benchmarks/roofline.py

plots:
	$(PYTHON) benchmarks/roofline.py

static:
	$(PYTHON) benchmarks/static_compile.py

profile:
	bash scripts/profile.sh

nsys:
	bash scripts/nsys.sh

clean:
	rm -rf .pytest_cache __pycache__ kernels/__pycache__ tests/__pycache__ benchmarks/__pycache__
