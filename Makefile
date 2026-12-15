PYTHON ?= ./venv_training/bin/python
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export MPLBACKEND := Agg
export CUDA_VISIBLE_DEVICES :=

.PHONY: smoke test dry-run check
smoke:
	$(PYTHON) -m unittest -v \
	  olympus.tests.test_ma_dreamer.LearnerUpdateTest \
	  olympus.tests.test_raynet_bridge.RayNetFlowServiceTest.test_fake_omnet_episode_actions_and_cleanup \
	  olympus.tests.test_paper_benchmarks.PaperPlotTests \
	  olympus.tests.test_release

test:
	$(PYTHON) -m unittest discover -s olympus/tests

dry-run:
	$(PYTHON) -m benchmarks --profile sweep --approach cubic --dry-run
	$(PYTHON) -m benchmarks --profile reference --approach cubic --dry-run
	$(PYTHON) -m benchmarks --profile emulation --approach cubic --dry-run
	$(PYTHON) -m benchmarks --profile scenarios --dry-run

check: test dry-run
