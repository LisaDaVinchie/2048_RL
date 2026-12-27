BASE_FOLDER = $(shell pwd)
PYTHON = $(shell which python3)

SRC_FOLDER = $(BASE_FOLDER)/src
CONFIG_FOLDER = $(BASE_FOLDER)/config
TEST_FOLDER = $(BASE_FOLDER)/test
DATA_FOLDER = $(BASE_FOLDER)/data
RUNS_FOLDER = $(DATA_FOLDER)/runs

PARAMS_FILE = $(CONFIG_FOLDER)/params.json
PATHS_FILE = $(CONFIG_FOLDER)/paths.json

# Weights and number of games used by the play target
WEIGHTS ?= $(DATA_FOLDER)/weights/weights_171.pth
N_GAMES ?= 100

.PHONY: config train play test plot help

config:
	@echo "Configuring paths..."
	@echo "{" > $(PATHS_FILE)
	@echo "    \"runs_folder\": \"$(RUNS_FOLDER)\"" >> $(PATHS_FILE)
	@echo "}" >> $(PATHS_FILE)

train: config
	@echo "Training model..."
	PYTHONPATH=$(SRC_FOLDER) $(PYTHON) -m training.train_agent --params $(PARAMS_FILE) --paths $(PATHS_FILE)

play:
	@echo "Playing with the trained agent..."
	PYTHONPATH=$(SRC_FOLDER) $(PYTHON) -m inference.run_agent --params $(PARAMS_FILE) --weights $(WEIGHTS) --n-games $(N_GAMES) --compare-random

test:
	@echo "Running tests..."
	$(PYTHON) -m pytest $(TEST_FOLDER)

plot: config
	@echo "Plotting results..."
	PYTHONPATH=$(SRC_FOLDER) $(PYTHON) -m training.plot_results --paths $(PATHS_FILE)

help:
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@echo "  config: Configure paths"
	@echo "  train: Train the model and save results, weights and plot in data/runs/<date and time>"
	@echo "  test: Run tests"
	@echo "  help: Show this help message"
	@echo "  plot: Plot the latest run again"
	@echo "  play: Play with trained weights and compare with random moves (WEIGHTS=..., N_GAMES=...)"
	@echo ""
