BASE_FOLDER = $(shell pwd)
PYTHON = $(shell which python3)

SRC_FOLDER = $(BASE_FOLDER)/src
CONFIG_FOLDER = $(BASE_FOLDER)/config
TEST_FOLDER = $(BASE_FOLDER)/test
DATA_FOLDER = $(BASE_FOLDER)/data
FIGS_FOLDER = $(BASE_FOLDER)/figs
WEIGHTS_FOLDER = $(DATA_FOLDER)/weights
RANDOM_RESULTS_FOLDER = $(DATA_FOLDER)/random_results
AUTOPLAY_FOLDER = $(DATA_FOLDER)/autoplay

PARAMS_FILE = $(CONFIG_FOLDER)/params.json
PATHS_FILE = $(CONFIG_FOLDER)/paths.json
FINAL_RESULT_BASENAME = results
RESULT_FILE_EXT=.txt
FIGS_BASENAME = figure
FIGS_EXT=.png
GRID_FILE_BASENAME = $(DATA_FOLDER)/grid
WEIGHTS_BASENAME = weights
WEIGHTS_EXT = .pth
AUTOPLAY_BASENAME = autoplay


# Name of the final result file

# Find the available filename
IDX=$(shell i=0; while [ -e "$(DATA_FOLDER)/$(FINAL_RESULT_BASENAME)_$$i$(RESULT_FILE_EXT)" ]; do i=$$((i+1)); done; echo "$$i")
FINAL_RESULT_PATH = $(DATA_FOLDER)/$(FINAL_RESULT_BASENAME)_$(IDX)$(RESULT_FILE_EXT)
GRID_FILE_PATH = $(GRID_FILE_BASENAME)_$(IDX).txt
WEIGHTS_FILE_PATH = $(WEIGHTS_FOLDER)/$(WEIGHTS_BASENAME)_$(IDX)$(WEIGHTS_EXT)

# Weights and number of games used by the play target
WEIGHTS ?= $(WEIGHTS_FOLDER)/$(WEIGHTS_BASENAME)_171$(WEIGHTS_EXT)
N_GAMES ?= 100

.PHONY: config train play test plot help

config:
	@echo "Configuring paths..."
	@echo "{" > $(PATHS_FILE)
	@echo "    \"final_result_basename\": \"$(DATA_FOLDER)/$(FINAL_RESULT_BASENAME)\"," >> $(PATHS_FILE)
	@echo "    \"result_file_ext\": \"$(RESULT_FILE_EXT)\"," >> $(PATHS_FILE)
	@echo "    \"final_result_path\": \"$(FINAL_RESULT_PATH)\"," >> $(PATHS_FILE)
	@echo "    \"figure_basename\": \"$(FIGS_FOLDER)/$(FIGS_BASENAME)\"," >> $(PATHS_FILE)
	@echo "    \"figure_ext\": \"$(FIGS_EXT)\"," >> $(PATHS_FILE)
	@echo "    \"grid_file_path\": \"$(GRID_FILE_PATH)\"," >> $(PATHS_FILE)
	@echo "    \"weights_folder\": \"$(WEIGHTS_FOLDER)\"," >> $(PATHS_FILE)
	@echo "    \"weights_basename\": \"$(WEIGHTS_FOLDER)/$(WEIGHTS_BASENAME)\"," >> $(PATHS_FILE)
	@echo "    \"weights_ext\": \"$(WEIGHTS_EXT)\"," >> $(PATHS_FILE)
	@echo "    \"weights_file_path\": \"$(WEIGHTS_FILE_PATH)\"" >> $(PATHS_FILE)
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
	@echo "  train: Train the model"
	@echo "  test: Run tests"
	@echo "  help: Show this help message"
	@echo "  plot: Plot results"
	@echo "  play: Play with trained weights and compare with random moves (WEIGHTS=..., N_GAMES=...)"
	@echo ""
