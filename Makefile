CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17 -pthread -Wall -Wno-unused-function -Wno-unused-variable
BIN      := bin

.PHONY: all cli verify bench bench-deep h2h-worker test-simd dfpn train train-v5 gpu-trainer loss-killer loss-killer-v5 calibrate ab-mpc ab-stab doe hunter proof ladder evolve clean

all: cli verify test-simd gpu-trainer

$(BIN):
	mkdir -p $(BIN)

cli: $(BIN)
	$(CXX) $(CXXFLAGS) engine/othello_cli.cpp -o $(BIN)/othello_cli

verify: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/07_verify_engine.cpp -o $(BIN)/07_verify_engine
	./$(BIN)/07_verify_engine models/eval_20xu_v5.bin

test-simd: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/01_test_simd_exact.cpp -o $(BIN)/01_test_simd_exact
	./$(BIN)/01_test_simd_exact models/eval_20xu_v5.bin

bench: cli
	./$(BIN)/othello_cli bench models/eval_20xu_v5.bin

bench-deep: cli
	./$(BIN)/othello_cli bench-deep models/eval_20xu_v5.bin

h2h-worker: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/07_h2h_worker.cpp -o $(BIN)/h2h_worker

dfpn: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/01_dfpn_solver.cpp -o $(BIN)/01_dfpn_solver

train: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/02_train_v4.cpp -o $(BIN)/02_train_v4

train-v5: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/02_train_v5.cpp -o $(BIN)/02_train_v5

gpu-trainer: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/02_gpu_trainer_v5.cpp -o $(BIN)/02_gpu_trainer_v5

loss-killer: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/03_batch_loss_killer_v4.cpp -o $(BIN)/03_batch_loss_killer_v4

loss-killer-v5: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/03_batch_loss_killer_v5.cpp -o $(BIN)/03_batch_loss_killer_v5

calibrate: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/05_calibrate_mpc_v4.cpp -o $(BIN)/05_calibrate_mpc_v4

ab-mpc: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/05_ab_mpc_v4.cpp -o $(BIN)/05_ab_mpc_v4

ab-stab: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/05_ab_stab_game.cpp -o $(BIN)/05_ab_stab_game

doe: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/06_fast_batch_doe.cpp -o $(BIN)/06_fast_batch_doe

hunter: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/06_book_blunder_hunter.cpp -o $(BIN)/06_book_blunder_hunter

proof: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/07_proof_1k_v300.cpp -o $(BIN)/07_proof_1k_v300

ladder: $(BIN)
	$(CXX) $(CXXFLAGS) pipeline/07_ladder_v300.cpp -o $(BIN)/07_ladder_v300

evolve:
	python3 pipeline/run_pipeline.py --generations 1 --books

clean:
	rm -rf $(BIN)
