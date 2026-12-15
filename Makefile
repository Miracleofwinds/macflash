CXX      := clang++
CXXFLAGS := -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Iinclude
LDFLAGS  := -framework Metal -framework Foundation

BUILD_DIR := build

TARGETS := $(BUILD_DIR)/bench_io \
           $(BUILD_DIR)/bench_deltanet \
           $(BUILD_DIR)/bench_pipeline \
           $(BUILD_DIR)/bench_moe \
           $(BUILD_DIR)/bench_qwen4_35b \
           $(BUILD_DIR)/macflash_inspect

.PHONY: all clean

all: $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/telemetry.o: src/telemetry.mm include/macflash/telemetry.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/io_engine.o: src/io_engine.mm include/macflash/io_engine.h include/macflash/telemetry.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/deltanet_metal.o: src/deltanet_metal.mm include/macflash/deltanet_metal.h include/macflash/telemetry.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/qsa_flash_kv.o: src/qsa_flash_kv.mm include/macflash/qsa_flash_kv.h include/macflash/telemetry.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/gguf_loader.o: src/gguf_loader.mm include/macflash/gguf_loader.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/expert_cache.o: src/expert_cache.mm include/macflash/expert_cache.h include/macflash/io_engine.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/moe_metal.o: src/moe_metal.mm include/macflash/moe_metal.h include/macflash/expert_cache.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/bench_io: $(BUILD_DIR)/telemetry.o $(BUILD_DIR)/io_engine.o benchmarks/bench_io.mm | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD_DIR)/bench_deltanet: $(BUILD_DIR)/telemetry.o $(BUILD_DIR)/deltanet_metal.o benchmarks/bench_deltanet.mm | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD_DIR)/bench_pipeline: $(BUILD_DIR)/telemetry.o $(BUILD_DIR)/io_engine.o $(BUILD_DIR)/deltanet_metal.o $(BUILD_DIR)/qsa_flash_kv.o benchmarks/bench_pipeline.mm | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD_DIR)/bench_moe: $(BUILD_DIR)/telemetry.o $(BUILD_DIR)/expert_cache.o $(BUILD_DIR)/moe_metal.o benchmarks/bench_moe.mm | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD_DIR)/bench_qwen4_35b: $(BUILD_DIR)/telemetry.o $(BUILD_DIR)/io_engine.o $(BUILD_DIR)/deltanet_metal.o $(BUILD_DIR)/qsa_flash_kv.o $(BUILD_DIR)/expert_cache.o $(BUILD_DIR)/moe_metal.o benchmarks/bench_qwen4_35b.mm | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD_DIR)/macflash_inspect: $(BUILD_DIR)/gguf_loader.o tools/macflash_inspect.mm | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

clean:
	rm -rf $(BUILD_DIR)
