CC ?= clang
CFLAGS ?= -O3 -mcpu=native -I. -Iengine
OBJC_FLAGS := -fobjc-arc -framework Metal -framework Foundation -lm
BIN_DIR ?= ../bin

ENGINE_C_SRCS := engine/utils.c engine/sampler.c engine/chat_prefix.c
ENGINE_M_SRCS := engine/bpe_tokenizer.m engine/aot_constants.m engine/metal_runtime.m engine/prefix_cache.m engine/layer_ops.m engine/layer_dispatch.m engine/mtp_engine.m engine/profiler.m engine/forward_pass.m engine/serve_stdio.m engine/main.m
ENGINE_HDRS := model_config.h engine/engine_types.h engine/utils.h engine/sampler.h engine/chat_prefix.h engine/bpe_tokenizer.h engine/aot_constants.h engine/metal_runtime.h engine/prefix_cache.h engine/layer_ops.h engine/layer_dispatch.h engine/mtp_engine.h engine/profiler.h engine/forward_pass.h engine/serve_stdio.h

TARGETS := $(BIN_DIR)/engine $(BIN_DIR)/superblock512-repack $(BIN_DIR)/lmhead-exact-i8-repack

.PHONY: all clean

all: $(TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/superblock512-repack: repack/superblock512-repack.c model_config.h | $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@

$(BIN_DIR)/lmhead-exact-i8-repack: repack/lmhead-exact-i8-repack.c model_config.h | $(BIN_DIR)
	$(CC) $(CFLAGS) $< -lm -o $@

$(BIN_DIR)/engine: $(ENGINE_C_SRCS) $(ENGINE_M_SRCS) $(ENGINE_HDRS) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(ENGINE_C_SRCS) $(ENGINE_M_SRCS) $(OBJC_FLAGS) -o $@

clean:
	rm -f $(TARGETS)
