# Development-only Makefile for the raw templates.
# Shipped artifacts are built by the compiler toolchain (clang adapter) from the
# emitted split layout: src/engine.h + src/engine.c + src/engine_metal.m.
CC ?= clang
CFLAGS ?= -O3 -mcpu=native -I. -Iengine
OBJC_FLAGS := -fobjc-arc -framework Metal -framework Foundation -lm
BIN_DIR ?= ../bin

ENGINE_C_SRCS := engine/chat_prefix.c engine/utils.c engine/sampler.c \
	engine/core/weights_asset.c engine/core/args.c engine/core/prefix_policy.c \
	engine/core/runtime.c engine/core/engine_generate.c engine/core/main.c
ENGINE_M_SRCS := engine/bpe_tokenizer.m engine/trace.m engine/aot_constants.m \
	engine/metal_runtime.m engine/layer_ops.m engine/layer_dispatch.m \
	engine/mtp_engine.m engine/profiler.m engine/forward_pass.m engine/metal_prefix.m \
	engine/serve_stdio.m engine/draft_api.m engine/metal_backend.m
ENGINE_HDRS := model_config.h engine/engine_abi.h engine/engine_metal_types.h \
	engine/utils.h engine/sampler.h engine/chat_prefix.h engine/bpe_tokenizer.h \
	engine/aot_constants.h engine/metal_runtime.h engine/metal_prefix.h \
	engine/layer_ops.h engine/layer_dispatch.h engine/mtp_engine.h engine/profiler.h \
	engine/forward_pass.h engine/serve_stdio.h engine/trace.h engine/draft_api.h

TARGETS := $(BIN_DIR)/engine $(BIN_DIR)/libllm_draft.dylib

.PHONY: all clean

all: $(TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/engine: $(ENGINE_C_SRCS) $(ENGINE_M_SRCS) $(ENGINE_HDRS) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(ENGINE_C_SRCS) $(ENGINE_M_SRCS) $(OBJC_FLAGS) -o $@

$(BIN_DIR)/libllm_draft.dylib: $(ENGINE_C_SRCS) $(ENGINE_M_SRCS) $(ENGINE_HDRS) | $(BIN_DIR)
	$(CC) $(CFLAGS) -DCOMPILE_DRAFT_LIB=1 $(ENGINE_C_SRCS) $(ENGINE_M_SRCS) $(OBJC_FLAGS) -dynamiclib -fvisibility=hidden -o $@

clean:
	rm -f $(TARGETS)
