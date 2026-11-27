# CUDA syntax stubs (F7-T04)

These headers exist only so `clang++ -x cuda --cuda-host-only -nocudainc -nocudalib`
can parse the generated `engine_cuda.cu` on a machine without CUDA Toolkit/nvcc.

They are **not** a CUDA runtime: kernel launches are no-ops, WMMA is a type-level
stub, and nothing executes. A real validation still requires Linux + NVIDIA GPU:

```bash
CUDA_ARCH=sm_80 bun run app compiler compile \
  --checkpoint checkpoints/Qwen3.8-27B-original \
  --backend=cuda --layout=split --build --force
```
