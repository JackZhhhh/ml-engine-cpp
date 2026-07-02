# ml_engine

A neural network inference engine built from scratch in C++. No PyTorch. No TensorFlow. Just math.

## What it does

Loads a pre-trained ONNX model and runs inference using hand-optimized matrix multiply kernels. Built to understand how ML frameworks actually work under the hood — from parsing binary model files to exploiting CPU cache behavior for performance.

**Input:** A 28×28 handwritten digit image  
**Output:** Predicted digit (0–9) with confidence  
**Engine:** Pure C++ — ONNX parser, matrix multiply, activations, quantization — all from scratch

## Benchmark Results

All benchmarks run on Apple M-chip (arm64), 256×256 matrix multiply, averaged over 200 runs.

| Version          | Avg Latency | Speedup vs Naive | Model Size |
|------------------|-------------|------------------|------------|
| Naive matmul     | 9.72 ms     | 1.0x             | 99.4 KB    |
| Tiled (128)      | 0.98 ms     | **9.9x**         | 99.4 KB    |
| Tiled + NEON     | 1.18 ms     | 8.2x             | 99.4 KB    |
| INT8 Quantized   | —           | ~1x (small model)| **24.9 KB**|

**Key insight:** Tiled matmul outperformed manual NEON SIMD because the Apple M-chip compiler auto-vectorizes `-O3` tiled loops. INT8 achieves 4x size reduction with <0.02% accuracy loss — speed gains appear at larger matrix sizes where memory bandwidth is the bottleneck.

## Architecture

.onnx file
↓
ONNX Parser (protobuf)       → parses graph structure + weight tensors
↓
Weight Loader                → converts TensorProto → Tensor structs
↓
Graph Executor               → walks nodes in order, dispatches ops
↓
Gemm → Relu → Gemm           → matrix multiply + activation chain
↓
Softmax → prediction         → digit 0-9 with confidence %

## What I built

- **Tensor struct** — flat float array with shape metadata, row-major indexing
- **ONNX parser** — protobuf-based parser handling both inline and external weight storage
- **Naive matmul** — 3-loop baseline, mathematically correct reference implementation  
- **Tiled matmul** — cache-oblivious blocking with tunable TILE_SIZE (128 optimal on M-chip)
- **NEON SIMD** — ARM intrinsics processing 4 floats/cycle (compiler auto-vec already optimal here)
- **INT8 quantization** — scale-based weight compression, 4x smaller model, <0.02% accuracy loss
- **Graph executor** — dynamic op dispatch with tensor name lookup, supports Gemm + Relu

## Build

Requires: macOS, brew install protobuf abseil, Python 3 + onnx + torch

```bash
# Generate protobuf bindings
mkdir generated
/opt/homebrew/opt/protobuf/bin/protoc --cpp_out=generated \
  -I=/opt/anaconda3/lib/python3.13/site-packages/onnx \
  /opt/anaconda3/lib/python3.13/site-packages/onnx/onnx.proto

# Build any file
chmod +x build.sh
./build.sh src/run_inference.cpp
```

## Run

```bash
# Run inference on an image
./run_inference models/mnist_mlp.onnx models/digit.png

# Benchmark matmul versions
./benchmark_all

# INT8 quantization benchmark
./benchmark_int8 models/mnist_mlp.onnx
```

## Challenges

- **Protobuf version mismatch** — Anaconda's protoc (29.3) conflicted with brew's libprotobuf (35.1) + Abseil; resolved by using brew's protoc binary with explicit Abseil linking
- **ONNX external data** — PyTorch's exporter stored some tensors outside the .onnx file (data_location=1); diagnosed via field inspection and resolved by re-saving with embedded weights
- **NEON vs auto-vectorization** — manual SIMD was slower than tiled matmul because -O3 already auto-vectorizes; validated with profiling rather than assuming SIMD = faster