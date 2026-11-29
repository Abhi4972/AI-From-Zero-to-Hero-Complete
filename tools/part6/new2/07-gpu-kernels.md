---
title: GPU Kernels for AI Engineers: Memory Hierarchy, the Roofline Model, Fusion, Tiling, Online Softmax and a First Triton Kernel
minutes: 80
group: 
lessons: l2406, a0718, a1704
---
:::goals What you will be able to do
- Describe what a GPU kernel is and where data lives on a GPU, from HBM to registers, with real H100 figures
- Use arithmetic intensity and the roofline model to say whether an operation is limited by memory or by compute, and why LLM decoding is memory-bound
- Explain kernel fusion, tiling and the online softmax behind FlashAttention, and read and write a simple Triton kernel
:::

:::prereq Before you start
- **Needs**: {{NEEDS}}
- **Type**: Lesson (concepts with code). **Time**: about 80 minutes. The Python here runs on any computer; the Triton kernels need an NVIDIA GPU and are shown, not run.
:::

:::plain The idea in one line
A GPU can do arithmetic far faster than it can fetch numbers from its main memory, so fast kernels are mostly about moving less data: read each number once, keep it close to the compute units, and do as much work on it as possible before writing anything back.
:::

## The problem

A team serves a 7-billion-parameter model on an H100. The dashboard shows the GPU "100% utilised", yet generation runs at a small fraction of the chip's advertised trillions of operations per second. Nothing is broken. "Utilisation" in most tools means a kernel was running, not that the arithmetic units were busy, and token-by-token generation spends its time waiting for memory. Knowing why, and what kernels do about it, is what separates tuning by guesswork from tuning by arithmetic.

## What a kernel is

A kernel is a function that the GPU runs many times in parallel. You launch it over a grid of blocks; each block runs on one streaming multiprocessor (SM) as groups of 32 threads called warps, which execute the same instruction together. Every PyTorch operation you call (a matmul, an add, a softmax) becomes one or more kernel launches, and each launch typically reads its inputs from the GPU's main memory and writes its outputs back.

| Where data lives (H100 SXM) | Size | Speed | Who sees it |
|---|---|---|---|
| HBM3 (main GPU memory) | 80 GB | 3.35 TB/s | every SM |
| L2 cache | 50 MB | several times HBM | every SM |
| Shared memory / L1, per SM | up to 228 KB of 256 KB | much faster again | the threads of one block |
| Registers, per SM | 256 KB | fastest | one thread each |

The chip has 132 SMs. Its tensor cores reach about 989 trillion dense BF16 operations per second (NVIDIA quotes 1,979 with structured sparsity). The gap between those two rows of numbers is the whole story of this lesson.

## Arithmetic intensity and the roofline

Arithmetic intensity is the number of floating-point operations an operation does per byte it moves to or from main memory. The roofline model (Williams, Waterman and Patterson, 2009) says the best speed you can reach is

$$\text{attainable FLOP/s} = \min(\text{peak FLOP/s},\ \text{intensity} \times \text{memory bandwidth})$$

The crossover, peak divided by bandwidth, is the ridge point: about 295 FLOPs per byte on an H100 in BF16. Below it, an operation is memory-bound; above it, compute-bound.

```python
PEAK = 989e12          # dense BF16 FLOP/s, H100 SXM
BW = 3.35e12           # HBM bytes/s
BYTES = 2              # BF16

def roofline(name, flops, bytes_moved):
    ai = flops / bytes_moved
    attainable = min(PEAK, ai * BW)
    bound = "memory-bound" if ai < PEAK / BW else "compute-bound"
    print(f"{name:42} intensity {ai:8.1f} FLOP/B -> at most {attainable / 1e12:6.1f} TFLOP/s ({bound}), "
          f"time {max(flops / PEAK, bytes_moved / BW) * 1e6:9.1f} us")

print(f"ridge point: {PEAK / BW:.0f} FLOP per byte\n")
n = 50_000_000
roofline("elementwise add of two 50M-element vectors", n, 3 * n * BYTES)
d = 4096
for tokens in [1, 8, 64, 512, 4096]:            # one weight matrix of a 7B model times a batch of token vectors
    roofline(f"[{tokens:4d} x {d}] @ [{d} x {d}] weight matmul", 2 * tokens * d * d,
             (d * d + 2 * tokens * d) * BYTES)
```

An elementwise add does one operation per six bytes moved: hopelessly memory-bound. A weight matmul in decoding, where each step processes one new token per sequence, reads the whole weight matrix to do two operations per weight: also memory-bound, which is why decoding speed is set by how fast the weights stream from HBM. Prefill, which processes thousands of prompt tokens at once, reuses each weight thousands of times and becomes compute-bound. Notice that the time barely moves between 1 and 64 tokens: the extra tokens ride along with weights that had to be read anyway. Batching many users' decode steps together raises intensity for the same reason, and it is the main lever serving engines pull.

## Fusion: do more per trip to memory

A chain like `y = gelu(x * scale + bias)` run as three separate kernels reads and writes the full tensor three times. A fused kernel reads `x` once, does all three steps in registers, and writes `y` once.

```python
elements = 4096 * 4096 * 8                       # e.g. an activation tensor
size = elements * BYTES
unfused = 3 * (size + size)                       # three kernels, each reads one tensor and writes one
fused = size + size
print(f"unfused traffic {unfused / 1e9:.2f} GB -> {unfused / BW * 1e6:.0f} us;  fused {fused / 1e9:.2f} GB -> {fused / BW * 1e6:.0f} us")
print("and two fewer kernel launches, each costing a few microseconds of overhead")
```

Fusion is the main thing `torch.compile` does for you: it traces your model and generates fused kernels (written in Triton on GPUs) for chains of elementwise and reduction operations. Hand-written fused kernels, such as those in the Liger Kernel library for training layers, go further where the compiler does not.

## Tiling: reuse data close to the compute

A matmul $C = AB$ does ${2}MNK$ operations on $MK + KN$ inputs, so each number could be reused many times, but only if it stays close. A naive kernel that computes each output element by reading a full row of $A$ and column of $B$ from main memory reads ${2}MNK$ numbers. A tiled kernel loads a $b \times b$ tile of $A$ and of $B$ into shared memory, uses each loaded number $b$ times, then moves on. The code below does the tiled multiply in NumPy, counts the numbers loaded, and checks the result.

```python
import numpy as np
rng = np.random.default_rng(0)
M = N = K = 256
A, B = rng.standard_normal((M, K)), rng.standard_normal((K, N))

def tiled_matmul(A, B, b):
    C = np.zeros((M, N)); loaded = 0
    for i in range(0, M, b):                     # each (i, j) tile of C is one block of the kernel
        for j in range(0, N, b):
            acc = np.zeros((b, b))               # lives in registers
            for k in range(0, K, b):
                a_tile, b_tile = A[i:i+b, k:k+b], B[k:k+b, j:j+b]   # loaded from HBM into shared memory
                loaded += a_tile.size + b_tile.size
                acc += a_tile @ b_tile
            C[i:i+b, j:j+b] = acc
    return C, loaded

naive = 2 * M * N * K
for b in [8, 32, 64, 128]:
    C, loaded = tiled_matmul(A, B, b)
    print(f"tile {b:3d}: numbers loaded {loaded:>10,}  ({naive / loaded:5.0f}x fewer than naive)  correct: {np.allclose(C, A @ B)}")
```

Traffic falls in proportion to the tile size, and the tile size is limited by shared memory and registers. Real matmul libraries (cuBLAS, CUTLASS) add more levels of tiling, overlap loading the next tile with computing the current one, and feed tensor cores with exactly the tile shapes they accept. You rarely beat them on a plain matmul; you write kernels for what they do not fuse.

## FlashAttention: tiling plus the online softmax

Standard attention computes the score matrix $S = QK^\top$ for a sequence of $N$ tokens, writes all $N \times N$ scores to HBM, reads them back for the softmax, writes the probabilities, and reads them again to multiply by $V$. At $N = 8192$ that is 64 million scores per head, moved several times. FlashAttention (Dao et al., 2022) never writes $S$: it processes $K$ and $V$ in tiles, keeping a running result in fast memory. The trick that makes this possible is computing a softmax in pieces, keeping a running maximum and a running sum and rescaling when the maximum changes.

```python
def softmax_weighted_sum_streaming(scores, values, block=64):
    """sum_j softmax(scores)_j * values[j], reading scores and values one block at a time."""
    m, s, acc = -np.inf, 0.0, np.zeros(values.shape[1])
    for start in range(0, len(scores), block):
        sc, v = scores[start:start + block], values[start:start + block]
        m_new = max(m, sc.max())
        scale = np.exp(m - m_new)                # rescale what we had under the old maximum
        p = np.exp(sc - m_new)
        s = s * scale + p.sum()
        acc = acc * scale + p @ v
        m = m_new
    return acc / s

seq, dim = 8192, 64
q, Kmat, Vmat = rng.standard_normal(dim), rng.standard_normal((seq, dim)), rng.standard_normal((seq, dim))
scores = Kmat @ q / np.sqrt(dim)
full = np.exp(scores - scores.max()); full = (full / full.sum()) @ Vmat
print("streaming result equals the full softmax:", np.allclose(softmax_weighted_sum_streaming(scores, Vmat), full))
score_bytes = seq * seq * BYTES
print(f"scores per head that standard attention writes and reads back: {score_bytes / 1e6:.0f} MB; FlashAttention: 0")
```

The arithmetic is identical; only the memory traffic changes, and attention becomes several times faster and its memory use linear in sequence length instead of quadratic. FlashAttention-2 and -3 then reorganise the work to keep newer GPUs' tensor cores busier; the serving engines in this phase use these kernels.

## Writing a kernel in Triton

Triton (Tillet, Kung and Cox, 2019) lets you write GPU kernels in Python. You program a block of data at a time rather than one thread at a time; the compiler decides how threads, shared memory and vector instructions are used. A kernel receives pointers, computes which slice of data its program instance owns, loads it with a mask for the ragged end, computes, and stores. Here is a fused scale-shift-ReLU, one read and one write:

```pyshow
import torch, triton
import triton.language as tl

@triton.jit
def scale_shift_relu_kernel(x_ptr, out_ptr, n, scale, shift, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                       # which block of the data this program owns
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n                                   # the last block may run past the end
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.maximum(x * scale + shift, 0.0)            # all three steps in registers
    tl.store(out_ptr + offs, y, mask=mask)

def scale_shift_relu(x: torch.Tensor, scale: float, shift: float) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK"]),)
    scale_shift_relu_kernel[grid](x, out, n, scale, shift, BLOCK=1024)
    return out
```

And a row-wise softmax that reads each row once, the building block of a fused attention or cross-entropy kernel (it assumes a row fits in one block):

```pyshow
@triton.jit
def row_softmax_kernel(x_ptr, out_ptr, n_cols, row_stride, BLOCK: tl.constexpr):
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * row_stride + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)                         # for numerical stability
    e = tl.exp(x)
    tl.store(out_ptr + row * row_stride + cols, e / tl.sum(e, axis=0), mask=mask)

def row_softmax(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    out = torch.empty_like(x)
    row_softmax_kernel[(rows,)](x, out, cols, x.stride(0), BLOCK=triton.next_power_of_2(cols))
    return out
```

To check a kernel, compare it with the PyTorch version on random inputs (`torch.testing.assert_close`), including sizes that are not multiples of the block, then measure its achieved bandwidth (bytes moved divided by time) against the 3.35 TB/s peak. A memory-bound kernel reaching 70 to 90% of peak is doing well; at 20%, look for uncoalesced or repeated loads.

## When to write a kernel

1. **Measure first.** Use the PyTorch profiler or Nsight Systems to find which kernels take the time, and Nsight Compute to see whether each is limited by memory or compute.
2. **Try the compiler.** `torch.compile` fuses most elementwise chains with no new code.
3. **Use existing kernels.** Attention (FlashAttention and the kernels in vLLM and SGLang), quantised matmuls and fused training layers already exist and are tuned for each GPU generation.
4. **Write one** when a hot path is memory-bound and made of several operations nobody has fused for you, then keep a test against the reference implementation in CI.

:::check
Which statements are right?

- ✓ An operation whose arithmetic intensity is below the GPU's ridge point is limited by memory bandwidth.
- ✗ Decoding one token at a time is slow because the GPU runs out of arithmetic units.
  Each decode step reads every weight to do about two operations per weight, so it waits on memory.
- ✓ FlashAttention computes the same result as standard attention while never writing the full score matrix to main memory.
- ✗ Kernel fusion reduces the number of floating-point operations.
  It does the same arithmetic but reads and writes main memory fewer times, and launches fewer kernels.
:::

:::recap What to keep
- Data moves from HBM (80 GB, 3.35 TB/s on an H100) through L2 and shared memory to registers; arithmetic is far faster than the trip.
- Roofline: attainable speed is the lower of peak compute and intensity times bandwidth; decode is memory-bound, prefill compute-bound, batching helps.
- Fusion and tiling cut memory traffic; FlashAttention combines tiling with an online softmax.
- Triton programs blocks of data in Python; measure, try `torch.compile` and existing kernels, then write your own with a reference test.
:::

## Exercises

1. Using `roofline`, find the smallest batch size at which a 4096 x 4096 weight matmul becomes compute-bound on an H100. How does it change for FP8 (one byte per number, about twice the peak)?
2. Extend `tiled_matmul` to count how many times each tile of A is loaded. How would you reorder the loops so a tile is reused before it leaves shared memory?
3. Write the streaming softmax for a whole block of queries at once (a matrix of scores), as FlashAttention does, and check it against the full computation.

:::checked Sources and further reading
- NVIDIA, [H100 Tensor Core GPU specifications](https://www.nvidia.com/en-us/data-center/h100/) and [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
- S. Williams, A. Waterman and D. Patterson, [Roofline: an insightful visual performance model for multicore architectures](https://doi.org/10.1145/1498765.1498785), Communications of the ACM, 2009
- T. Dao et al., [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135), NeurIPS 2022; T. Dao, [FlashAttention-2](https://arxiv.org/abs/2307.08691), 2023
- P. Tillet, H. T. Kung and D. Cox, [Triton: an intermediate language and compiler for tiled neural network computations](https://doi.org/10.1145/3315508.3329973), MAPL 2019; [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html)
- M. Milakov and N. Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867), 2018
- PyTorch, [torch.compile](https://docs.pytorch.org/docs/stable/torch.compiler.html) documentation
:::
