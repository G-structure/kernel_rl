# cuTile Overview (Write Kernels Like a Robot)

cuTile is NVIDIA's tile-based parallel programming model and Python DSL for GPUs. It expresses *block-level* parallelism (no explicit threads) and automatically leverages hardware features like tensor cores and tensor memory accelerators while staying portable across GPU architectures.

## What cuTile Code Runs Where
- **Execution spaces:** host code (CPU), SIMT code (classic CUDA device), and tile code (cuTile). Kernels and tile functions run in *tile code* only.
- **Tile functions:** `@ct.function` (tile=True by default) marks a function callable from tile code. Unannotated functions called from tile code become tile-usable.
- **Kernels:** `@ct.kernel` marks entry points executed by each logical block in a grid. Kernels are not callable from host; they must be launched with `ct.launch`.
- **No explicit threads:** You see only blocks, accessed via `ct.bid(axis)`. Thread-level details and synchronization inside a block are hidden and not user-controllable. Do not attempt warp/thread indexing or synchronization primitives.

## Data Model (Arrays vs Tiles)
- **Arrays (`cuda.tile.Array`):** Live in global GPU memory, mutable, can be passed from host to kernels. Any DLPack or CUDA Array Interface object (CuPy array, PyTorch tensor, etc.) can serve as an array argument.
- **Tiles (`cuda.tile.Tile`):** Immutable, block-local values that exist only inside tile code. Tile shapes must be *compile-time* constants and each dimension must be a power of two. Tiles cannot be kernel parameters or used in host code.
- **Working set:** Kernels move data between arrays and tiles with `ct.load`/`ct.store`. Most math operates on tiles, not arrays.
- **Broadcasting:** Tile shapes broadcast NumPy-style (align trailing dims; dims are compatible if equal or one is 1; pad missing leading dims with 1s).

## Operations Cheat Sheet (tile-space only)
- **Load/Store:** `bid`, `num_blocks`, `num_tiles`, `load`, `store`, `gather`, `scatter`.
- **Factories:** `arange`, `zeros`, `ones`, `full`.
- **Shape/DType:** `broadcast_to`, `expand_dims`, `reshape`, `permute`, `transpose`, `cat`, `astype`.
- **Math:** `add`, `sub`, `mul`, `truediv`, `pow`, `exp/log/sqrt/...`, trig/hyperbolic, `minimum/maximum`, `negative`, `cdiv` (ceil div).
- **Reductions/Scan:** `sum`, `max`, `min`, `prod`, `argmax`, `argmin`, `cumsum`, `cumprod`.
- **Matmul:** `matmul`, `mma` (matrix multiply-accumulate).
- **Selection:** `where`, `extract`.
- **Bitwise/Comparison:** `bitwise_*`, `greater/less/equal/not_equal`, etc.
- **Atomics (on arrays):** `atomic_add`, `atomic_max`, `atomic_min`, `atomic_and/or/xor`, `atomic_cas`, `atomic_xchg`.
- **Utility:** `printf`, `assert_`.

## Constants & Type Hints (very important)
- Tile shapes and some parameters must be compile-time constants. Use `ct.Constant` in type hints to force constant embedding when needed:
  ```python
  def kernel(a, tile_size: ct.Constant[int]):
      pass  # tile_size is treated as a compile-time constant
  ```
- Create strictly typed constants with dtype constructors (e.g., `ct.int16(5)`) when width matters; otherwise literals are loosely typed.
- Constant embedding recompiles the kernel per distinct constant value. Avoid passing many different constant values if compilation overhead matters.

## Python Subset & Control-Flow Rules
- Only a restricted Python subset is supported inside tile code. Keep code simple and deterministic.
- `range`/loops: step must be positive; negative-step ranges are unsupported.
- No pointers or arbitrary Python objects; stay within supported tile data types and operations.
- Tiles are immutable; to “change” a tile, create a new one from operations.

## Template: How to Write a cuTile Kernel
1. **Pick tile shape (compile-time powers of two).** Example: `(16,)` for 1D, `(16, 16)` for 2D matmul tiles.
2. **Define kernel:**
   - Decorate with `@ct.kernel`.
   - Kernel args should be arrays (CuPy/PyTorch/etc.) and compile-time constants where needed (tile sizes, strides, etc.).
3. **Index blocks:** `block_id = ct.bid(axis)` for each axis you need (axis 0/1/2 maps to x/y/z).
4. **Load tiles:** `tile = ct.load(array, index=(block_id,...), shape=tile_shape)`. `index` is in *tile space*, not element space.
5. **Compute on tiles:** Use tile ops (elementwise math, reductions, matmul, broadcast). No thread-level ops.
6. **Store results:** `ct.store(out_array, index=(block_id,...), tile=result_tile)`.
7. **Launch from host:** Compute grid as `grid = (ct.cdiv(elements, tile_dim0), ct.cdiv(...), 1)`; call `ct.launch(stream, grid, kernel, args)`.

## Minimal Worked Example (Vector Add)
```python
import cuda.tile as ct
import cupy as cp

TILE = 16  # power of two, compile-time constant

@ct.kernel
def vector_add(a, b, c, tile_size: ct.Constant[int]):
    pid = ct.bid(0)
    a_tile = ct.load(a, index=(pid,), shape=(tile_size,))
    b_tile = ct.load(b, index=(pid,), shape=(tile_size,))
    ct.store(c, index=(pid,), tile=a_tile + b_tile)

def run(a: cp.ndarray, b: cp.ndarray, c: cp.ndarray):
    grid = (ct.cdiv(a.shape[0], TILE), 1, 1)
    ct.launch(cp.cuda.get_current_stream(), grid, vector_add, (a, b, c, TILE))
```

## Pattern: Blocked Matmul Skeleton
```python
import cuda.tile as ct

BM = 16  # block rows, power of two
BN = 16  # block cols, power of two
BK = 16  # block K, power of two

@ct.kernel
def matmul_kernel(a, b, c,
                  bm: ct.Constant[int], bn: ct.Constant[int], bk: ct.Constant[int]):
    bid_m = ct.bid(0)  # block row
    bid_n = ct.bid(1)  # block col
    acc = ct.zeros((bm, bn), dtype=ct.float32)

    num_k_tiles = ct.cdiv(a.shape[1], bk)
    for k in range(num_k_tiles):
        a_tile = ct.load(a, index=(bid_m, k), shape=(bm, bk))
        b_tile = ct.load(b, index=(k, bid_n), shape=(bk, bn))
        acc = acc + ct.matmul(a_tile, b_tile)

    ct.store(c, index=(bid_m, bid_n), tile=acc)
```
- Grid from host: `grid = (ct.cdiv(M, BM), ct.cdiv(N, BN), 1)` for `M x N` output. Keep tile shapes power-of-two; K loop uses ceil-div.

## Checklist for a “Dumber AI”
- Always make tile dimensions compile-time powers of two; pass them as `ct.Constant[...]` if they come from args.
- Never pass tiles as kernel parameters; only arrays/host-visible objects.
- Use `ct.bid(axis)` for block indexing; do not invent thread/warp IDs.
- `ct.load/ct.store` operate in tile space. Ensure `index` matches how you partition the arrays.
- Use `ct.cdiv` to build grid sizes that cover all tiles.
- Guard against out-of-bounds blocks by comparing `ct.bid(axis)` with `ct.num_tiles(array, axis)` or by shaping grids with `ct.cdiv` so extra blocks naturally skip work.
- Keep loop steps positive; avoid unsupported Python features inside kernels.
- Broadcasting works like NumPy for tiles—use it to align shapes safely.
- If you need atomics, they act on arrays (global memory), not tiles.
- Remember the host must call `ct.launch(stream, grid, kernel, args)`; kernels cannot be invoked directly.
