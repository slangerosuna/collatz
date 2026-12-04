# Collatz candidate search

A bounded, resumable search with parallel CPU and Vulkan GPU semigroup filters.
The GPU path targets the RTX 2080 using the NVIDIA Vulkan driver; CUDA is not
required. The CPU path uses Rayon and supports the Ryzen 7 5700X. No GPU is needed
to build or run CPU mode.

## Build and verify

The original `f128` numerical calculations are retained, so **nightly Rust is
required**. Install a nightly toolchain with rustup if necessary, then:

```sh
cargo +nightly build --release --locked
cargo +nightly test --locked
```

For the Ryzen 7 5700X, an optional target-specific build is:

```sh
RUSTFLAGS="-C target-cpu=znver3" cargo +nightly build --release --locked
```

Do not build with `target-cpu=native` on a newer CPU and copy that binary to the
5700X: it could contain unsupported instructions. The default build is portable.

On the RTX 2080 machine, run the hardware correctness test and benchmark:

```sh
cargo +nightly test --release --locked gpu_matches_cpu -- --ignored
./target/release/collatz --benchmark --backend gpu --start 190692761478 --count 10000000 --batch-size 1048576 --threads 16
./target/release/collatz --benchmark --backend cpu --start 190692761478 --count 10000000 --batch-size 1048576 --threads 8
```

The benchmark checks **every result** against scalar CPU membership. It reports
scalar CPU, parallel CPU, and GPU throughput separately. GPU timing includes
parameter upload, dispatch, synchronization, and readback, but excludes adapter
initialization. These numbers measure the membership filter, not the complete
search or disk output. Compare 8 and 16 CPU workers and different batch sizes on
the target machine; GPU acceleration is not assumed to be faster than the CPU.
`--backend gpu` fails if hardware initialization fails. `auto` tries Vulkan and
falls back to CPU with a diagnostic; software Vulkan adapters are rejected.

## Mathematical issue in the original search

The original `possible_zeroes` ended **before**
`floor(ones * log2(3))`, while `max_possible` rejected values below
`ones * log2(3)`. Thus no generated pair could pass both conditions. The program
now explains this contradiction and requires an explicit half-open zero-count
interval rather than silently running an empty search.

The existing bound is evaluated as
`log2(0.75 * ones * (ones + 1)) + zeroes - ones * log2(3)` and still requires
`ones * ln(3) <= zeroes * ln(2)` and an exponent greater than 70.99. Log-space
evaluation avoids the original `exp2` underflow. The mathematics of that bound
has **not** been proved or repaired; results are candidate records, not verified
Collatz cycles. An explicit interval is an experiment, not a validated replacement
for the original automatic range.

For a small execution smoke test with known semigroup hits:

```sh
./target/release/collatz --backend cpu --start 1 --count 2 --zeroes 17087913:17087917 --no-checkpoint --output /tmp/collatz-smoke.txt
```

For an actual search, supply the intended interval and a checkpoint/output pair
specific to that experiment:

```sh
./target/release/collatz --backend gpu --start 190692761479 --count 100 --zeroes FIRST:END --checkpoint experiment.checkpoint --output experiment.results
```

Replace `FIRST:END` with the desired numeric bounds. Resume the same experiment
by omitting `--start` and keeping the same zero-count range and file paths.
`--count` is always positive and bounds each run; it counts ones values during
search and total lengths during a benchmark. Inputs and their sums must fit in
`u64`; this replaces the original signed `i128` search domain with an explicit,
checked nonnegative 64-bit domain. Run `--help` for all options.

## Execution and persistence

* Each membership check tests `x - 17087915` in either of the original two
  numerical semigroups. Inverses are precomputed. Consecutive residues advance
  by modular addition; CPU tasks contain 4096 values each.
* Each GPU invocation processes 32 consecutive lengths. The shader uses exact
  pairs of 32-bit integer limbs, so large lengths are not rounded to GPU floats.
  GPU buffers and the compute pipeline are reused across batches.
* Binary128 bounds stay on the CPU. Constants and logarithms are computed once
  per ones count, and results are checked in parallel. Impossible portions of a
  row are skipped before dispatch. Candidate output has deterministic order.
* A single buffered append writer emits newline-separated records. Results are
  flushed and synced before atomically replacing the last-completed checkpoint,
  at completed-row boundaries approximately every five seconds and at run end.
  A long row can delay a checkpoint. Resume begins at saved value plus one.
* Interrupted work can replay records after the previous checkpoint; consumers
  should deduplicate `(zeroes, ones)` when resuming after interruption. Do not run
  two processes against the same checkpoint/output pair. Use a new checkpoint
  when changing the search interval. Existing checkpoint values are interpreted
  as the last completed ones count, matching the original format.
* Benchmarks never modify search files. GPU execution must be verified on the
  target device; the ordinary tests validate the shader without GPU access.

WGSL arithmetic follows the [WebGPU Shading Language specification](https://www.w3.org/TR/WGSL/).
