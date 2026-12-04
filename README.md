# Collatz candidate search

A bounded, resumable search using exact integer bounds, parallel CPU processing,
and a Vulkan GPU semigroup filter. The GPU path targets the RTX 2080 with the
NVIDIA Vulkan driver; CUDA is not required. The CPU path uses Rayon and supports
the Ryzen 7 5700X. No GPU is needed to build or run CPU mode.

## Build and verify

```sh
cargo +stable build --release --locked
cargo +stable test --locked
```

An optional build specifically for the Ryzen 7 5700X is:

```sh
RUSTFLAGS="-C target-cpu=znver3" cargo +stable build --release --locked
```

On the target RTX 2080 machine, run the hardware correctness tests and benchmark:

```sh
cargo +stable test --release --locked gpu_matches_cpu -- --ignored
./target/release/collatz --benchmark --backend gpu --count 10000000 --batch-size 1048576 --threads 16
./target/release/collatz --benchmark --backend cpu --count 10000000 --batch-size 1048576 --threads 8
```

The benchmark checks every membership result against the scalar CPU reference.
GPU timing includes transfers, dispatch, synchronization, and readback, but excludes
adapter initialization. It measures the semigroup filter rather than the whole
search. Compare 8 and 16 CPU workers and batch sizes on the target machine;
narrow search windows may favor CPU execution. `--backend gpu` requires hardware
Vulkan; `auto` tries Vulkan and falls back to CPU with a diagnostic. Ordinary
tests validate the shader without accessing GPU devices.

## Mathematical conditions

`ones = n` counts odd `3x+1` steps, and `zeroes = z` counts **all** halvings,
including those immediately following odd steps. The shortcut period is `z`,
not `n + z`. Multiplying the odd-to-odd equations of a positive cycle gives

```text
2^z / 3^n = product_i (1 + 1/(3*a_i)).
```

For a hypothetical cycle with minimum greater than `M = --min-element`, this
implies the necessary condition

```text
0 < z*ln(2) - n*ln(3) < n*ln(1 + 1/(3*M)).
```

The program derives its zero-count windows automatically from this inequality.
Big-integer enclosures of the logarithms certify decisions, with increased
precision near a boundary. The former quadratic magnitude formula and floating
point calculations are no longer used. Eliahou's semigroup filter is applied to
`z` when `M >= 2^40`; smaller experimental bounds bypass that filter.

### Stronger exclusion

[Hercher (2023), Corollary 29, page 20](https://cs.uwaterloo.ca/journals/JIS/VOL26/Hercher/hercher5.pdf)
establishes that a verification bound `X_0 >= 3*2^69` implies every nontrivial
cycle has **more than 137,500,000,000 odd steps**. The implementation uses this
published result; it does not repeat the paper's computational proof.

The rule activates when `M >= 1770887431076116955136` (`3*2^69`). Here `M` is
assumed to be a verified convergence floor, not merely an arbitrary proposed
cycle minimum. The default is `M = 2361183241434822606848` (`2^71`). Below the
activation threshold, the program retains the weaker product/semigroup checks.
Both window planning and final candidate checking enforce the exclusion, so it
applies equally to CPU and GPU searches.

Excluded odd-step counts are skipped in one operation. The requested range
still contains exactly `--count` values beginning at `--start`; skipping does
not extend it. A wholly excluded range produces no candidates and checkpoints
its requested final count.

The previously reported pair `(114208327604, 72057431991)` is excluded at the
default bound. The pair `(217976794617, 137528045312)` survives the implemented
conditions, with `minimum_upper_bound = 51012555828807148352152`. A surviving
pair is **not evidence that an integer Collatz cycle exists**. The reported
upper bound constrains the minimum of a hypothetical cycle with those counts.

## Search and resume

Start at the first odd-step count not excluded by Hercher's result:

```sh
./target/release/collatz --backend cpu --start 137500000001 --count 1000000 --threads 16
```

Resume using the same bounds and paths, omitting `--start`:

```sh
./target/release/collatz --backend cpu --count 1000000 --threads 16
```

Use `--backend gpu` to select the Vulkan filter. A small reproducible survivor
check is:

```sh
./target/release/collatz --backend cpu --start 137528045311 --count 3 --no-checkpoint --output /tmp/collatz-survivors.txt
```

`--zeroes FIRST:END` optionally restricts the automatic window to a half-open
interval. Without `--start`, a search resumes a compatible checkpoint or starts
at 1 if none exists. Starting at 1 with the default count covers only excluded
values; use the explicit start above to search beyond them. `--count` bounds
every run and is never silently shifted. Counts and windows must fit in `u64`.
Benchmarks interpret start/count as shortcut lengths and do not use the search
exclusion or read/write search files. See `--help` for all options.

## Persistence and execution

* Default files are now `highest_ones_v3` and `found_possibilities_v3`. Earlier
  files are left intact. v2 checkpoints are rejected when explicitly selected
  for resume; begin a fresh v3 run with the start above. The v3 header records
  the mathematical rule version, minimum bound, and zero-count restriction.
  Changing these settings requires a fresh checkpoint/output pair.
* Results append in deterministic `(zeroes, ones)` order. A completed row's
  results are flushed and synced before its checkpoint is atomically replaced.
  Checkpoints are saved roughly every five seconds at row boundaries and at run
  end, including runs wholly covered by the exclusion.
* Interruption can replay records after the last checkpoint. Deduplicate pairs
  when consuming resumed results, and use separate checkpoint/output pairs for
  concurrent processes. `--no-checkpoint` requires an explicit start.
* CPU workers plan windows in parallel. The GPU filters membership using exact
  pairs of 32-bit limbs, reusing buffers across batches. Certified big-integer
  product checks stay on the CPU. Excluded rows never reach GPU dispatch.
