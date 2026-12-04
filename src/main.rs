mod gpu;
mod math;
mod membership;

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use std::{
    fs::{self, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const HELP: &str = "Collatz candidate search (certified product bounds + Hercher exclusion)

  cargo run --release -- --benchmark --backend cpu --count 10000000
  cargo run --release -- --benchmark --backend gpu --count 10000000
  cargo run --release -- --start N --count 100 --backend gpu

Options:
  --backend auto|cpu|gpu  auto tries Vulkan hardware, then falls back to CPU
  --start N              first ones count (benchmark: first shortcut length)
  --count N              number of ones counts / benchmark lengths [1000000]
  --zeroes FIRST:END      optional half-open restriction of automatic zero range
  --min-element M        search cycles with minimum > M [2361183241434822606848]
  --threads N            Rayon worker count [available logical CPUs]
  --batch-size N         membership values per batch [262144], max 16777216
  --benchmark            compare scalar, parallel CPU and selected GPU results;
                         includes GPU transfers, excludes GPU initialization;
                         never changes result or checkpoint files
  --checkpoint PATH      versioned search checkpoint [highest_ones_v3]
  --output PATH          append candidate records [found_possibilities_v3]
  --no-checkpoint        disable checkpoint reading and writing; requires --start
  --help                 show this help

Without --start, resume a compatible v3 checkpoint, or start at 1 if absent.
Benchmarks default to shortcut length 17087915 and do not read checkpoints.
The zero-count range is derived automatically from the cycle product identity.
All runs are bounded by --count. Survivors are necessary-condition candidates.
With M >= 3*2^69, Hercher excludes ones <= 137500000000.
M is assumed to be a verified convergence floor when applying this exclusion.
Earlier checkpoint versions require a fresh v3 search.
";

struct Options {
    backend: String,
    start: Option<u64>,
    count: u64,
    zeroes: Option<(u64, u64)>,
    min_element: u128,
    threads: Option<usize>,
    batch: usize,
    benchmark: bool,
    checkpoint: PathBuf,
    output: PathBuf,
    no_checkpoint: bool,
}
impl Options {
    fn parse() -> Result<Option<Self>> {
        let mut o = Self {
            backend: "auto".into(),
            start: None,
            count: 1_000_000,
            zeroes: None,
            min_element: math::DEFAULT_MIN_ELEMENT,
            threads: None,
            batch: 262144,
            benchmark: false,
            checkpoint: "highest_ones_v3".into(),
            output: "found_possibilities_v3".into(),
            no_checkpoint: false,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    println!("{HELP}");
                    return Ok(None);
                }
                "--benchmark" => {
                    o.benchmark = true;
                    continue;
                }
                "--no-checkpoint" => {
                    o.no_checkpoint = true;
                    continue;
                }
                "--backend" | "--start" | "--count" | "--zeroes" | "--threads" | "--batch-size"
                | "--checkpoint" | "--output" | "--min-element" => {}
                _ => bail!("unknown option {arg}; use --help"),
            }
            let value = args
                .next()
                .with_context(|| format!("missing value for {arg}"))?;
            match arg.as_str() {
                "--backend" => o.backend = value,
                "--start" => o.start = Some(value.parse().context("invalid --start")?),
                "--count" => o.count = value.parse().context("invalid --count")?,
                "--min-element" => {
                    o.min_element = value.parse().context("invalid --min-element")?
                }
                "--threads" => o.threads = Some(value.parse().context("invalid --threads")?),
                "--batch-size" => o.batch = value.parse().context("invalid --batch-size")?,
                "--checkpoint" => o.checkpoint = value.into(),
                "--output" => o.output = value.into(),
                "--zeroes" => {
                    let (a, b) = value
                        .split_once(':')
                        .context("--zeroes requires FIRST:END")?;
                    o.zeroes = Some((a.parse()?, b.parse()?));
                }
                _ => unreachable!(),
            }
        }
        ensure!(
            ["auto", "cpu", "gpu"].contains(&o.backend.as_str()),
            "invalid backend"
        );
        ensure!(o.count > 0, "--count must be positive");
        ensure!(o.min_element > 0, "--min-element must be positive");
        ensure!(
            (1..=16_777_216).contains(&o.batch),
            "batch size must be 1..16777216"
        );
        ensure!(o.threads != Some(0), "--threads must be positive");
        ensure!(
            !o.no_checkpoint || o.start.is_some(),
            "--no-checkpoint requires --start"
        );
        if let Some((a, b)) = o.zeroes {
            ensure!(a < b, "zero-count range must be nonempty");
        }
        Ok(Some(o))
    }
    fn start(&self) -> Result<u64> {
        if let Some(start) = self.start {
            return Ok(start);
        }
        if self.benchmark {
            return Ok(membership::BASE);
        }
        let contents = match fs::read_to_string(&self.checkpoint) {
            Ok(contents) => contents,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(1),
            Err(error) => return Err(error).context("cannot read checkpoint"),
        };
        let saved = contents.strip_prefix(&self.checkpoint_header()).context(
            "checkpoint is legacy or uses different mathematical bounds; use a new checkpoint and --start 1 to recompute coverage")?;
        let saved: u64 = saved
            .trim()
            .parse()
            .context("invalid last-completed count")?;
        saved
            .checked_add(1)
            .context("checkpoint exhausted u64 range")
    }

    fn checkpoint_header(&self) -> String {
        let zeroes = self
            .zeroes
            .map_or("auto".to_owned(), |(a, b)| format!("{a}:{b}"));
        format!(
            "collatz-product-hercher-v3\nmin_element={}\nzeroes={}\nlast_completed=",
            self.min_element, zeroes
        )
    }
}

enum Backend {
    Cpu,
    Gpu(Box<gpu::Gpu>),
}
impl Backend {
    fn new(o: &Options) -> Result<Self> {
        if o.backend == "cpu" {
            return Ok(Self::Cpu);
        }
        match gpu::Gpu::new(o.batch) {
            Ok(gpu) => {
                eprintln!("GPU: {}", gpu.name);
                Ok(Self::Gpu(Box::new(gpu)))
            }
            Err(error) if o.backend == "auto" => {
                eprintln!("GPU unavailable: {error:#}; using parallel CPU");
                Ok(Self::Cpu)
            }
            Err(error) => Err(error),
        }
    }
    fn classify(&self, start: u64, output: &mut [u32]) -> Result<()> {
        match self {
            Self::Cpu => {
                membership::classify(start, output);
                Ok(())
            }
            Self::Gpu(gpu) => gpu.classify(start, output),
        }
    }
}

fn benchmark(o: &Options, start: u64, backend: &Backend) -> Result<()> {
    let mut expected = vec![0; o.batch];
    let mut actual = vec![0; o.batch];
    let mut scalar_time = std::time::Duration::ZERO;
    let mut cpu_time = scalar_time;
    let mut gpu_time = scalar_time;
    let mut accepted = 0u64;
    let warmup = (o.count.min(o.batch as u64)) as usize;
    backend.classify(start, &mut actual[..warmup])?;
    membership::classify(start, &mut actual[..warmup]);
    let mut done = 0;
    while done < o.count {
        let count = (o.count - done).min(o.batch as u64) as usize;
        let x = start + done;
        let now = Instant::now();
        for (i, result) in expected[..count].iter_mut().enumerate() {
            *result = u32::from(membership::valid(x + i as u64));
        }
        scalar_time += now.elapsed();
        let now = Instant::now();
        membership::classify(x, &mut actual[..count]);
        cpu_time += now.elapsed();
        ensure!(
            expected[..count] == actual[..count],
            "CPU mismatch in batch starting at {x}"
        );
        if matches!(backend, Backend::Gpu(_)) {
            let now = Instant::now();
            backend.classify(x, &mut actual[..count])?;
            gpu_time += now.elapsed();
            ensure!(
                expected[..count] == actual[..count],
                "GPU mismatch in batch starting at {x}"
            );
        }
        accepted += expected[..count].iter().map(|&v| v as u64).sum::<u64>();
        done += count as u64;
    }
    for (name, time) in [
        ("scalar CPU", scalar_time),
        ("parallel CPU", cpu_time),
        ("GPU incl. transfers", gpu_time),
    ] {
        if !time.is_zero() {
            println!(
                "{name}: {:.3} s, {:.2} million lengths/s",
                time.as_secs_f64(),
                o.count as f64 / time.as_secs_f64() / 1e6
            );
        }
    }
    println!(
        "Verified {} lengths; {accepted} satisfy semigroup membership (not proven Collatz cycles).",
        o.count
    );
    Ok(())
}

fn checkpoint(path: &Path, contents: &str) -> Result<()> {
    let mut temp_name = path.as_os_str().to_os_string();
    temp_name.push(format!(".{}.tmp", std::process::id()));
    let temp = PathBuf::from(temp_name);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    writeln!(file, "{contents}")?;
    file.sync_all()?;
    fs::rename(&temp, path)?;
    #[cfg(unix)]
    {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::File::open(parent)?.sync_all()?;
    }
    Ok(())
}

fn search(o: &Options, start: u64, backend: &Backend, bounds: &math::Bounds) -> Result<()> {
    let last = start + (o.count - 1);
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&o.output)?;
    let mut writer = BufWriter::new(file);
    let mut mask = vec![0; o.batch];
    let now = Instant::now();
    let mut last_progress = Instant::now();
    let mut found = 0u64;
    // Skip in O(1), without shifting the requested [start, last] range.
    let mut done = bounds
        .first_possible_ones()
        .saturating_sub(start)
        .min(o.count);
    if done > 0 {
        eprintln!("Hercher exclusion: skipped {done} odd-step counts");
    }
    while done < o.count {
        // Parallelize the actual mathematical search across ones counts. Most
        // automatic windows are empty, so this is the principal CPU workload.
        let rows = (o.count - done).min(4096) as usize;
        let plans = (0..rows)
            .into_par_iter()
            .map(|i| -> Result<_> {
                let ones = start + done + i as u64;
                let range = bounds.zeroes(ones)?.and_then(|range| {
                    let (mut first, mut last) = (*range.start(), *range.end());
                    if let Some((a, b)) = o.zeroes {
                        first = first.max(a);
                        last = last.min(b - 1);
                    }
                    (first <= last).then_some(first..=last)
                });
                Ok((ones, range))
            })
            .collect::<Result<Vec<_>>>()?;
        for (ones, range) in plans {
            if let Some(range) = range {
                let mut zero = *range.start();
                let end = *range.end();
                loop {
                    let count = (end - zero).min(o.batch as u64 - 1) as usize + 1;
                    if bounds.use_semigroup() {
                        // Eliahou's period is the shortcut length = all halvings.
                        backend.classify(zero, &mut mask[..count])?;
                    } else {
                        mask[..count].fill(1);
                    }
                    let candidates = mask[..count]
                        .par_iter()
                        .enumerate()
                        .map(|(i, &valid)| -> Result<_> {
                            if valid == 0 {
                                return Ok(None);
                            }
                            let z = zero + i as u64;
                            Ok(bounds.candidate(ones, z)?.map(|upper| (z, upper)))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    for (zeroes, upper) in candidates.into_iter().flatten() {
                        writeln!(writer, "({zeroes}, {ones}), minimum_upper_bound = {upper}")?;
                        found += 1;
                    }
                    if count as u64 - 1 == end - zero {
                        break;
                    }
                    zero += count as u64;
                }
            }
            // Persist only completed rows, after all their results are durable.
            if ones != last && last_progress.elapsed().as_secs() >= 5 {
                writer.flush()?;
                writer.get_ref().sync_all()?;
                if !o.no_checkpoint {
                    checkpoint(&o.checkpoint, &format!("{}{ones}", o.checkpoint_header()))?;
                }
                eprintln!(
                    "completed ones={ones}; candidates={found}; elapsed={:.2}s",
                    now.elapsed().as_secs_f64()
                );
                last_progress = Instant::now();
            }
        }
        done += rows as u64;
    }
    // Also finalize ranges covered entirely by the published exclusion.
    writer.flush()?;
    writer.get_ref().sync_all()?;
    if !o.no_checkpoint {
        checkpoint(&o.checkpoint, &format!("{}{last}", o.checkpoint_header()))?;
    }
    eprintln!(
        "completed ones={last}; candidates={found}; elapsed={:.2}s",
        now.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() -> Result<()> {
    let Some(o) = Options::parse()? else {
        return Ok(());
    };
    let start = o.start()?;
    ensure!(
        start.checked_add(o.count - 1).is_some(),
        "range exceeds u64"
    );
    let bounds = math::Bounds::new(o.min_element);
    if !o.benchmark {
        ensure!(start > 0, "ones must be positive");
        bounds.zeroes(start + (o.count - 1))?;
    }
    let mut builder = rayon::ThreadPoolBuilder::new();
    if let Some(threads) = o.threads {
        builder = builder.num_threads(threads);
    }
    builder.build_global()?;
    eprintln!("CPU workers: {}", rayon::current_num_threads());
    let backend = Backend::new(&o)?;
    if o.benchmark {
        benchmark(&o, start, &backend)
    } else {
        search(&o, start, &backend, &bounds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn atomic_checkpoint_replaces_previous_value() {
        let dir =
            std::env::temp_dir().join(format!("collatz-checkpoint-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("highest_ones");
        checkpoint(&path, "42").unwrap();
        checkpoint(&path, "43").unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), "43\n");
        fs::remove_dir_all(dir).unwrap();
    }
}
