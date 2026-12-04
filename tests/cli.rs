use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Sandbox(PathBuf);
impl Sandbox {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("collatz-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_collatz"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn search_appends_and_resumes_after_last_completed_row() {
    let sandbox = Sandbox::new("resume");
    let first = sandbox.run(&[
        "--backend",
        "cpu",
        "--start",
        "3",
        "--count",
        "1",
        "--min-element",
        "1",
        "--batch-size",
        "3",
        "--threads",
        "2",
    ]);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let saved = fs::read_to_string(sandbox.0.join("found_possibilities_v3")).unwrap();
    assert_eq!(saved, "(5, 3), minimum_upper_bound = 5\n");
    let checkpoint = fs::read_to_string(sandbox.0.join("highest_ones_v3")).unwrap();
    assert_eq!(
        checkpoint,
        "collatz-product-hercher-v3\nmin_element=1\nzeroes=auto\nlast_completed=3\n"
    );
    let resumed = sandbox.run(&[
        "--backend",
        "cpu",
        "--count",
        "1",
        "--min-element",
        "1",
        "--batch-size",
        "3",
        "--threads",
        "2",
    ]);
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let saved = fs::read_to_string(sandbox.0.join("found_possibilities_v3")).unwrap();
    assert_eq!(
        saved,
        "(5, 3), minimum_upper_bound = 5\n(7, 4), minimum_upper_bound = 2\n"
    );
    assert!(
        fs::read_to_string(sandbox.0.join("highest_ones_v3"))
            .unwrap()
            .ends_with("last_completed=4\n")
    );
    // Changing the cutoff must not reuse coverage computed under different bounds.
    let changed = sandbox.run(&["--backend", "cpu", "--count", "1", "--min-element", "2"]);
    assert!(!changed.status.success());
    assert_eq!(
        fs::read_to_string(sandbox.0.join("found_possibilities_v3")).unwrap(),
        saved
    );
    let changed = sandbox.run(&[
        "--backend",
        "cpu",
        "--count",
        "1",
        "--min-element",
        "1",
        "--zeroes",
        "1:10",
    ]);
    assert!(!changed.status.success());
}

#[test]
fn automatic_search_finds_convergent_that_old_length_filter_discarded() {
    let sandbox = Sandbox::new("convergent");
    let result = sandbox.run(&[
        "--backend",
        "cpu",
        "--start",
        "137528045311",
        "--count",
        "3",
        "--threads",
        "2",
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        fs::read_to_string(sandbox.0.join("found_possibilities_v3")).unwrap(),
        "(217976794617, 137528045312), minimum_upper_bound = 51012555828807148352152\n"
    );
}

#[test]
fn excluded_prefix_is_skipped_and_resume_keeps_the_requested_range() {
    let sandbox = Sandbox::new("excluded-prefix");
    let result = sandbox.run(&[
        "--backend",
        "cpu",
        "--start",
        "1",
        "--count",
        "137500000000",
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stderr).contains("skipped 137500000000"));
    assert_eq!(
        fs::read_to_string(sandbox.0.join("found_possibilities_v3")).unwrap(),
        ""
    );
    assert!(
        fs::read_to_string(sandbox.0.join("highest_ones_v3"))
            .unwrap()
            .ends_with("last_completed=137500000000\n")
    );
    let resumed = sandbox.run(&["--backend", "cpu", "--count", "1"]);
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    assert!(!String::from_utf8_lossy(&resumed.stderr).contains("skipped"));
    assert!(
        fs::read_to_string(sandbox.0.join("highest_ones_v3"))
            .unwrap()
            .ends_with("last_completed=137500000001\n")
    );
    let crossing = sandbox.run(&[
        "--backend",
        "cpu",
        "--start",
        "137499999999",
        "--count",
        "3",
    ]);
    assert!(
        crossing.status.success(),
        "{}",
        String::from_utf8_lossy(&crossing.stderr)
    );
    assert!(String::from_utf8_lossy(&crossing.stderr).contains("skipped 2 odd-step counts"));
    assert!(
        fs::read_to_string(sandbox.0.join("highest_ones_v3"))
            .unwrap()
            .ends_with("last_completed=137500000001\n")
    );
}

#[test]
fn earlier_candidate_is_excluded_only_with_sufficient_verification_bound() {
    let sandbox = Sandbox::new("earlier-candidate");
    for (m, output) in [
        ("2361183241434822606848", "excluded"),
        ("1770887431076116955135", "weaker"),
    ] {
        let result = sandbox.run(&[
            "--backend",
            "cpu",
            "--start",
            "72057431990",
            "--count",
            "3",
            "--min-element",
            m,
            "--no-checkpoint",
            "--output",
            output,
        ]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    assert_eq!(fs::read_to_string(sandbox.0.join("excluded")).unwrap(), "");
    assert_eq!(
        fs::read_to_string(sandbox.0.join("weaker")).unwrap(),
        "(114208327604, 72057431991), minimum_upper_bound = 4358487209795430953242\n"
    );
    assert!(!sandbox.0.join("highest_ones_v3").exists());
}

#[test]
fn explicit_zero_range_only_restricts_the_automatic_window() {
    let sandbox = Sandbox::new("restricted");
    let result = sandbox.run(&[
        "--backend",
        "cpu",
        "--start",
        "1",
        "--count",
        "2",
        "--zeroes",
        "17087913:17087917",
        "--no-checkpoint",
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    // This was a false positive under the former quadratic magnitude formula.
    assert_eq!(
        fs::read_to_string(sandbox.0.join("found_possibilities_v3")).unwrap(),
        ""
    );
}

#[test]
fn legacy_results_are_preserved_and_legacy_checkpoint_is_rejected() {
    let sandbox = Sandbox::new("legacy");
    fs::write(sandbox.0.join("highest_ones"), "190692761478").unwrap();
    fs::write(sandbox.0.join("found_possibilities"), "legacy record\n").unwrap();
    let v2 = "collatz-product-v2\nmin_element=2361183241434822606848\nzeroes=auto\nlast_completed=72057431991\n";
    fs::write(sandbox.0.join("highest_ones_v2"), v2).unwrap();
    fs::write(
        sandbox.0.join("found_possibilities_v2"),
        "earlier candidate\n",
    )
    .unwrap();
    let refused = sandbox.run(&[
        "--backend",
        "cpu",
        "--count",
        "3",
        "--checkpoint",
        "highest_ones_v2",
    ]);
    assert!(!refused.status.success());
    let refused = sandbox.run(&[
        "--backend",
        "cpu",
        "--count",
        "3",
        "--checkpoint",
        "highest_ones",
    ]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("legacy"));
    let fresh = sandbox.run(&["--backend", "cpu", "--count", "3"]);
    assert!(
        fresh.status.success(),
        "{}",
        String::from_utf8_lossy(&fresh.stderr)
    );
    assert_eq!(
        fs::read_to_string(sandbox.0.join("highest_ones")).unwrap(),
        "190692761478"
    );
    assert_eq!(
        fs::read_to_string(sandbox.0.join("found_possibilities")).unwrap(),
        "legacy record\n"
    );
    assert_eq!(
        fs::read_to_string(sandbox.0.join("highest_ones_v2")).unwrap(),
        v2
    );
    assert_eq!(
        fs::read_to_string(sandbox.0.join("found_possibilities_v2")).unwrap(),
        "earlier candidate\n"
    );
    assert!(
        fs::read_to_string(sandbox.0.join("highest_ones_v3"))
            .unwrap()
            .ends_with("last_completed=3\n")
    );
}

#[test]
#[ignore = "requires a hardware Vulkan adapter; run on the target GPU"]
fn gpu_matches_cpu_for_corrected_search() {
    let sandbox = Sandbox::new("gpu-search");
    for backend in ["cpu", "gpu"] {
        let result = sandbox.run(&[
            "--backend",
            backend,
            "--start",
            "137528045311",
            "--count",
            "3",
            "--no-checkpoint",
            "--output",
            backend,
        ]);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    assert_eq!(
        fs::read(sandbox.0.join("cpu")).unwrap(),
        fs::read(sandbox.0.join("gpu")).unwrap()
    );
    assert_eq!(
        fs::read_to_string(sandbox.0.join("cpu")).unwrap(),
        "(217976794617, 137528045312), minimum_upper_bound = 51012555828807148352152\n"
    );
}

#[test]
fn benchmark_handles_u64_endpoint_without_writing_files() {
    let sandbox = Sandbox::new("benchmark");
    let result = sandbox.run(&[
        "--benchmark",
        "--backend",
        "cpu",
        "--start",
        "18446744073709551615",
        "--count",
        "1",
        "--batch-size",
        "1",
        "--threads",
        "1",
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stdout).contains("Verified 1 lengths"));
    assert_eq!(fs::read_dir(&sandbox.0).unwrap().count(), 0);
}

#[test]
fn invalid_search_fails_without_creating_results() {
    let sandbox = Sandbox::new("invalid");
    for args in [
        vec!["--backend", "cpu", "--start", "0"],
        vec!["--backend", "cpu", "--start", "1", "--min-element", "0"],
        vec![
            "--backend",
            "cpu",
            "--start",
            "18446744073709551615",
            "--count",
            "1",
        ],
        vec![
            "--backend",
            "cpu",
            "--start",
            "18446744073709551615",
            "--count",
            "2",
            "--zeroes",
            "1:2",
        ],
        vec!["--backend", "cpu", "--start", "1", "--zeroes", "2:1"],
        vec![
            "--backend",
            "cpu",
            "--start",
            "1",
            "--zeroes",
            "1:2",
            "--batch-size",
            "0",
        ],
    ] {
        let result = sandbox.run(&args);
        assert!(!result.status.success());
        assert_eq!(fs::read_dir(&sandbox.0).unwrap().count(), 0);
    }
}
