use crate::cancel;
use anyhow::{Context, Result, bail};
use std::{
    fs,
    io::{Read, Seek},
    path::{Component, Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};
use wait_timeout::ChildExt;

/// Відносний шлях усередині проєкту, без `..` і абсолютних шляхів.
pub fn safe_path(root: &Path, relative: &str) -> Result<PathBuf> {
    let path = Path::new(relative);
    let normal = path
        .components()
        .all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
    if !normal {
        bail!("шлях поза проєктом: {relative}");
    }
    Ok(root.join(path))
}

/// Залишає блоки `error`/`warning` та підсумки тестів.
pub fn filter_log(log: &str, max_lines: usize) -> String {
    let mut keep = false;
    let mut lines = Vec::new();
    for line in log.lines() {
        // Після `panicked at` ідуть `left` і `right`: без них тест не виправити.
        if line.starts_with("error") || line.starts_with("warning") || line.contains("panicked at")
        {
            keep = true;
        } else if line.trim().is_empty() {
            keep = false;
        }
        if keep || line.starts_with("test result") {
            lines.push(line);
        }
    }
    lines.truncate(max_lines);
    lines.join("\n")
}

pub struct Outcome {
    pub success: bool,
    pub log: String,
}

/// Як часто під час очікування `cargo` перевіряється скасування.
const POLL: Duration = Duration::from_millis(100);

/// Чекає порціями по `POLL`. `None`: таймаут минув.
fn wait_or_cancel<T>(
    timeout: Duration,
    mut wait: impl FnMut(Duration) -> std::io::Result<Option<T>>,
) -> Result<Option<T>> {
    let started = Instant::now();
    loop {
        cancel::check()?;
        let left = timeout.saturating_sub(started.elapsed());
        if let Some(status) = wait(left.min(POLL))? {
            return Ok(Some(status));
        }
        if left.is_zero() {
            return Ok(None);
        }
    }
}

/// Вивід іде у файл, щоб довгий лог не заблокував процес.
pub fn cargo(dir: &Path, args: &[&str], timeout: Duration) -> Result<Outcome> {
    // Паралельні виклики можуть отримати однаковий час (Windows: os error 80), тому є лічильник.
    static NEXT: AtomicU64 = AtomicU64::new(0);
    cancel::check()?;
    let log_path = std::env::temp_dir().join(format!(
        "agent-{}-{}-{}.log",
        std::process::id(),
        std::time::UNIX_EPOCH.elapsed()?.as_nanos(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = fs::File::options()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&log_path)?;
    let mut child = Command::new("cargo")
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(file.try_clone()?)
        .stderr(file.try_clone()?)
        .spawn()
        .context("не вдалося запустити cargo")?;
    let status = wait_or_cancel(timeout, |slice| child.wait_timeout(slice));
    // Таймаут, скасування чи помилка очікування: `cargo` не лишається працювати.
    if !matches!(status, Ok(Some(_))) {
        child.kill()?;
        child.wait()?;
    }
    let mut bytes = Vec::new();
    file.rewind()?;
    file.read_to_end(&mut bytes)?;
    drop(file);
    fs::remove_file(&log_path)?;
    let Some(status) = status? else {
        bail!("cargo {args:?}: перевищено таймаут");
    };
    Ok(Outcome {
        success: status.success(),
        log: String::from_utf8_lossy(&bytes).into_owned(),
    })
}

/// `rustc 1.2.3 (хеш дата)` → `rustc 1.2.3`: хеш лише займає токени.
fn short_version(line: &str) -> &str {
    line.split(" (").next().unwrap_or(line).trim()
}

/// Факти з машини користувача, щоб модель не брала версії з пам'яті.
pub fn toolchain_facts() -> Result<String> {
    let mut facts = String::new();
    for tool in ["rustc", "cargo"] {
        let out = Command::new(tool)
            .arg("--version")
            .output()
            .with_context(|| format!("не вдалося запустити {tool}"))?;
        if !out.status.success() {
            bail!("{tool} --version завершився з помилкою");
        }
        facts.push_str(short_version(&String::from_utf8_lossy(&out.stdout)));
        facts.push('\n');
    }
    Ok(facts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waiting_stops_on_cancel_and_on_timeout() {
        use std::sync::{Arc, atomic::AtomicBool};
        let flag = Arc::new(AtomicBool::new(false));
        let _watch = cancel::watch(Arc::clone(&flag));
        let late = wait_or_cancel::<()>(Duration::ZERO, |_| Ok(None));
        assert_eq!(late.unwrap(), None);

        let mut polls = 0;
        let stopped = wait_or_cancel::<()>(Duration::from_secs(60), |_| {
            polls += 1;
            flag.store(polls == 3, std::sync::atomic::Ordering::Relaxed);
            Ok(None)
        });
        assert!(stopped.unwrap_err().is::<cancel::Cancelled>());
        assert_eq!(polls, 3);
        // Піднятий прапорець не дає навіть запустити `cargo`.
        let refused = cargo(Path::new("."), &["--version"], Duration::from_secs(60));
        assert!(refused.is_err_and(|e| e.is::<cancel::Cancelled>()));
    }

    #[test]
    fn blocks_escape() {
        let root = Path::new("project");
        assert!(safe_path(root, "src/main.rs").is_ok());
        assert!(safe_path(root, "../secret").is_err());
        assert!(safe_path(root, "/etc/passwd").is_err());
    }

    #[test]
    fn keeps_only_diagnostics() {
        let log = "   Compiling a\nerror[E0599]: no method\n --> src/main.rs:1\n\nnoise";
        assert_eq!(
            filter_log(log, 10),
            "error[E0599]: no method\n --> src/main.rs:1"
        );
        assert_eq!(filter_log(log, 1), "error[E0599]: no method");
    }

    #[test]
    fn keeps_assert_values() {
        let log = "thread 't' panicked at src/main.rs:1:1:\nassertion failed\n  left: 2\n right: 1\n\nnoise";
        let shown = filter_log(log, 10);
        assert!(shown.contains("left: 2") && shown.contains("right: 1"));
        assert!(!shown.contains("noise"));
    }

    #[test]
    fn reports_installed_versions() {
        let facts = toolchain_facts().unwrap();
        assert!(facts.starts_with("rustc ") && facts.contains("\ncargo "));
    }

    #[test]
    fn drops_commit_hash_from_version() {
        assert_eq!(
            short_version("cargo 1.2.3 (abc 2026-01-01)\n"),
            "cargo 1.2.3"
        );
        assert_eq!(
            short_version("rustc 1.2.3-nightly\n"),
            "rustc 1.2.3-nightly"
        );
    }

    #[test]
    fn runs_cargo() {
        let out = cargo(Path::new("."), &["--version"], Duration::from_secs(60)).unwrap();
        assert!(out.success && out.log.starts_with("cargo "));
    }
}
