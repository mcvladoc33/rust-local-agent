//! Цикл викликів інструментів. Порядок і перевірки контролює цей код, а не модель.
use crate::{config::Config, docs, llm::Engine, tools};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use similar::TextDiff;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

pub const GRAMMAR: &str = include_str!("tool_call.gbnf");
const MAX_STEPS: usize = 12;
const MAX_FAILED_BUILDS: usize = 3;
const MAX_RESULT_CHARS: usize = 4000;
const TIMEOUT: Duration = Duration::from_secs(900);

/// Англійською, бо українські правила займають удвічі більше токенів.
const SYSTEM: &str = r#"You are a Rust coding agent. Reply with EXACTLY one JSON object per step.
Tools:
{"tool":"read_file","args":{"path":"src/main.rs"}}
{"tool":"write_file","args":{"path":"src/main.rs","content":"..."}}
{"tool":"replace_in_file","args":{"path":"src/main.rs","old":"...","new":"..."}}
{"tool":"docs","args":{"krate":"name","query":"method"}}
{"tool":"check","args":{}}
{"tool":"test","args":{}}
{"tool":"done","args":{"summary":"short, in Ukrainian"}}
Rules: read a file before changing it. Never invent external crate methods: look them up with docs.
replace_in_file: old is 1-3 lines copied exactly from read_file; to rewrite a whole file use write_file. Do not edit Cargo.toml unless the task needs it.
Write tests for new code. Fix compiler warnings: call an unused function from main. #[allow] is forbidden. After changes run test, only then done."#;

#[derive(Debug, Deserialize, PartialEq)]
#[serde(tag = "tool", content = "args", rename_all = "snake_case")]
pub enum Call {
    ReadFile {
        path: String,
    },
    WriteFile {
        path: String,
        content: String,
    },
    ReplaceInFile {
        path: String,
        old: String,
        new: String,
    },
    Docs {
        krate: String,
        query: String,
    },
    Check {},
    Test {},
    Done {
        summary: String,
    },
}

/// `safe_path` плюс захист від символічних посилань, що ведуть назовні.
pub fn resolve(root: &Path, relative: &str) -> Result<PathBuf> {
    let path = tools::safe_path(root, relative)?;
    let root = root.canonicalize()?;
    let existing = path
        .ancestors()
        .find(|p| p.symlink_metadata().is_ok())
        .context("шлях не існує")?;
    let real = existing
        .canonicalize()
        .with_context(|| format!("биті посилання заборонені: {relative}"))?;
    ensure!(real.starts_with(&root), "шлях поза проєктом: {relative}");
    Ok(path)
}

pub fn diff(path: &str, old: &str, new: &str) -> String {
    TextDiff::from_lines(old, new)
        .unified_diff()
        .context_radius(2)
        .header(path, path)
        .to_string()
}

/// Замінює фрагмент, лише якщо він трапляється рівно один раз.
pub fn replace_once(text: &str, old: &str, new: &str) -> Result<String> {
    ensure!(!old.is_empty(), "old не може бути порожнім");
    // Модель пише `\n`, а файл у Windows може мати `\r\n`.
    let crlf = text.contains("\r\n");
    let fix = |s: &str| {
        if crlf {
            s.replace("\r\n", "\n").replace('\n', "\r\n")
        } else {
            s.to_owned()
        }
    };
    let (mut old_text, mut new_text) = (fix(old), fix(new));
    let mut count = text.matches(&old_text).count();
    if count == 0 {
        // Модель часто дописує кінцевий перенос рядка, якого у файлі немає.
        let strip = |s: &str| s.trim_end_matches(['\r', '\n']).to_owned();
        let (shorter, replacement) = (strip(&old_text), strip(&new_text));
        if !shorter.is_empty() && text.matches(&shorter).count() == 1 {
            (old_text, new_text, count) = (shorter, replacement, 1);
        }
    }
    if count == 0 {
        let missing = old
            .lines()
            .map(str::trim)
            .find(|line| !line.is_empty() && !text.contains(line));
        let hint = "Скопіюй 1-3 рядки точно з read_file або перепиши файл через write_file";
        match missing {
            Some(line) => bail!(
                "old не знайдено: у файлі немає рядка `{}`. {hint}",
                clip(line, 80)
            ),
            None => bail!("old не знайдено: рядки є, але не підряд. {hint}"),
        }
    }
    ensure!(
        count == 1,
        "фрагмент old знайдено {count} разів: додай сусідні рядки, щоб він був унікальним"
    );
    Ok(text.replacen(&old_text, &new_text, 1))
}

/// Прибирає шум, що не стосується коду: попередження про невикористані залежності
/// (залежностями керує людина) і підсумкові рядки «generated N warnings».
pub fn strip_noise(log: &str) -> String {
    let mut skipping = false;
    let mut kept = Vec::new();
    for line in log.lines() {
        if line.starts_with("warning: unused dependency") {
            skipping = true;
            continue;
        }
        if skipping {
            if line.trim().is_empty() {
                skipping = false;
            } else {
                continue;
            }
        }
        if line.starts_with("warning: `") && line.contains(" generated ") {
            continue;
        }
        kept.push(line);
    }
    kept.join("\n")
}

fn clip(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((end, _)) => format!("{}\n[обрізано]", &text[..end]),
        None => text.to_owned(),
    }
}

pub fn has_warnings(log: &str) -> bool {
    log.lines()
        .any(|l| l.starts_with("warning:") || l.starts_with("warning["))
}

/// Стан одного завдання.
pub struct Session<'a> {
    pub root: PathBuf,
    /// Запитує дозвіл користувача.
    pub confirm: &'a mut dyn FnMut(&str) -> bool,
    /// Чи є зміни, не підтверджені успішним `test`.
    pub dirty: bool,
    pub failed_builds: usize,
}

impl Session<'_> {
    pub fn execute(&mut self, call: &Call) -> Result<String> {
        match call {
            Call::ReadFile { path } => {
                let text = fs::read_to_string(resolve(&self.root, path)?)?;
                Ok(clip(&text, MAX_RESULT_CHARS))
            }
            Call::WriteFile { path, content } => {
                let file = resolve(&self.root, path)?;
                let old = if file.exists() {
                    fs::read_to_string(&file)?
                } else {
                    String::new()
                };
                // Модель бачить лише початок великого файлу і затерла б решту.
                ensure!(
                    old.chars().count() <= MAX_RESULT_CHARS,
                    "файл великий: використай replace_in_file"
                );
                self.save(path, &file, &old, content)
            }
            Call::ReplaceInFile { path, old, new } => {
                let file = resolve(&self.root, path)?;
                let text = fs::read_to_string(&file)?;
                let changed = replace_once(&text, old, new)?;
                self.save(path, &file, &text, &changed)
            }
            Call::Docs { krate, query } => {
                let found = docs::lookup(&self.root, krate, query, 3)?;
                Ok(clip(&found, MAX_RESULT_CHARS))
            }
            Call::Check {} => self.build(&["check", "--all-targets", "--color=never"]),
            Call::Test {} => self.build(&["test", "--color=never"]),
            Call::Done { summary } => {
                ensure!(!self.dirty, "є неперевірені зміни: спершу test");
                Ok(summary.clone())
            }
        }
    }

    fn save(&mut self, name: &str, file: &Path, old: &str, new: &str) -> Result<String> {
        let allows = |text: &str| text.matches("[allow(").count();
        ensure!(
            allows(new) <= allows(old),
            "#[allow] заборонено: виправ причину попередження"
        );
        let patch = diff(name, old, new);
        ensure!(
            (self.confirm)(&format!("{patch}\nЗастосувати зміну в {name}?")),
            "користувач відхилив зміну"
        );
        if let Some(parent) = file.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(file, new)?;
        self.dirty = true;
        Ok(format!("записано {name}"))
    }

    fn build(&mut self, args: &[&str]) -> Result<String> {
        // Збірка й тести виконують код проєкту та залежностей.
        ensure!(
            (self.confirm)(&format!("Запустити cargo {}?", args[0])),
            "користувач відхилив запуск"
        );
        let mut out = tools::cargo(&self.root, args, TIMEOUT)?;
        out.log = strip_noise(&out.log);
        let mut warned = false;
        // `cargo test` не показує, що код невикористаний у звичайній збірці.
        if out.success && args[0] == "test" {
            let check = tools::cargo(&self.root, &["check", "--color=never"], TIMEOUT)?;
            let check_log = strip_noise(&check.log);
            warned = has_warnings(&check_log);
            out.success = check.success;
            if warned || !check.success {
                out.log.push_str("\ncargo check:\n");
                out.log.push_str(&check_log);
            }
        }
        let mut report = tools::filter_log(&out.log, 60);
        if out.success {
            self.failed_builds = 0;
            if args[0] == "test" && !warned {
                self.dirty = false;
            }
        } else {
            self.failed_builds += 1;
            if report.is_empty() {
                let lines: Vec<&str> = out.log.lines().collect();
                report = lines[lines.len().saturating_sub(20)..].join("\n");
            }
        }
        let status = match (out.success, warned) {
            (false, _) => "ПОМИЛКА",
            (true, true) => "Є ПОПЕРЕДЖЕННЯ, виправ їх і повтори test",
            (true, false) => "OK",
        };
        Ok(clip(
            &format!("cargo {}: {status}\n{report}", args[0]),
            MAX_RESULT_CHARS,
        ))
    }
}

/// Найновіші записи історії, що разом із завданням вміщуються в ліміт.
pub fn fit_history(task: &str, history: &[String], fits: impl Fn(&str) -> bool) -> Option<String> {
    (0..=history.len()).find_map(|skip| {
        // Останній результат не можна викинути мовчки.
        if skip == history.len() && !history.is_empty() {
            return None;
        }
        let user = format!("ЗАВДАННЯ: {task}\n\n{}", history[skip..].join("\n\n"));
        fits(&user).then_some(user)
    })
}

pub fn run(
    engine: &Engine,
    cfg: &Config,
    root: &Path,
    task: &str,
    confirm: &mut dyn FnMut(&str) -> bool,
) -> Result<String> {
    ensure!(
        root.join("Cargo.toml").is_file(),
        "{} не є проєктом cargo",
        root.display()
    );
    let system = format!("{SYSTEM}\n\nФАКТИ:\n{}", tools::toolchain_facts()?);
    let mut session = Session {
        root: root.to_owned(),
        confirm,
        dirty: false,
        failed_builds: 0,
    };
    let mut context = engine.session(cfg)?;
    let mut history = Vec::new();
    for step in 1..=MAX_STEPS {
        let limit = cfg.n_ctx as usize - cfg.max_tokens;
        let user = fit_history(task, &history, |user| {
            engine.count_tokens(&system, user) <= limit
        })
        .context("крок не вміщується в контекст: збільш n_ctx")?;

        eprintln!("\n--- крок {step}/{MAX_STEPS} ---");
        let mut raw = Vec::new();
        let stats = context.generate(cfg, &system, &user, Some(GRAMMAR), &mut raw)?;
        let raw = String::from_utf8_lossy(&raw).trim().to_owned();
        eprintln!("{}\n[{stats}]", clip(&raw, 300));

        let (shown, result) = match serde_json::from_str::<Call>(&raw) {
            Ok(call) => {
                let result = session.execute(&call);
                if let (Call::Done { .. }, Ok(summary)) = (&call, &result) {
                    return Ok(summary.clone());
                }
                (clip(&raw, 600), result)
            }
            Err(error) => (
                clip(&raw, 200),
                Err(anyhow::anyhow!(
                    "JSON неповний (мабуть, перевищено max_tokens): {error}"
                )),
            ),
        };
        let result = result.unwrap_or_else(|error| format!("ПОМИЛКА: {error:#}"));
        eprintln!("{}", clip(&result, 800));
        history.push(format!("ТИ: {shown}\nРЕЗУЛЬТАТ:\n{result}"));
        if session.failed_builds >= MAX_FAILED_BUILDS {
            bail!("{MAX_FAILED_BUILDS} невдалі збірки поспіль: потрібна твоя допомога");
        }
    }
    bail!("ліміт {MAX_STEPS} кроків вичерпано")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Тимчасовий проєкт, що прибирається після тесту.
    struct Temp(PathBuf);

    impl Temp {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("agent-{name}-{}", std::process::id()));
            fs::create_dir_all(dir.join("src")).unwrap();
            fs::write(dir.join("src/a.rs"), "fn a() {}\n").unwrap();
            Self(dir)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn replace() -> Call {
        serde_json::from_str(
            r#"{"tool":"replace_in_file","args":{"path":"src/a.rs","old":"a()","new":"b()"}}"#,
        )
        .unwrap()
    }

    #[test]
    fn parses_calls() {
        let check: Call = serde_json::from_str(r#"{"tool":"check","args":{}}"#).unwrap();
        assert_eq!(check, Call::Check {});
        assert!(serde_json::from_str::<Call>(r#"{"tool":"rm","args":{}}"#).is_err());
    }

    #[test]
    fn edit_requires_confirmation() {
        let temp = Temp::new("deny");
        let mut deny = |_: &str| false;
        let mut session = Session {
            root: temp.0.clone(),
            confirm: &mut deny,
            dirty: false,
            failed_builds: 0,
        };
        assert!(session.execute(&replace()).is_err());
        let text = fs::read_to_string(temp.0.join("src/a.rs")).unwrap();
        assert_eq!(text, "fn a() {}\n");
    }

    #[test]
    fn done_is_blocked_until_tested() {
        let temp = Temp::new("dirty");
        let mut allow = |_: &str| true;
        let mut session = Session {
            root: temp.0.clone(),
            confirm: &mut allow,
            dirty: false,
            failed_builds: 0,
        };
        session.execute(&replace()).unwrap();
        let done = Call::Done {
            summary: "ok".into(),
        };
        assert!(session.execute(&done).is_err());
    }

    #[test]
    fn replace_needs_unique_match_and_keeps_crlf() {
        assert!(replace_once("a a", "a", "b").is_err());
        assert!(replace_once("a", "x", "b").is_err());
        assert_eq!(
            replace_once("1\r\n2\r\n", "1\n2", "3\n4").unwrap(),
            "3\r\n4\r\n"
        );
    }

    #[test]
    fn replace_tolerates_trailing_newline_and_explains_misses() {
        // У файлі немає кінцевого переносу, а модель його дописала.
        assert_eq!(
            replace_once("fn a() {}\nfn b() {}", "fn b() {}\n", "fn c() {}\n").unwrap(),
            "fn a() {}\nfn c() {}"
        );
        let error = replace_once("fn a() {}", "fn zzz() {}", "x").unwrap_err();
        let text = format!("{error}");
        assert!(
            text.contains("fn zzz() {}") && text.contains("write_file"),
            "{text}"
        );
        let two = replace_once("a\nb\na", "a", "c").unwrap_err();
        assert!(format!("{two}").contains("2 разів"));
    }

    #[test]
    fn noise_hides_unused_dependency_warnings_only() {
        let log = "warning: unused dependency `clap`\n --> Cargo.toml:7:1\n  |\n7 | clap = \"1\"\n  |\nhelp: consider removing\n\n\
warning: unused variable: `x`\n --> src/main.rs:2:9\n\n\
warning: `ram` (bin \"ram\") generated 2 warnings\n";
        let clean = strip_noise(log);
        assert!(!clean.contains("clap") && !clean.contains("generated"));
        assert!(clean.contains("unused variable"));
        assert!(has_warnings(&clean));
        assert!(!has_warnings(&strip_noise(
            &log[..log.find("warning: unused variable").unwrap()]
        )));
    }

    #[test]
    fn warnings_block_done_and_allow_is_rejected() {
        let temp = Temp::new("warn");
        fs::write(
            temp.0.join("Cargo.toml"),
            "[package]\nname = \"w\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[workspace]\n",
        )
        .unwrap();
        fs::write(temp.0.join("src/main.rs"), "fn unused() {}\nfn main() {}\n").unwrap();
        let mut allow = |_: &str| true;
        let mut session = Session {
            root: temp.0.clone(),
            confirm: &mut allow,
            dirty: true,
            failed_builds: 0,
        };
        let report = session.execute(&Call::Test {}).unwrap();
        assert!(report.contains("ПОПЕРЕДЖЕННЯ") && session.dirty);
        let silence = Call::WriteFile {
            path: "src/main.rs".into(),
            content: "#![allow(dead_code)]\nfn main() {}\n".into(),
        };
        assert!(session.execute(&silence).is_err());
    }

    #[test]
    fn system_prompt_examples_are_valid_calls() {
        let examples: Vec<&str> = SYSTEM.lines().filter(|l| l.starts_with('{')).collect();
        assert_eq!(examples.len(), 7);
        for example in examples {
            assert!(serde_json::from_str::<Call>(example).is_ok(), "{example}");
        }
    }

    #[test]
    fn diff_shows_both_sides() {
        let patch = diff("f", "old\n", "new\n");
        assert!(patch.contains("-old") && patch.contains("+new"));
    }

    #[cfg(unix)]
    #[test]
    fn symlink_cannot_escape() {
        let temp = Temp::new("link");
        std::os::unix::fs::symlink("/etc", temp.0.join("out")).unwrap();
        std::os::unix::fs::symlink("/nowhere/x", temp.0.join("broken")).unwrap();
        assert!(resolve(&temp.0, "out/passwd").is_err());
        assert!(resolve(&temp.0, "broken").is_err());
        assert!(resolve(&temp.0, "src/new/file.rs").is_ok());
    }

    #[test]
    fn history_drops_oldest_first() {
        let history = vec!["old".repeat(50), "new".to_owned()];
        let user = fit_history("t", &history, |u| u.len() < 40).unwrap();
        assert!(user.contains("new") && !user.contains("old"));
        assert!(fit_history("t", &history, |u| u.len() < 5).is_none());
    }
}
