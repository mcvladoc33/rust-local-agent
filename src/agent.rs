//! Цикл викликів інструментів. Порядок і перевірки контролює цей код, а не модель.
use crate::{
    api,
    config::Config,
    console::{self, say},
    coverage, docs,
    flow::{self, Flow},
    llm::Model,
    plan::PlanStep,
    samples, tools,
};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use similar::TextDiff;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

pub const GRAMMAR: &str = include_str!("tool_call.gbnf");
/// Помилки виправляються по одній, тож кроків треба більше.
const MAX_STEPS: usize = 20;
/// Файл із помилкою показується в запиті цілим лише якщо він невеликий.
const MAX_SHOWN_FILE: usize = 2500;
/// Скільки попередніх проблем нагадувати.
const MAX_NOTES: usize = 4;
/// `test` запускається після кожного запису, тож 3 спроб на виправлення тесту замало.
const MAX_FAILED_BUILDS: usize = 5;
/// Далі модель лише повторюється, а кожен крок на CPU коштує хвилини.
const MAX_UNCHANGED: usize = 3;
/// Стільки обірваних відповідей поспіль: крок завеликий для `max_tokens`.
const MAX_TRUNCATED: usize = 3;
/// Програма тричі не запустилась після `done`: модель не знає, як виправити.
const MAX_FAILED_RUNS: usize = 3;
/// Стільки різних версій коду з тим самим `left`/`right` означають, що хибним може бути тест.
const MAX_SAME_ASSERT: usize = 3;
/// Програма, що чекає чи крутиться в циклі, не повинна тримати звіт чверть години.
const RUN_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_RUN_CHARS: usize = 1500;
const LOCK_PAUSE: Duration = Duration::from_secs(3);
const MAX_RESULT_CHARS: usize = 4000;
const TIMEOUT: Duration = Duration::from_secs(900);
/// Кінець завдання проміжного кроку; за ним `run_part` дозволяє ще не викликаний код.
const HELPER_STEP: &str = "Це проміжний крок: напиши лише цю функцію та її тест. main і решту не чіпай, попередження про ще не викликаний код тут дозволене. Коли cargo test проходить, done.";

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
Put tests in the same file: #[cfg(test)] mod tests with #[test] fns (a binary crate cannot be imported from tests/). Command-line arguments are positional (std::env::args or a clap struct without #[arg(long)]) unless the task names flags. If the task shows a crate example, copy its API.
Write tests for new code; one assert_eq per test on the whole result, e.g. assert_eq!(f(x), (1, 2)). Fix compiler warnings: call an unused function from main. #[allow] is forbidden. main must do only what the task asks: replace the default Hello world println with the real call and its output, no extra demo prints. test runs automatically after each change; call done when it is OK."#;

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

/// Що `--yes` схвалює без людини: `cargo check/test` і зміни в `.rs`, крім `build.rs`.
/// Усе інше (`Cargo.toml`, `.cargo/config.toml`) питається, бо перелік дозволеного
/// надійніший за перелік забороненого.
pub fn auto_approves(question: &str) -> bool {
    let last = question.lines().last().unwrap_or_default();
    if last == "Запустити cargo test?" || last == "Запустити cargo check?" {
        return true;
    }
    last.strip_prefix("Застосувати зміну в ")
        .and_then(|rest| rest.strip_suffix('?'))
        .is_some_and(|name| {
            let name = name.to_lowercase().replace('\\', "/");
            name.ends_with(".rs") && name.rsplit('/').next() != Some("build.rs")
        })
}

/// Перша річ верхнього рівня (`use`, `fn`, `struct`, `enum`), що стоїть у файлі двічі.
/// Модель «виправляє» помилку, дописуючи копію замість заміни, і файл ламається ще більше.
fn duplicate_item(text: &str) -> Option<String> {
    const TOP: [&str; 8] = [
        "use ",
        "pub use ",
        "fn ",
        "pub fn ",
        "struct ",
        "pub struct ",
        "enum ",
        "pub enum ",
    ];
    let mut seen: Vec<&str> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end();
        if !TOP.iter().any(|prefix| line.starts_with(prefix)) {
            continue;
        }
        let key = if line.ends_with(';') {
            line
        } else {
            line.split(['(', '{', '<'])
                .next()
                .unwrap_or(line)
                .trim_end()
        };
        if seen.contains(&key) {
            return Some(key.to_owned());
        }
        seen.push(key);
    }
    None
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
    if count == 0
        && let Some((fixed_old, fixed_new)) = fix_typos(text, &old_text, &new_text)
        && text.matches(&fixed_old).count() == 1
    {
        (old_text, new_text, count) = (fixed_old, fixed_new, 1);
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

/// Відстань Левенштейна між словами.
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = (up + 1).min(row[j] + 1).min(diag + usize::from(ca != *cb));
            diag = up;
        }
    }
    row[b.len()]
}

/// Опечатка в назві (`ratui` замість `ratatui`): слово з `old`, якого немає у файлі,
/// замінюється єдиним схожим словом файлу в `old` і в `new`. Модель повторює таку
/// опечатку з кроку в крок, а кожен крок на CPU коштує хвилину.
fn fix_typos(text: &str, old: &str, new: &str) -> Option<(String, String)> {
    let words = |s: &str| -> BTreeSet<String> {
        s.split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|w| w.chars().count() >= 4)
            .map(str::to_owned)
            .collect()
    };
    let known = words(text);
    let (mut old, mut new) = (old.to_owned(), new.to_owned());
    let mut fixed = false;
    for word in words(&old) {
        if known.contains(&word) {
            continue;
        }
        let mut near = known.iter().filter(|k| edit_distance(k, &word) <= 2);
        let (Some(best), None) = (near.next(), near.next()) else {
            continue;
        };
        old = old.replace(&word, best);
        new = new.replace(&word, best);
        fixed = true;
    }
    fixed.then_some((old, new))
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

/// Прибирає попередження про ще не викликаний чи не прочитаний код.
fn without_unused(log: &str) -> String {
    let mut skipping = false;
    log.lines()
        .filter(|line| {
            if line.starts_with("warning")
                && ["never used", "never constructed", "never read"]
                    .iter()
                    .any(|end| line.contains(end))
            {
                skipping = true;
            } else if skipping && line.trim().is_empty() {
                skipping = false;
                return false;
            }
            !skipping
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Модель часто переписує `src/main.rs` без `fn main`, і крок падає з E0601, хоча сама
/// функція тут ні до чого. Повертає новий текст із `fn main` зі старої версії: порожньою
/// заготовкою, якщо старий `main` був шаблонним «Hello, world!».
fn keep_main(old: &str, new: &str) -> Option<String> {
    if new.contains("fn main(") {
        return None;
    }
    let start = old.find("fn main(")?;
    let open = start + old[start..].find('{')?;
    let mut depth = 0usize;
    let mut end = None;
    for (i, c) in old[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(open + i + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    let block = &old[start..end?];
    let block = if block.contains("Hello, world!") {
        "fn main() {}"
    } else {
        block
    };
    Some(format!("{}\n\n{block}\n", new.trim_end()))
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

/// `link.exe` не зміг відкрити вихідний `.exe`: у Windows його ще тримає інший процес
/// (зазвичай антивірус після попереднього запуску).
fn locked_output(log: &str) -> bool {
    log.contains("LNK1104")
}

/// Скільки тестів пройшло за всіма рядками `test result:`.
fn passed_tests(log: &str) -> usize {
    log.lines()
        .filter_map(|l| l.strip_prefix("test result: "))
        .filter_map(|l| {
            let before = l.split_once(" passed")?.0;
            before.rsplit(' ').next()?.parse::<usize>().ok()
        })
        .sum()
}

/// Увесь `.rs` у теці, рекурсивно. Символічні посилання пропускаються.
fn rust_sources(dir: &Path, found: &mut Vec<String>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => rust_sources(&path, found),
            Ok(kind) if kind.is_file() && path.extension().is_some_and(|e| e == "rs") => {
                found.extend(fs::read_to_string(&path).ok());
            }
            _ => {}
        }
    }
}

/// Стан одного завдання.
pub struct Session<'a> {
    pub root: PathBuf,
    /// Запитує дозвіл користувача.
    pub confirm: &'a mut dyn FnMut(&str) -> bool,
    /// Що вже зроблено і що дозволено далі.
    pub flow: Flow,
    /// Для звіту: записані файли й тести, що пройшли в останньому `test`.
    changed: BTreeSet<String>,
    /// Вміст `.rs` у `src` до першого запису: з ним порівнюються змінені функції.
    originals: BTreeMap<String, String>,
    tests_passed: usize,
    /// Впалі `assert_eq!` (тест, left, right) і версії коду, на яких вони повторились.
    failing: BTreeMap<(String, String, String), BTreeSet<String>>,
    /// Пояснення для людини, коли очікування тесту схоже на хибне.
    doubtful: Option<String>,
    /// Крок із «## Кроки»: `done` без жодної зміни означав би, що його пропущено.
    require_change: bool,
    /// Проміжний крок: функцію викличе лише наступний, тож `dead_code` не блокує `done`.
    helper: bool,
}

impl<'a> Session<'a> {
    pub fn new(root: PathBuf, confirm: &'a mut dyn FnMut(&str) -> bool) -> Self {
        Self {
            root,
            confirm,
            flow: Flow::default(),
            changed: BTreeSet::new(),
            originals: BTreeMap::new(),
            tests_passed: 0,
            failing: BTreeMap::new(),
            doubtful: None,
            require_change: false,
            helper: false,
        }
    }
}

impl Session<'_> {
    pub fn execute(&mut self, call: &Call) -> Result<String> {
        match call {
            Call::ReadFile { path } => {
                let file = resolve(&self.root, path)?;
                ensure!(
                    file.is_file(),
                    "файлу {path} ще немає: не читай, а створи його через write_file"
                );
                let text = fs::read_to_string(file)?;
                if self.flow.on_read(path) {
                    bail!(
                        "файл {path} уже прочитано і він не змінювався: не читай його знову. \
                         Виклич replace_in_file (old: 1-3 рядки з файлу) або write_file"
                    );
                }
                // Переписаний цілком файл із тестами не вміщується в `max_tokens`.
                let hint = if text.chars().count() > 500 {
                    "[Файл прочитано. Він уже містить код: не переписуй його через write_file, \
                     а зміни чи додай потрібне через replace_in_file.]"
                } else {
                    "[Файл прочитано. Якщо завдання вимагає змін, зроби їх: replace_in_file або write_file.]"
                };
                Ok(format!("{}\n\n{hint}", clip(&text, MAX_RESULT_CHARS)))
            }
            Call::WriteFile { path, content } => {
                let file = resolve(&self.root, path)?;
                self.flow.allow_change(path, file.exists())?;
                let old = if file.exists() {
                    fs::read_to_string(&file)?
                } else {
                    String::new()
                };
                // Модель бачить лише початок великого файлу і затерла б решту.
                // Зіпсований копіями файл дозволено переписати: правкою його вже не врятувати.
                ensure!(
                    old.chars().count() <= MAX_RESULT_CHARS || duplicate_item(&old).is_some(),
                    "файл великий: використай replace_in_file"
                );
                if duplicate_item(&old).is_none()
                    && let Some(item) = duplicate_item(content)
                {
                    bail!("у новому файлі `{item}` стоїть двічі: залиш одну копію");
                }
                if content.trim_end() == old.trim_end() {
                    self.flow.on_unchanged(false);
                }
                self.save(path, &file, &old, content)
            }
            Call::ReplaceInFile { path, old, new } => {
                let file = resolve(&self.root, path)?;
                self.flow.allow_change(path, file.exists())?;
                let text = fs::read_to_string(&file)?;
                let changed = replace_once(&text, old, new)?;
                if duplicate_item(&text).is_none()
                    && let Some(item) = duplicate_item(&changed)
                {
                    bail!(
                        "після правки `{item}` стоїть у файлі двічі: заміни наявний фрагмент, а не дописуй копію"
                    );
                }
                if changed.trim_end() == text.trim_end() {
                    self.flow.on_unchanged(true);
                }
                self.save(path, &file, &text, &changed)
            }
            Call::Docs { krate, query } => {
                ensure!(
                    !matches!(krate.trim(), "std" | "core" | "alloc" | "rust"),
                    "docs лише для зовнішніх крейтів із Cargo.toml; std відомий, пиши код без docs"
                );
                self.flow.begin_docs(krate, query)?;
                let found = docs::lookup(&self.root, krate, query, 3)?;
                Ok(clip(&found, MAX_RESULT_CHARS))
            }
            Call::Check {} => self.build(&["check", "--all-targets", "--color=never"]),
            Call::Test {} => self.build(&["test", "--color=never"]),
            Call::Done { summary } => {
                self.allow_done()?;
                Ok(summary.clone())
            }
        }
    }

    /// Усі умови `done`: крок виконано, `test` чистий, змінені функції мають тести.
    fn allow_done(&self) -> Result<()> {
        ensure!(
            !self.require_change || !self.changed.is_empty(),
            "цей крок ще не виконано: спершу зміни код і додай для нього тест"
        );
        self.flow.allow_done()?;
        if let Some(problem) = self.untested() {
            bail!("{problem}");
        }
        Ok(())
    }

    /// Що не дає `done` щодо тестів: зниклий тест або нова чи змінена функція без тесту.
    fn untested(&self) -> Option<String> {
        let changes: Vec<(String, String, String)> = self
            .originals
            .iter()
            .filter_map(|(name, old)| {
                let file = resolve(&self.root, name).ok()?;
                let new = fs::read_to_string(file).ok()?;
                Some((name.clone(), old.clone(), new))
            })
            .collect();
        let mut sources = Vec::new();
        for dir in ["src", "tests"] {
            rust_sources(&self.root.join(dir), &mut sources);
        }
        // Зелені тести нічого не варті, якщо модель стерла тест, що був до завдання.
        let removed = coverage::removed_tests(&changes, &sources);
        if !removed.is_empty() {
            let names: Vec<String> = removed
                .iter()
                .map(|(file, name)| format!("`{name}` ({file})"))
                .collect();
            return Some(format!(
                "ЗНИК ТЕСТ: {}. Поверни його в код: тести, що були до завдання, видаляти не можна.",
                names.join(", ")
            ));
        }
        let missing = coverage::untested(&changes, &sources);
        if missing.is_empty() {
            return None;
        }
        let names: Vec<String> = missing
            .iter()
            .map(|(file, name)| format!("`{name}` ({file})"))
            .collect();
        Some(format!(
            "НЕМАЄ ТЕСТУ для {}: додай #[test], який викликає цю функцію й порівнює результат. Якщо її неможливо перевірити (читає ввід, лише друкує), перенеси її код у main.",
            names.join(", ")
        ))
    }

    /// Підсумок після `done`. Факти збирає код: модель може стверджувати що завгодно.
    pub fn report(&mut self, summary: &str, steps: usize, run_args: &[String]) -> String {
        let run = self.run_program(run_args).1;
        self.finish(summary, steps, &run)
    }

    /// Звіт із готовим результатом запуску.
    pub fn finish(&mut self, summary: &str, steps: usize, run: &str) -> String {
        let changed: Vec<&str> = self.changed.iter().map(String::as_str).collect();
        let changed = if changed.is_empty() {
            "немає".to_owned()
        } else {
            changed.join(", ")
        };
        let tests = self.tests_passed;
        format!(
            "{summary}\n\nЗВІТ\nкроків: {steps}\nзмінені файли: {changed}\nтестів пройшло: {tests}\n{run}"
        )
    }

    /// `cargo run` лише після згоди; `--yes` його не схвалює.
    /// `true` лише коли програма запустилась і завершилась з помилкою: пропуск,
    /// таймаут чи збій самого cargo не доводять, що код хибний.
    pub fn run_program(&mut self, run_args: &[String]) -> (bool, String) {
        if !self.root.join("src/main.rs").is_file() {
            return (false, "запуск: немає src/main.rs".to_owned());
        }
        let shown = if run_args.is_empty() {
            "cargo run".to_owned()
        } else {
            format!("cargo run -- {}", run_args.join(" "))
        };
        if !(self.confirm)(&format!("Запустити {shown}?")) {
            return (false, "запуск: пропущено".to_owned());
        }
        let mut args = vec!["run", "--quiet", "--color=never", "--"];
        args.extend(run_args.iter().map(String::as_str));
        match tools::cargo(&self.root, &args, RUN_TIMEOUT) {
            Ok(out) => {
                let status = if out.success {
                    "OK"
                } else {
                    "код помилки"
                };
                let text = format!(
                    "запуск `{shown}`: {status}\n{}",
                    clip(out.log.trim_end(), MAX_RUN_CHARS)
                );
                (!out.success, text)
            }
            Err(error) => (false, format!("запуск `{shown}` не вдався: {error:#}")),
        }
    }

    /// Після запису `test` запускає код, а не модель: інакше вона витрачає кроки
    /// на `read_file` і переписування замість перевірки. Дозвіл питається як завжди.
    pub fn follow_up(&mut self, call: &Call, result: Result<String>) -> Result<String> {
        let path = match call {
            Call::WriteFile { path, .. } | Call::ReplaceInFile { path, .. } => path,
            _ => return result,
        };
        let written = result?;
        if !(path.ends_with(".rs") || path.ends_with("Cargo.toml")) {
            return Ok(written);
        }
        // Файл уже записаний: відмова від запуску не скасовує цього.
        Ok(match self.execute(&Call::Test {}) {
            Ok(report) => {
                let next = if self.allow_done().is_ok() {
                    "\nЯкщо завдання виконано, виклич done."
                } else {
                    ""
                };
                format!("{written}\n{report}{next}")
            }
            Err(error) => format!("{written}\ntest не запущено: {error:#}"),
        })
    }

    fn save(&mut self, name: &str, file: &Path, old: &str, new: &str) -> Result<String> {
        let allows = |text: &str| text.matches("[allow(").count();
        let restored = if flow::key(name) == "src/main.rs" {
            keep_main(old, new)
        } else {
            None
        };
        let kept_main = restored.is_some();
        let new = restored.as_deref().unwrap_or(new);
        // Інакше модель витрачає крок (до 160 с) на той самий файл чи кінцевий перенос рядка.
        ensure!(
            new.trim_end() != old.trim_end(),
            "файл не змінився: новий вміст такий самий. Зміни рядок, що спричинив помилку"
        );
        ensure!(
            allows(new) <= allows(old),
            "#[allow] заборонено: виправ причину попередження"
        );
        ensure!(
            !name.ends_with(".rs")
                || coverage::discarded_calls(new) <= coverage::discarded_calls(old),
            "`let _ = f(..)` лише ховає попередження: надрукуй результат функції або використай його"
        );
        if name.ends_with(".rs") {
            let manifest = resolve(&self.root, "Cargo.toml")
                .ok()
                .and_then(|path| fs::read_to_string(path).ok());
            let deps = manifest.map(|m| flow::dependencies(&m)).unwrap_or_default();
            self.flow.allow_code(old, new, &deps)?;
        }
        let patch = diff(name, old, new);
        ensure!(
            (self.confirm)(&format!("{patch}\nЗастосувати зміну в {name}?")),
            "користувач відхилив зміну"
        );
        if let Some(parent) = file.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(file, new)?;
        self.flow.on_write(name);
        let key = flow::key(name);
        if key.starts_with("src/") && key.ends_with(".rs") {
            self.originals.entry(key).or_insert_with(|| old.to_owned());
        }
        self.changed.insert(name.replace('\\', "/"));
        if kept_main {
            return Ok(format!(
                "записано {name}. У новому тексті не було fn main: її взято зі старої версії файлу, не видаляй її"
            ));
        }
        Ok(format!("записано {name}"))
    }

    /// Запит для виправлення однієї проблеми: що вже було, поточний файл і результат.
    /// Старі виклики не повторюються, тож історія не росте.
    fn focus(&mut self, written: &str, tried: &[String], report: &str) -> String {
        let path = error_file(report).unwrap_or_else(|| written.replace('\\', "/"));
        let mut entry = String::new();
        if !tried.is_empty() {
            entry.push_str(&format!(
                "ВЖЕ БУЛО (не повертай ці помилки):\n{}\n\n",
                tried.join("\n")
            ));
        }
        let source = resolve(&self.root, &path)
            .ok()
            .and_then(|file| fs::read_to_string(file).ok());
        let text = source
            .as_ref()
            .filter(|text| text.chars().count() <= MAX_SHOWN_FILE);
        // Великий файл не показується цілим: модель читає його й переписує повністю
        // (~4 хв), тож замість нього лише місце з помилки.
        let part = source
            .as_ref()
            .filter(|_| text.is_none())
            .and_then(|source| {
                let line = report_line(report, &path)?;
                let shown = function_around(source, line).or_else(|| lines_around(source, line))?;
                Some((line, shown))
            });
        let broken = report
            .lines()
            .any(|l| l.starts_with("error[") || l.starts_with("error:"));
        let mut advice = "Виправ лише цю проблему.";
        if let Some(text) = text {
            // Переписаний цілком файл коштує хвилин і часто приносить нові помилки.
            if broken {
                self.flow.force_edit();
                advice =
                    "Виправ лише цю проблему через replace_in_file: old це 1-3 рядки з файлу вище.";
                if tried.contains(&note(report)) {
                    advice = "Ця помилка вже була: той спосіб не працює. Не повертайся до нього, візьми інший метод чи поле зі списку з вихідників. Виправ через replace_in_file.";
                }
            }
            let block = !self.has_unread(&path);
            self.flow.on_shown(&path, block);
            entry.push_str(&format!(
                "ЗАРАЗ у {path} (читати не треба):\n```rust\n{}\n```\n",
                text.trim_end()
            ));
        } else if let Some((line, shown)) = part {
            if broken || report.contains("panicked at") {
                self.flow.force_edit();
                advice = "Файл великий, тому показано лише місце з проблемою. Виправ лише її через replace_in_file: old це 1-3 рядки з фрагмента вище, дослівно.";
                if tried.contains(&note(report)) {
                    advice = "Ця проблема вже була: той спосіб не працює. Не повертайся до нього, візьми інший метод чи поле зі списку з вихідників. Виправ через replace_in_file.";
                }
            }
            let block = !self.has_unread(&path);
            self.flow.on_shown(&path, block);
            entry.push_str(&format!(
                "ФРАГМЕНТ {path}, рядок {line} (увесь файл читати не треба):\n```rust\n{}\n```\n",
                shown.trim_end()
            ));
        }
        entry.push_str(&format!("РЕЗУЛЬТАТ:\n{report}\n{advice}"));
        entry
    }

    /// Чи є в `src` файли, яких модель не бачила (крім `shown`); тека теж рахується.
    fn has_unread(&self, shown: &str) -> bool {
        let Ok(entries) = fs::read_dir(self.root.join("src")) else {
            return true;
        };
        entries.flatten().any(|e| {
            let path = format!("src/{}", e.file_name().to_string_lossy());
            path != shown && !self.flow.knows(&path)
        })
    }

    /// Вигаданий метод чи шлях: справжні беруться з вихідників залежності.
    fn api_hint(&self, log: &str, source: &str) -> Option<String> {
        let manifest = fs::read_to_string(resolve(&self.root, "Cargo.toml").ok()?).ok()?;
        let deps = flow::dependencies(&manifest);
        let crates: Vec<String> = deps.iter().map(|d| d.code.clone()).collect();
        let mut hint = docs::error_hints(&self.root, log, &crates)
            .inspect_err(|error| say!("увага, підказку з вихідників не додано: {error:#}"))
            .ok()
            .flatten()
            .unwrap_or_default();
        let closed = hint.contains(docs::NOT_CONSTRUCTIBLE);
        let call = arity_error(log);
        if closed || call.is_some() {
            for dep in &deps {
                let used: String = source
                    .lines()
                    .filter(|l| l.starts_with(&format!("use {}::", dep.code)))
                    .collect::<Vec<_>>()
                    .join("\n");
                if used.is_empty() {
                    continue;
                }
                let Ok(texts) = api::sources(&self.root, &dep.package) else {
                    continue;
                };
                let names = api::mentioned(&used);
                if closed {
                    for line in api::trait_lines(&texts, &dep.code, &names) {
                        hint.push_str(&format!("{line}\n"));
                    }
                }
                if let Some((method, supplied)) = &call
                    && let Some(other) =
                        api::trait_with_arity(&texts, &dep.code, &names, method, *supplied)
                {
                    hint.push_str(&other);
                }
            }
        }
        (!hint.is_empty()).then_some(hint)
    }

    /// Для впалого тесту: його код і нагадування, що хибним може бути очікування.
    fn assert_hint(&self, log: &str) -> Option<String> {
        let (file, line) = panic_location(log)?;
        let source = fs::read_to_string(resolve(&self.root, &file).ok()?).ok()?;
        let code = function_around(&source, line)?;
        // Помилка ОС: очікуване значення ні до чого, бо тест не відкрив свій файл.
        let blind = !log.contains("left:") && code.contains("assert!(");
        let advice = if log.contains("Os { code:") {
            "Тест залежить від шляху, якого на цій ОС немає або який не є файлом. Створи файл у самому тесті (своя назва в кожному):\nlet p = std::env::temp_dir().join(\"a.txt\"); std::fs::write(&p, \"a b\").unwrap();"
        } else if blind {
            "Не видно, що повернув код. Додай значення в повідомлення: assert!(умова, \"{result:?}\"), де result це перевірене значення."
        } else {
            "left це те, що повернув код. Перевір, де помилка: у функції чи в очікуваному значенні тесту."
        };
        Some(format!(
            "\n\nТест у {file}, рядок {line}:\n{code}\n{advice} Виправ через replace_in_file."
        ))
    }

    /// Для функції, яку кличуть лише тести: її код і рядок, де виклик був би доречним.
    /// Саме лише попередження компілятора модель виправити не може.
    fn unused_hint(&self, log: &str) -> Option<String> {
        let (name, file, line) = unused_function(log)?;
        let source = fs::read_to_string(resolve(&self.root, &file).ok()?).ok()?;
        let code = function_around(&source, line)?;
        let call = match similar_line(&source, &code) {
            Some(line) => format!("замість коду, що робить те саме, у рядку `{line}`"),
            None => "з main".to_owned(),
        };
        Some(format!(
            "ЯК ВИПРАВИТИ: функцію `{name}` у {file} не викликає робочий код (тести не рахуються):\n{code}\nОдне з двох через replace_in_file: виклич `{name}` {call}; або видали цю функцію, а потім її тест."
        ))
    }

    /// Модель переписує правильну функцію під хибне очікування, доки не вичерпає кроки, а
    /// розбиття кроку переносить ту саму помилку далі. Розсудити тут може лише людина.
    fn watch_asserts(&mut self, passed: bool, log: &str) {
        if passed {
            self.failing.clear();
            return;
        }
        let mut sources = Vec::new();
        rust_sources(&self.root.join("src"), &mut sources);
        let code = sources.concat();
        for key in failed_asserts(log) {
            let versions = self.failing.entry(key.clone()).or_default();
            versions.insert(code.clone());
            if versions.len() >= MAX_SAME_ASSERT {
                let (test, left, right) = key;
                self.doubtful = Some(format!(
                    "тест {test} на {MAX_SAME_ASSERT} різних версіях коду отримав {left} замість {right}. Перевір очікуване значення: якщо воно хибне, виправ його в «## Кроки» AGENT.md і в самому тесті, потім запусти task знову"
                ));
            }
        }
    }

    fn build(&mut self, args: &[&str]) -> Result<String> {
        // Після скасування про запуск уже не питаємо.
        crate::cancel::check()?;
        // Збірка й тести виконують код проєкту та залежностей.
        ensure!(
            (self.confirm)(&format!("Запустити cargo {}?", args[0])),
            "користувач відхилив запуск"
        );
        let mut out = tools::cargo(&self.root, args, TIMEOUT)?;
        // Модель цього виправити не може: досить зачекати й зібрати ще раз.
        if !out.success && locked_output(&out.log) {
            std::thread::sleep(LOCK_PAUSE);
            out = tools::cargo(&self.root, args, TIMEOUT)?;
        }
        out.log = strip_noise(&out.log);
        let mut warned = false;
        // `cargo test` не показує, що код невикористаний у звичайній збірці.
        if out.success && args[0] == "test" {
            let check = tools::cargo(&self.root, &["check", "--color=never"], TIMEOUT)?;
            let mut check_log = strip_noise(&check.log);
            if self.helper {
                check_log = without_unused(&check_log);
            }
            warned = has_warnings(&check_log);
            out.success = check.success;
            if warned || !check.success {
                out.log.push_str("\ncargo check:\n");
                out.log.push_str(&check_log);
            }
        }
        if args[0] == "test" {
            self.tests_passed = passed_tests(&out.log);
            self.watch_asserts(out.success, &out.log);
        }
        // По одній помилці: наступні часто є наслідком першої, а контекст малий.
        let errors = if out.success {
            Vec::new()
        } else {
            compile_errors(&out.log)
        };
        let mut report = match errors.split_first() {
            Some((first, [])) => first.clone(),
            Some((first, rest)) => format!(
                "{first}\nЩе помилок: {}. Вони будуть показані після цієї.",
                rest.len()
            ),
            None => tools::filter_log(&out.log, 60),
        };
        // Без `#[test]` cargo каже «ok», і модель звітує про тести, яких немає.
        let untested = args[0] == "test" && out.success && passed_tests(&out.log) == 0;
        self.flow
            .on_build(args[0] == "test", out.success, warned || untested);
        if let Some(first) = errors.first() {
            self.flow.on_error(first.lines().next().unwrap_or_default());
        }
        if !out.success && report.is_empty() {
            let lines: Vec<&str> = out.log.lines().collect();
            report = lines[lines.len().saturating_sub(20)..].join("\n");
        }
        if untested {
            report.push_str(
                "\nНЕМАЄ ЖОДНОГО ТЕСТУ: додай #[cfg(test)] mod tests з функціями #[test]. assert у main не є тестом.",
            );
        }
        let status = match (out.success, warned) {
            (false, _) => "ПОМИЛКА",
            (true, true) => "Є ПОПЕРЕДЖЕННЯ, виправ їх і повтори test",
            (true, false) if untested => "НЕ ГОТОВО",
            (true, false) => "OK",
        };
        // Перед логом: кінець довгого результату обрізається.
        let first = errors.first().map_or(out.log.as_str(), String::as_str);
        let source = error_file(first)
            .and_then(|path| resolve(&self.root, &path).ok())
            .and_then(|file| fs::read_to_string(file).ok())
            .unwrap_or_default();
        if !out.success
            && let Some(hint) = self.api_hint(first, &source)
        {
            if hint.contains(api::OTHER_TRAIT) {
                report = without_removal(&report);
            }
            report = format!("{hint}\n{report}");
        }
        if !out.success
            && let Some(hint) = self.assert_hint(&out.log)
        {
            report.push_str(&hint);
            self.flow.force_edit();
        }
        // Без тестів треба дописати модуль, тож обмежувати крок точковою правкою не можна.
        if warned
            && !untested
            && out.success
            && let Some(hint) = self.unused_hint(&out.log)
        {
            // Перед логом: кінець довгого результату обрізається.
            report = format!("{hint}\n{report}");
            self.flow.force_edit();
        }
        // Чистий `test` ще не означає `done`: модель має знати, чого бракує.
        if args[0] == "test"
            && self.flow.allow_done().is_ok()
            && let Some(problem) = self.untested()
        {
            report = format!("{problem}\n{report}");
        }
        Ok(clip(
            &format!("cargo {}: {status}\n{report}", args[0]),
            MAX_RESULT_CHARS,
        ))
    }
}

/// Окремі помилки компілятора. Спершу синтаксичні (без коду), потім нерозв'язані
/// назви, потім решта: у такому порядку вони зазвичай тягнуть одна одну.
fn compile_errors(log: &str) -> Vec<String> {
    const SUMMARY: [&str; 4] = [
        "error: could not compile",
        "error: aborting",
        "error: test failed",
        "error: process didn't",
    ];
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut open = false;
    for line in log.lines() {
        let head = line.starts_with("error") || line.starts_with("warning");
        if head {
            let error = (line.starts_with("error[") || line.starts_with("error:"))
                && !SUMMARY.iter().any(|s| line.starts_with(s));
            open = error;
            if error {
                blocks.push(vec![line]);
            }
        } else if line.trim().is_empty() {
            open = false;
        } else if open && let Some(block) = blocks.last_mut() {
            block.push(line);
        }
    }
    let mut errors: Vec<String> = Vec::new();
    for block in blocks {
        let text = block.join("\n");
        // `cargo test` збирає ціль двічі й повторює ті самі помилки.
        if !errors.contains(&text) {
            errors.push(text);
        }
    }
    errors.sort_by_key(|e| {
        if e.starts_with("error:") {
            0
        } else if ["E0432", "E0433", "E0412", "E0405"]
            .iter()
            .any(|code| e[..e.len().min(12)].contains(code))
        {
            1
        } else {
            2
        }
    });
    errors
}

/// Метод і кількість переданих аргументів з помилки E0061.
fn arity_error(log: &str) -> Option<(String, usize)> {
    let head = log
        .lines()
        .find(|l| l.starts_with("error[E0061]: this method"))?;
    let supplied = head.split_once(" but ")?.1.split_whitespace().next()?;
    let (_, note) = log.split_once("method defined here")?;
    let (_, signature) = note.split_once("fn ")?;
    let method = signature.split(['(', '<']).next()?;
    Some((method.to_owned(), supplied.parse().ok()?))
}

/// Без поради компілятора прибрати аргумент: вона веде від потрібного трейту.
fn without_removal(report: &str) -> String {
    let mut skip = false;
    report
        .lines()
        .filter(|line| {
            if line.starts_with("help: remove") {
                skip = true;
            } else if line.starts_with("Ще помилок") {
                skip = false;
            }
            !skip
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Файл проєкту з першого рядка `--> src\lib.rs:1:5`.
fn error_file(report: &str) -> Option<String> {
    let at = report
        .lines()
        .find_map(|l| l.trim_start().strip_prefix("--> "))?;
    Some(at.split(':').next()?.replace('\\', "/"))
}

/// Один рядок про проблему для списку «вже було».
fn note(report: &str) -> String {
    let line = report
        .lines()
        .find(|l| l.starts_with("error") || l.starts_with("warning"))
        .unwrap_or("тест не пройшов");
    format!("- {line}")
}

/// Файл і номер рядка з `panicked at src\main.rs:30:9:`.
fn panic_location(log: &str) -> Option<(String, usize)> {
    let at = log.lines().find_map(|l| l.split_once("panicked at "))?.1;
    let mut parts = at.split(':');
    let file = parts.next()?.replace('\\', "/");
    Some((file, parts.next()?.parse().ok()?))
}

/// Впалі `assert_eq!`: назва тесту, `left` і `right`.
fn failed_asserts(log: &str) -> Vec<(String, String, String)> {
    let mut found = Vec::new();
    let (mut test, mut left) = (None, None);
    for line in log.lines() {
        if let Some(rest) = line.strip_prefix("thread '") {
            test = rest.split_once('\'').map(|(name, _)| name);
            left = None;
        } else if let Some(value) = line.trim_start().strip_prefix("left: ") {
            left = Some(value);
        } else if let Some(right) = line.trim_start().strip_prefix("right: ")
            && let (Some(name), Some(value)) = (test, left.take())
        {
            found.push((name.to_owned(), value.to_owned(), right.to_owned()));
        }
    }
    found
}

/// Назва, файл і рядок із першого `warning: function `x` is never used`.
fn unused_function(log: &str) -> Option<(String, String, usize)> {
    let mut lines = log.lines();
    let head = lines
        .by_ref()
        .find(|l| l.starts_with("warning: function") && l.ends_with("never used"))?;
    let name = head.split('`').nth(1)?.to_owned();
    let at = lines.next()?.trim_start().strip_prefix("--> ")?;
    let mut parts = at.split(':');
    let file = parts.next()?.replace('\\', "/");
    Some((name, file, parts.next()?.parse().ok()?))
}

/// Вільні функції, які викликає код: `a(x)`, але не `x.a()` чи `T::a()`.
fn calls(code: &str) -> Vec<&str> {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    code.match_indices('(')
        .filter_map(|(at, _)| {
            let head = &code[..at];
            let start = head.trim_end_matches(ident).len();
            let (before, name) = head.split_at(start);
            let free = name.starts_with(|c: char| c.is_ascii_lowercase())
                && !before.ends_with(['.', ':'])
                && !before.ends_with("fn ");
            free.then_some(name)
        })
        .collect()
}

/// Рядок робочого коду поза `function`, що кличе те саме, що й вона.
fn similar_line<'a>(source: &'a str, function: &str) -> Option<&'a str> {
    let wanted = calls(function);
    let product = source.split("#[cfg(test)]").next()?;
    let outside = product.replace("\r\n", "\n");
    let outside = outside.replacen(function, "", 1);
    let found = outside
        .lines()
        .find(|line| calls(line).iter().any(|c| wanted.contains(c)))?;
    product.lines().find(|l| *l == found).map(str::trim)
}

/// Рядок файла `path`, до якого веде звіт: `--> файл:рядок`, паніка тесту чи невикористана функція.
fn report_line(report: &str, path: &str) -> Option<usize> {
    let arrow = report
        .lines()
        .find_map(|l| l.trim_start().strip_prefix("--> "))
        .and_then(|at| {
            let mut parts = at.split(':');
            let file = parts.next()?.replace('\\', "/");
            Some((file, parts.next()?.parse().ok()?))
        });
    let unused = unused_function(report).map(|(_, file, line)| (file, line));
    [arrow, panic_location(report), unused]
        .into_iter()
        .flatten()
        .find(|(file, _)| flow::key(file) == flow::key(path))
        .map(|(_, line)| line)
}

/// Рядок `line` (від 1) із сусідніми: коли він поза функцією (наприклад, `use`).
fn lines_around(source: &str, line: usize) -> Option<String> {
    let lines: Vec<&str> = source.lines().collect();
    let at = line.checked_sub(1).filter(|&i| i < lines.len())?;
    Some(lines[at.saturating_sub(1)..=(at + 1).min(lines.len() - 1)].join("\n"))
}

/// Функція, в якій рядок `line` (від 1), дослівно: з неї модель копіює `old`.
fn function_around(source: &str, line: usize) -> Option<String> {
    let lines: Vec<&str> = source.lines().collect();
    let at = line.checked_sub(1).filter(|&i| i < lines.len())?;
    let start = (0..=at).rev().find(|&i| {
        let line = lines[i].trim_start();
        line.strip_prefix("pub ").unwrap_or(line).starts_with("fn ")
    })?;
    if lines[start].trim_end().ends_with('}') {
        return Some(lines[start].to_owned());
    }
    let indent = lines[start].len() - lines[start].trim_start().len();
    let closing = format!("{}}}", " ".repeat(indent));
    let end = (at..lines.len()).find(|&i| lines[i] == closing)?;
    Some(lines[start..=end.min(start + 20)].join("\n"))
}

/// Граматика кроку: лише точкова правка після `force_edit`, без `docs` після повторів,
/// без `read`, доки файл не змінено після повторного читання, без `done`, доки він заборонений.
fn grammar(
    docs_blocked: bool,
    edit_only: bool,
    can_done: bool,
    no_replace: bool,
    no_read: bool,
    must_write: bool,
) -> String {
    let rules = if edit_only {
        GRAMMAR
            .lines()
            .map(|l| {
                if l.starts_with("call ::=") {
                    "call ::= replace"
                } else {
                    l
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    } else if docs_blocked {
        GRAMMAR.replace(" docs |", "")
    } else {
        GRAMMAR.to_owned()
    };
    let rules = if no_replace && !edit_only {
        rules.replace(" replace |", "")
    } else {
        rules
    };
    let rules = if no_read || must_write {
        rules.replace("call ::= read |", "call ::=")
    } else {
        rules
    };
    // Після невдалого запуску лише правка: `check` і `test` нічого не змінять.
    let rules = if must_write {
        rules.replace(" | check | test", "")
    } else {
        rules
    };
    if can_done {
        rules
    } else {
        rules.replace(" | done", "")
    }
}

/// Додає до завдання приклади крейтів, названих у ньому: інакше модель спершу
/// пише вигаданий API, а потім копіює власну помилку з історії.
fn with_examples(session: &mut Session, task: &str, pick: &mut Pick) -> String {
    let manifest = fs::read_to_string(session.root.join("Cargo.toml")).unwrap_or_default();
    let mut full = task.to_owned();
    for dep in flow::dependencies(&manifest) {
        let named = task
            .split(|c: char| !(c.is_ascii_alphanumeric() || "-_".contains(c)))
            .any(|word| word == dep.package || word == dep.code);
        if !named {
            continue;
        }
        match crate_api(&session.root, &dep, task, pick) {
            Ok(Some(block)) => {
                say!("{block}");
                session.flow.on_docs(&dep.package);
                full = format!("{full}\n\n{block}");
                continue;
            }
            Ok(None) => {}
            Err(error) => say!("увага, API {} не додано: {error:#}", dep.package),
        }
        match docs::task_example(&session.root, &dep.package, task) {
            Ok(Some(example)) => {
                say!("{example}");
                session.flow.on_docs(&dep.package);
                full = format!("{full}\n\n{example}");
            }
            // Інакше модель напише код, отримає відмову без `docs` і згенерує його вдруге.
            Ok(None) => {
                full = format!(
                    "{full}\n\nКрейт {}: перед кодом з ним виклич docs.",
                    dep.package
                );
            }
            Err(error) => say!("увага, приклад {} не додано: {error:#}", dep.package),
        }
    }
    full
}

/// Скільки назв типів показати моделі, коли завдання жодної не називає.
const MAX_CHOICES: usize = 120;
const PICK_SYSTEM: &str = "You pick Rust types needed for a task. Reply with a JSON array of up to 3 names from TYPES, most important first.";

/// Граматика вибору: лише наявні назви, тож вигадати тип неможливо.
fn pick_grammar(names: &[String]) -> String {
    let choices: Vec<String> = names.iter().map(|n| format!(r#""\"{n}\"""#)).collect();
    format!(
        "root ::= \"[\" name (\",\" name){{0,2}} \"]\"\nname ::= {}\n",
        choices.join(" | ")
    )
}

/// Модель обирає типи, коли завдання їх не називає.
type Pick<'a> = dyn FnMut(&str, &[String]) -> Result<Vec<String>> + 'a;

/// Картки API названих чи обраних типів і приклад із доків на перший із них.
/// `None`: у крейті немає придатних типів (наприклад, лише функції).
fn crate_api(root: &Path, dep: &flow::Dep, task: &str, pick: &mut Pick) -> Result<Option<String>> {
    let sources = api::sources(root, &dep.package)?;
    let mut types: Vec<String> = api::mentioned(task)
        .into_iter()
        .map(str::to_owned)
        .collect();
    let cards_for = |types: &[String]| {
        let types: Vec<&str> = types.iter().map(String::as_str).collect();
        api::cards(&sources, &dep.code, &types)
    };
    let mut cards = cards_for(&types);
    if let Some(text) = cards.as_mut() {
        api::pin_signatures(text, &sources, task);
    }
    if cards.is_none() {
        let mut names = api::type_names(&sources);
        names.truncate(MAX_CHOICES);
        if names.is_empty() {
            return Ok(None);
        }
        types = pick(task, &names)?;
        cards = cards_for(&types);
        if let Some(text) = cards.as_mut() {
            api::pin_signatures(text, &sources, task);
        }
    }
    let Some(cards) = cards else {
        return Ok(None);
    };
    let mut block = format!(
        "API {} (з вихідників, нічого не вигадуй):\n{cards}",
        dep.package
    );
    // Слова завдання з великої літери (пункти меню тощо) не є типами крейта.
    let known = api::type_names(&sources);
    let types: Vec<&str> = types
        .iter()
        .map(String::as_str)
        .filter(|t| known.iter().any(|k| k == docs::search_term(t)))
        .collect();
    if let Some(code) = docs::type_example(root, &dep.package, &types)? {
        block.push_str(&format!("Приклад з доків:\n```rust\n{code}\n```"));
    }
    Ok(Some(block))
}

/// Щоб модель не читала файл, якого ще немає: крок на CPU коштує хвилини.
fn project_files(root: &Path) -> String {
    let mut names: Vec<String> = fs::read_dir(root.join("src"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| {
            let slash = if e.path().is_dir() { "/" } else { "" };
            format!("src/{}{slash}", e.file_name().to_string_lossy())
        })
        .collect();
    names.sort();
    format!(
        "Файли на початку: {}. Інших немає: новий файл створюй одразу через write_file.",
        names.join(", ")
    )
}

/// Модель має знати, як програму запустять: інакше вона вгадує формат аргументів.
fn with_run_args(task: String, run_args: &[String]) -> String {
    if run_args.is_empty() {
        return task;
    }
    format!(
        "{task}\n\nПісля done програму запустять так: cargo run -- {}. Вона має працювати саме з такими аргументами командного рядка.",
        run_args.join(" ")
    )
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

/// Без розділу «## Кроки» завдання виконується цілим. З ним кроки йдуть по черзі,
/// кожен з чистою історією й готовий лише після власної зміни та чистого `test`.
pub fn run(
    engine: &dyn Model,
    cfg: &Config,
    root: &Path,
    task: &str,
    confirm: &mut dyn FnMut(&str) -> bool,
    run_args: &[String],
) -> Result<String> {
    let (header, steps) = split_steps(task);
    let env = Env {
        engine,
        cfg,
        root,
        run_args,
    };
    let mut totals = Totals::default();
    if steps.is_empty() {
        let summary = run_part(&env, task, confirm, false, &mut totals)?;
        let checked = verify_samples(root, task, confirm, run_args, &summary);
        return Ok(format!("{summary}{checked}"));
    }
    let total = steps.len();
    let mut last = "усі кроки вже позначені [x]".to_owned();
    for (index, (ready, step)) in steps.iter().enumerate() {
        if *ready {
            continue;
        }
        let number = index + 1;
        say!("\n=== крок завдання {number}/{total}: {step} ===");
        let part = step_task(&header, &steps, index);
        // Запуск програми пропонується лише після останнього кроку.
        let mut answer = |question: &str| {
            (number == total || !question.contains("cargo run")) && confirm(question)
        };
        let done = match run_part(&env, &part, &mut answer, true, &mut totals) {
            Ok(summary) => Ok(summary),
            Err(error) => match error.downcast_ref::<Stalled>() {
                Some(stall) => recover(
                    &env,
                    (&header, &steps, index),
                    stall,
                    &mut answer,
                    &mut totals,
                ),
                None => Err(error),
            },
        };
        last = done.with_context(|| {
            format!("крок {number} з {total} не виконано; готові познач [x] у «## Кроки»")
        })?;
        say!("=== крок завдання {number}/{total} готовий ===");
    }
    let checked = verify_samples(root, task, confirm, run_args, &last);
    Ok(format!("{last}{checked}"))
}

/// Приклади людини (`samples`): програма запускається з кожним входом (після згоди, `--yes` її
/// не дає), у виводі шукаються очікувані слова. Лише повідомлення в звіті, не відмова:
/// слова виводу модель обирає сама.
/// Якщо `--run` дорівнює входу прикладу, звіт уже містить вивід цього запуску: вдруге не питаємо.
fn verify_samples(
    root: &Path,
    task: &str,
    confirm: &mut dyn FnMut(&str) -> bool,
    run_args: &[String],
    report: &str,
) -> String {
    let given = samples::parse(task);
    if given.is_empty() {
        return String::new();
    }
    let mut session = Session::new(root.to_owned(), confirm);
    let mut lines = Vec::new();
    for sample in &given {
        let same_run = run_args == std::slice::from_ref(&sample.input);
        let text = match report.rfind("запуск `") {
            Some(at) if same_run => report[at..].to_owned(),
            _ => session.run_program(std::slice::from_ref(&sample.input)).1,
        };
        let first = text.lines().next().unwrap_or_default();
        // Перший рядок це заголовок із входом, його слова не рахуються.
        let output = text.split_once('\n').map_or("", |(_, rest)| rest);
        let verdict = if !first.starts_with("запуск `") || first.contains("не вдався")
        {
            format!("не перевірено ({first})")
        } else {
            match samples::missing(sample, output) {
                None => "збіглось".to_owned(),
                Some(word) => format!("у виводі немає «{word}»"),
            }
        };
        lines.push(format!("  «{}»: {verdict}", sample.input));
    }
    format!("\n\nПРИКЛАДИ:\n{}", lines.join("\n"))
}

/// Завдання без розділу кроків і самі кроки: `1. ...` або `- ...`, `[x]` означає готовий.
/// Підзадачі й критерії плану описують усе разом, тож поруч із кроками заважають.
pub(crate) fn split_steps(task: &str) -> (String, Vec<(bool, String)>) {
    let (mut header, mut steps) = (Vec::new(), Vec::<(bool, String)>::new());
    let mut section = "";
    for line in task.lines() {
        if line.starts_with("## ") {
            section = line.trim();
        }
        if section != "## Кроки" {
            header.push(line);
            continue;
        }
        let text = line.trim();
        let item = text.strip_prefix("- ").or_else(|| {
            let (number, rest) = text.split_once(". ")?;
            number.parse::<usize>().ok().map(|_| rest)
        });
        if let Some(item) = item {
            let ready = item.strip_prefix("[x]");
            let body = ready.or_else(|| item.strip_prefix("[ ]")).unwrap_or(item);
            steps.push((ready.is_some(), body.trim().to_owned()));
        } else if !text.is_empty()
            && !text.starts_with("## ")
            && let Some(step) = steps.last_mut()
        {
            step.1.push(' ');
            step.1.push_str(text);
        }
    }
    if !steps.is_empty() {
        let mut skip = false;
        header.retain(|line| {
            if line.starts_with("## ") {
                skip = matches!(line.trim(), "## Підзадачі" | "## Критерії готовності");
            }
            !skip
        });
    }
    (header.join("\n").trim().to_owned(), steps)
}

/// Завдання для одного кроку: загальний контекст, уже зроблене та лише поточна мета.
/// Крок завис: модель не просувається, але проєкт цілий. Відрізняється від решти помилок тим,
/// що після нього є що спробувати: розбити крок на менші (`recover`).
#[derive(Debug)]
pub struct Stalled {
    pub reason: String,
    /// Останній результат інструмента: що саме не виходило.
    pub last: String,
}

impl std::fmt::Display for Stalled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.reason)
    }
}

impl std::error::Error for Stalled {}

const SPLIT_GRAMMAR: &str = include_str!("split.gbnf");
const MAX_CODE_IN_SPLIT: usize = 2500;

const SPLIT_SYSTEM: &str = r#"You are a Rust engineer. A coding step got stuck: the small model could not finish it. Split it into 2-3 smaller steps done one after another on the CURRENT code. Reply with ONE JSON object, text values short and in Ukrainian:
{"steps":[{"goal":"...","test":"..."}]}
The FIRST step is the smallest part that kept failing, written as a separate helper function; its goal gives the signature (prefer std types in the signature) and its test builds its own input and checks the exact result. Each next step builds on the previous ones; the LAST step connects the helpers so the original step is done. Keep code that already works. No step for main, tests as a separate step, or dependencies."#;

/// Підкроки з відповіді моделі: `goal Тест: test`.
fn parse_split(raw: &str) -> Result<Vec<String>> {
    #[derive(Deserialize)]
    struct Split {
        steps: Vec<PlanStep>,
    }
    let split: Split = serde_json::from_str(raw.trim()).context("розбиття кроку неповне")?;
    ensure!(
        !split.steps.is_empty()
            && split
                .steps
                .iter()
                .all(|s| !s.goal.trim().is_empty() && !s.test.trim().is_empty()),
        "розбиття кроку порожнє"
    );
    Ok(split
        .steps
        .iter()
        .map(|s| {
            format!(
                "{} Тест: {}",
                s.goal.split_whitespace().collect::<Vec<_>>().join(" "),
                s.test.split_whitespace().collect::<Vec<_>>().join(" ")
            )
        })
        .collect())
}

/// Для звіту за все завдання: кожен крок плану має свою `Session`.
#[derive(Default)]
struct Totals {
    calls: usize,
    changed: BTreeSet<String>,
}

/// Спільне для кроків одного завдання.
#[derive(Clone, Copy)]
struct Env<'a> {
    engine: &'a dyn Model,
    cfg: &'a Config,
    root: &'a Path,
    run_args: &'a [String],
}

/// Назви функцій `#[test]` у коді.
fn test_names(code: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut lines = code.lines().map(str::trim);
    while let Some(line) = lines.next() {
        if line == "#[test]"
            && let Some(name) = lines
                .by_ref()
                .find(|l| !l.is_empty() && !l.starts_with("#["))
                .and_then(|l| l.strip_prefix("fn "))
                .and_then(|l| l.split('(').next())
        {
            names.push(name.trim().to_owned());
        }
    }
    names
}

/// Крок завис: модель сама ділить його на менші за поточним кодом і останньою помилкою,
/// далі підкроки йдуть по черзі як звичайні кроки. Один рівень, без рекурсії.
fn recover(
    env: &Env,
    (header, steps, index): (&str, &[(bool, String)], usize),
    stall: &Stalled,
    confirm: &mut dyn FnMut(&str) -> bool,
    totals: &mut Totals,
) -> Result<String> {
    let Env {
        engine, cfg, root, ..
    } = *env;
    let code = fs::read_to_string(root.join("src/main.rs")).unwrap_or_default();
    let user = format!(
        "STEP:\n{}\n\nCODE NOW:\n```rust\n{}\n```\nLAST ERROR:\n{}",
        steps[index].1,
        clip(code.trim_end(), MAX_CODE_IN_SPLIT),
        stall.last
    );
    say!("\nкрок завис ({}): ділю його на менші", stall.reason);
    let mut raw = Vec::new();
    engine
        .chat(cfg)?
        .generate(cfg, SPLIT_SYSTEM, &user, Some(SPLIT_GRAMMAR), &mut raw)?;
    let parts = parse_split(&String::from_utf8_lossy(&raw))?;
    let mut all: Vec<(bool, String)> = steps[..index].to_vec();
    all.extend(parts.iter().map(|p| (false, p.clone())));
    all.extend_from_slice(&steps[index + 1..]);
    let mut last = String::new();
    // Тести завислого кроку вже були в коді. Підкрок закривається лише чистим `test`, тож
    // якщо вони всі на місці, крок виконано, а решта підкроків лише зламала б робочий код.
    let before = test_names(&code);
    for (k, part) in parts.iter().enumerate() {
        say!("\n--- підкрок {}/{}: {part} ---", k + 1, parts.len());
        let task = step_task(header, &all, index + k);
        last = run_part(env, &task, confirm, true, totals)
            .with_context(|| format!("підкрок {} з {} не виконано", k + 1, parts.len()))?;
        let now = fs::read_to_string(root.join("src/main.rs")).unwrap_or_default();
        if k + 1 < parts.len()
            && !before.is_empty()
            && before.iter().all(|n| now.contains(&format!("fn {n}(")))
        {
            say!("тести завислого кроку тепер проходять: решту підкроків пропущено");
            break;
        }
    }
    Ok(last)
}

/// Невдалий виклик не повертається в історію дослівно: модель копіює з неї хибний текст
/// (обірваний JSON з `ratui::` породив п'ять однакових помилок поспіль).
fn forget_failed(shown: String, result: &str) -> String {
    if result.starts_with("ПОМИЛКА: JSON неповний") {
        "(відповідь обірвалась і відкинута)".to_owned()
    } else if result.starts_with("ПОМИЛКА: old не знайдено") {
        "replace_in_file (аргументи не показано: old не збігся з файлом)".to_owned()
    } else {
        shown
    }
}

fn step_task(header: &str, steps: &[(bool, String)], index: usize) -> String {
    let before: String = steps[..index]
        .iter()
        .map(|(_, step)| format!("- {step}\n"))
        .collect();
    let before = if before.is_empty() {
        before
    } else {
        format!("Уже зроблено (не ламай, ці тести мають проходити):\n{before}\n")
    };
    let last = index + 1 == steps.len();
    // Бачачи все завдання, модель пише всю програму вже на першому кроці.
    let header = if last {
        header.to_owned()
    } else {
        without_goal(header)
    };
    let finish = if last {
        "Крок готовий, коли код і тест на нього проходять cargo test без попереджень; тоді done."
    } else {
        HELPER_STEP
    };
    format!(
        "{header}\n\n{before}ЗАРАЗ виконай ЛИШЕ цей крок, решту не випереджай:\n{}\n{finish}",
        steps[index].1
    )
}

/// Заголовок без опису кінцевої мети: розділів «Завдання» та «Файли».
fn without_goal(header: &str) -> String {
    let mut skip = false;
    let lines: Vec<&str> = header
        .lines()
        .filter(|line| {
            if line.starts_with("## ") {
                skip = matches!(line.trim(), "## Завдання" | "## Файли");
            }
            !skip
        })
        .collect();
    lines.join("\n").trim().to_owned()
}

fn run_part(
    env: &Env,
    task: &str,
    confirm: &mut dyn FnMut(&str) -> bool,
    require_change: bool,
    totals: &mut Totals,
) -> Result<String> {
    let Env {
        engine,
        cfg,
        root,
        run_args,
    } = *env;
    ensure!(
        root.join("Cargo.toml").is_file(),
        "{} не є проєктом cargo",
        root.display()
    );
    // Без назви ОС модель пише в тестах `/dev/null` і на Windows.
    let system = format!(
        "{SYSTEM}\n\nФАКТИ:\n{}OS: {}",
        tools::toolchain_facts()?,
        std::env::consts::OS
    );
    let mut session = Session::new(root.to_owned(), confirm);
    session.require_change = require_change;
    session.helper = task.ends_with(HELPER_STEP);
    let mut context = engine.chat(cfg)?;
    let mut history = Vec::new();
    let mut tried: Vec<String> = Vec::new();
    let full_task = with_examples(&mut session, task, &mut |task, names| {
        let user = format!("{task}\n\nTYPES: {}", names.join(", "));
        let mut raw = Vec::new();
        context.generate(
            cfg,
            PICK_SYSTEM,
            &user,
            Some(&pick_grammar(names)),
            &mut raw,
        )?;
        let chosen: Vec<String> = serde_json::from_slice(&raw).context("модель не обрала типи")?;
        say!("обрано типи: {}", chosen.join(", "));
        Ok(chosen)
    });
    let full_task = with_run_args(full_task, run_args);
    let full_task = format!("{full_task}\n\n{}", project_files(root));
    // Існуючий `src/main.rs` код читає сам: цей крок у моделі коштує хвилину й нічого не вирішує.
    if root.join("src/main.rs").is_file() {
        let first = Call::ReadFile {
            path: "src/main.rs".into(),
        };
        if let Ok(text) = session.execute(&first) {
            say!("\nsrc/main.rs прочитано автоматично");
            history.push(format!(
                "ТИ: {{\"tool\":\"read_file\",\"args\":{{\"path\":\"src/main.rs\"}}}}\nРЕЗУЛЬТАТ:\n{text}"
            ));
        }
    }
    // Та сама форма, що в `fit_history`: кеш тримає завдання, коли історію замінено.
    context.pin(&format!("ЗАВДАННЯ: {full_task}"));
    let mut last_report = String::new();
    for step in 1..=MAX_STEPS {
        let limit = cfg.n_ctx as usize - cfg.max_tokens;
        let user = fit_history(&full_task, &history, |user| {
            engine.count_tokens(&system, user) <= limit
        })
        .context("крок не вміщується в контекст: збільш n_ctx")?;

        say!(
            "\n--- крок {step}/{MAX_STEPS}: {} ---",
            session.flow.phase().label()
        );
        let edit_only = session.flow.take_edit_only();
        let can_done = session.allow_done().is_ok();
        let rules = grammar(
            session.flow.docs_blocked(),
            edit_only,
            can_done,
            session.flow.replace_blocked(),
            session.flow.read_blocked(),
            session.flow.must_write(),
        );
        let mut raw = Vec::new();
        // Відповідь видно вже під час генерації й цілком (без `[обрізано]`).
        let stats = {
            let mut screen = console::Writer::default();
            let mut out = crate::plan::Tee(&mut raw, &mut screen);
            context.generate(cfg, &system, &user, Some(&rules), &mut out)?
        };
        let raw = String::from_utf8_lossy(&raw).trim().to_owned();
        say!("[{stats}]");
        totals.calls += 1;

        let mut written = None;
        let (shown, result) = match serde_json::from_str::<Call>(&raw) {
            Ok(call) => {
                session.flow.on_complete();
                if let Call::WriteFile { path, .. } | Call::ReplaceInFile { path, .. } = &call {
                    written = Some(path.clone());
                }
                let result = session.execute(&call);
                let result = session.follow_up(&call, result);
                // Скасований `cargo` не повинен стати звичайним результатом для моделі.
                crate::cancel::check()?;
                if let (Call::Done { .. }, Ok(summary)) = (&call, &result) {
                    let (failed, run) = session.run_program(run_args);
                    crate::cancel::check()?;
                    if !failed {
                        session.changed.extend(totals.changed.iter().cloned());
                        return Ok(session.finish(summary, totals.calls, &run));
                    }
                    // Завдання не виконано, хоч тести зелені: `done` лише після успішного запуску.
                    session.flow.on_run_failed();
                    say!("{}", clip(&run, 800));
                    let message = format!(
                        "ПРОГРАМА НЕ ЗАПУСТИЛАСЬ, завдання не виконано.\n{run}\nВиправ код (replace_in_file або write_file) так, щоб програма працювала з цими аргументами; тест оновлюй разом із кодом."
                    );
                    (clip(&raw, 600), Ok(message))
                } else {
                    (clip(&raw, 600), result)
                }
            }
            Err(error) => {
                let can_edit = root.join("src/main.rs").is_file();
                session.flow.on_truncated(can_edit);
                (
                    clip(&raw, 200),
                    Err(anyhow::anyhow!(
                        "JSON неповний (перевищено max_tokens або модель зациклилась): {error}. Не переписуй увесь файл: зміни лише потрібні рядки через replace_in_file"
                    )),
                )
            }
        };
        let result = result.unwrap_or_else(|error| format!("ПОМИЛКА: {error:#}"));
        let shown = forget_failed(shown, &result);
        totals.changed.extend(session.changed.iter().cloned());
        say!("{}", clip(&result, 800));
        // Розбиттю завислого кроку потрібна помилка збірки, а не «файл не змінився».
        if !result.starts_with("ПОМИЛКА") || last_report.is_empty() {
            last_report = clip(&result, 700);
        }
        // Код записано, але збірка не чиста: далі лише ця проблема та поточний файл.
        match written {
            Some(path)
                if result.starts_with("записано") && session.flow.phase() == flow::Phase::Fix =>
            {
                history.clear();
                history.push(session.focus(&path, &tried, &result));
                let problem = note(&result);
                if !tried.contains(&problem) {
                    tried.push(problem);
                }
                if tried.len() > MAX_NOTES {
                    tried.remove(0);
                }
            }
            _ => history.push(format!("ТИ: {shown}\nРЕЗУЛЬТАТ:\n{result}")),
        }
        // Не `Stalled`: розбиття кроку з хибним очікуванням лише повторило б його.
        if let Some(problem) = session.doubtful.take() {
            bail!(problem);
        }
        if session.flow.unchanged >= MAX_UNCHANGED {
            return Err(Stalled {
                reason: format!("модель {MAX_UNCHANGED} рази не змінила файл"),
                last: last_report,
            }
            .into());
        }
        if session.flow.truncated >= MAX_TRUNCATED {
            return Err(Stalled {
                reason: format!("{MAX_TRUNCATED} відповіді поспіль обірвались"),
                last: last_report,
            }
            .into());
        }
        if session.flow.failed_runs >= MAX_FAILED_RUNS {
            bail!(
                "програма {MAX_FAILED_RUNS} рази не запустилась після done: потрібна твоя допомога"
            );
        }
        if session.flow.failed_builds >= MAX_FAILED_BUILDS {
            return Err(Stalled {
                reason: format!("{MAX_FAILED_BUILDS} невдалі збірки поспіль"),
                last: last_report,
            }
            .into());
        }
    }
    Err(Stalled {
        reason: format!("ліміт {MAX_STEPS} кроків вичерпано"),
        last: last_report,
    }
    .into())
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

    fn read_a() -> Call {
        Call::ReadFile {
            path: "src/a.rs".into(),
        }
    }

    #[test]
    fn edit_requires_confirmation() {
        let temp = Temp::new("deny");
        let mut deny = |_: &str| false;
        let mut session = Session::new(temp.0.clone(), &mut deny);
        session.execute(&read_a()).unwrap();
        let error = session.execute(&replace()).unwrap_err();
        assert!(format!("{error}").contains("відхилив"), "{error}");
        let text = fs::read_to_string(temp.0.join("src/a.rs")).unwrap();
        assert_eq!(text, "fn a() {}\n");
    }

    #[test]
    fn change_needs_read_first_and_asks_nothing_before() {
        let temp = Temp::new("unread");
        let mut asked = false;
        let mut allow = |_: &str| {
            asked = true;
            true
        };
        let mut session = Session::new(temp.0.clone(), &mut allow);
        let error = session.execute(&replace()).unwrap_err();
        assert!(format!("{error}").contains("read_file"), "{error}");
        let overwrite = Call::WriteFile {
            path: "src/a.rs".into(),
            content: "x".into(),
        };
        assert!(session.execute(&overwrite).is_err());
        // Новий файл читати не треба.
        let fresh = Call::WriteFile {
            path: "src/new.rs".into(),
            content: "fn n() {}\n".into(),
        };
        session.execute(&fresh).unwrap();
        drop(session);
        assert_eq!(
            fs::read_to_string(temp.0.join("src/a.rs")).unwrap(),
            "fn a() {}\n"
        );
        assert!(asked, "запит користувачу лише для нового файлу");
    }

    #[test]
    fn external_crate_code_needs_docs_first() {
        let temp = Temp::new("docs");
        fs::write(
            temp.0.join("Cargo.toml"),
            "[package]\nname = \"d\"\nversion = \"0.1.0\"\n[dependencies]\nwait-timeout = \"0.2\"\n",
        )
        .unwrap();
        let mut asked = false;
        let mut allow = |_: &str| {
            asked = true;
            true
        };
        let mut session = Session::new(temp.0.clone(), &mut allow);
        let write = |content: &str| Call::WriteFile {
            path: "src/b.rs".into(),
            content: content.into(),
        };
        let code = "use wait_timeout::ChildExt;\n";
        let error = session.execute(&write(code)).unwrap_err();
        assert!(format!("{error}").contains("docs"), "{error}");
        assert!(!temp.0.join("src/b.rs").exists());
        // Код без зовнішніх крейтів не блокується.
        session.execute(&write("use std::fmt;\n")).unwrap();
        session.flow.on_docs("wait-timeout");
        let again = Call::WriteFile {
            path: "src/c.rs".into(),
            content: code.into(),
        };
        session.execute(&again).unwrap();
        drop(session);
        assert!(asked);
    }

    #[test]
    fn done_is_blocked_until_tested() {
        let temp = Temp::new("dirty");
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        session.execute(&read_a()).unwrap();
        session.execute(&replace()).unwrap();
        let done = Call::Done {
            summary: "ok".into(),
        };
        assert!(session.execute(&done).is_err());
    }

    #[test]
    fn copy_instead_of_replacement_is_found() {
        assert_eq!(duplicate_item("use a::B;\nfn x() {}\nfn y() {}\n"), None);
        assert_eq!(
            duplicate_item("use a::B;\nfn x(a: u8) {}\nfn x(b: u8) {}\n").as_deref(),
            Some("fn x")
        );
        assert_eq!(
            duplicate_item("use a::B;\nuse a::B;\n").as_deref(),
            Some("use a::B;")
        );
        assert_eq!(
            duplicate_item("impl T {\n    fn x() {}\n    fn x() {}\n}\n"),
            None
        );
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
        let mut session = Session::new(temp.0.clone(), &mut allow);
        let read = Call::ReadFile {
            path: "src/main.rs".into(),
        };
        session.execute(&read).unwrap();
        session.flow.on_write("src/main.rs");
        let report = session.execute(&Call::Test {}).unwrap();
        assert!(report.contains("ПОПЕРЕДЖЕННЯ") && session.flow.dirty());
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
    fn dropped_main_is_restored_from_the_old_file() {
        let old = "fn a() {}\n\nfn main() {\n    println!(\"{}\", \"{x}\");\n}\n";
        let new = "fn a() {}\n\n#[cfg(test)]\nmod tests {}\n";
        let fixed = keep_main(old, new).unwrap();
        assert!(fixed.starts_with(new.trim_end()));
        assert!(fixed.contains("fn main() {\n    println!"));
        assert_eq!(keep_main(old, old), None);
        assert_eq!(keep_main("fn a() {}\n", new), None);
    }

    #[test]
    fn dropped_template_main_becomes_an_empty_one() {
        let old = "fn main() {\n    println!(\"Hello, world!\");\n}\n";
        let fixed = keep_main(old, "fn a() {}\n").unwrap();
        assert!(fixed.ends_with("fn main() {}\n") && !fixed.contains("Hello"));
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
    fn blocked_docs_leaves_other_tools() {
        let blocked = grammar(true, false, true, false, false, false);
        let call = blocked.lines().find(|l| l.starts_with("call ::=")).unwrap();
        assert_eq!(
            call,
            "call ::= read | write | replace | check | test | done"
        );
        assert!(grammar(false, false, true, false, false, false).contains("| docs |"));
        assert!(grammar(true, true, false, false, false, false).contains("call ::= replace\n"));
        assert!(grammar(false, false, true, false, false, false).contains("| done\n"));
        assert!(!grammar(false, false, false, false, false, false).contains("| done"));
    }

    /// Прогін `wc_cli`: функцію кличуть лише тести, модель 8 кроків не могла це виправити.
    #[test]
    fn function_used_only_by_tests_gets_a_fix_hint() {
        let temp = Temp::new("unused");
        fs::write(
            temp.0.join("Cargo.toml"),
            "[package]\nname = \"u\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[workspace]\n",
        )
        .unwrap();
        let code = "fn split(text: &str) -> Vec<&str> {\n    text.split_whitespace().collect()\n}\n\nfn count(text: &str) -> usize {\n    split(text).len()\n}\n\nfn main() {\n    println!(\"{}\", split(\"a b\").len());\n}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn counts() {\n        assert_eq!(super::count(\"a b\"), 2);\n    }\n}\n";
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        let write = |content: &str| Call::WriteFile {
            path: "src/main.rs".into(),
            content: content.into(),
        };
        let call = write(code);
        let written = session.execute(&call);
        let report = session.follow_up(&call, written).unwrap();
        for part in [
            "ЯК ВИПРАВИТИ",
            "fn count(text: &str)",
            r#"`println!("{}", split("a b").len());`"#,
        ] {
            assert!(report.contains(part), "{part}: {report}");
        }
        assert!(session.flow.take_edit_only());
        // Лише кінцевий перенос рядка це не зміна.
        let same = session.execute(&write(code.trim_end())).unwrap_err();
        assert!(format!("{same}").contains("не змінився"), "{same}");
        let fix = Call::ReplaceInFile {
            path: "src/main.rs".into(),
            old: "split(\"a b\").len()".into(),
            new: "count(\"a b\")".into(),
        };
        let written = session.execute(&fix);
        let report = session.follow_up(&fix, written).unwrap();
        assert!(report.contains("cargo test: OK"), "{report}");
        assert!(session.flow.allow_done().is_ok());
    }

    #[test]
    fn blocked_read_leaves_other_tools() {
        let rules = grammar(false, false, false, false, true, false);
        let call = rules.lines().find(|l| l.starts_with("call ::=")).unwrap();
        assert!(!call.contains("read") && call.contains("write"), "{call}");
        assert!(grammar(false, false, false, false, false, false).contains("call ::= read |"));
    }

    #[test]
    fn repeated_read_is_refused_and_blocks_the_tool() {
        let temp = Temp::new("reread");
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        let first = session.execute(&read_a()).unwrap();
        assert!(first.contains("replace_in_file"), "{first}");
        assert!(!session.flow.read_blocked());
        let error = session.execute(&read_a()).unwrap_err();
        assert!(format!("{error}").contains("не читай"), "{error}");
        assert!(session.flow.read_blocked());
        session.execute(&replace()).unwrap();
        assert!(!session.flow.read_blocked());
        assert!(session.execute(&read_a()).is_ok());
    }

    /// Прогін `wc_cli2`: чотири однакові `replace_in_file` поспіль.
    #[test]
    fn repeated_unchanged_edit_takes_the_tool_away() {
        let temp = Temp::new("loop");
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        session.execute(&read_a()).unwrap();
        session.flow.force_edit();
        let same: Call = serde_json::from_str(
            r#"{"tool":"replace_in_file","args":{"path":"src/a.rs","old":"a()","new":"a()"}}"#,
        )
        .unwrap();
        assert!(session.execute(&same).is_err());
        assert!(!session.flow.take_edit_only() && session.flow.replace_blocked());
        let rules = grammar(false, false, false, true, false, false);
        assert!(rules.contains("| write | docs |"), "{rules}");
        session.execute(&replace()).unwrap();
        assert!(!session.flow.replace_blocked());
        assert_eq!(session.flow.unchanged, 0);
    }

    #[test]
    fn errors_come_one_at_a_time_in_fix_order() {
        let log = "warning: unused\n --> src\\a.rs:1\n\nerror[E0599]: no method\n --> src\\lib.rs:2:3\n  |\n\nerror[E0432]: unresolved import\n --> src\\lib.rs:1:5\n\nerror[E0432]: unresolved import\n --> src\\lib.rs:1:5\n\nerror: could not compile `x`\n";
        let errors = compile_errors(log);
        assert_eq!(errors.len(), 2, "{errors:?}");
        assert!(errors[0].starts_with("error[E0432]"));
        assert_eq!(error_file(&errors[1]), Some("src/lib.rs".into()));
        assert_eq!(note(&errors[0]), "- error[E0432]: unresolved import");
    }

    #[test]
    fn focus_shows_current_file_and_blocks_reading_it() {
        let temp = Temp::new("focus");
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        let report = "cargo test: ПОМИЛКА\nerror[E0425]: x\n --> src/a.rs:1:1";
        let entry = session.focus("src/a.rs", &["- error: old".to_owned()], report);
        for part in ["ВЖЕ БУЛО", "- error: old", "fn a() {}", "E0425"] {
            assert!(entry.contains(part), "{part}: {entry}");
        }
        assert!(session.flow.read_blocked());
        assert!(session.flow.allow_change("src/a.rs", true).is_ok());
        assert!(session.flow.take_edit_only());
        let tried = ["- error[E0425]: x".to_owned()];
        let again = session.focus("src/a.rs", &tried, report);
        assert!(again.contains("вже була"), "{again}");
    }

    #[test]
    fn large_file_shows_only_the_failing_function() {
        let temp = Temp::new("large");
        let filler = format!("// {}\n", "x".repeat(MAX_SHOWN_FILE));
        let code = format!("{filler}fn a() {{}}\nfn b() -> u8 {{\n    1\n}}\n");
        fs::write(temp.0.join("src/a.rs"), &code).unwrap();
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        let report = "cargo test: ПОМИЛКА\nerror[E0308]: x\n --> src/a.rs:4:5";
        let entry = session.focus("src/a.rs", &[], report);
        for part in [
            "ФРАГМЕНТ src/a.rs, рядок 4",
            "fn b() -> u8",
            "    1",
            "replace_in_file",
        ] {
            assert!(entry.contains(part), "{part}: {entry}");
        }
        assert!(!entry.contains("fn a()") && !entry.contains(&"x".repeat(50)));
        assert!(session.flow.take_edit_only());
        assert!(session.flow.allow_change("src/a.rs", true).is_ok());
        assert_eq!(report_line(report, "./src/a.rs"), Some(4));
        assert_eq!(report_line(report, "src/b.rs"), None);
        assert_eq!(
            report_line("thread 't' panicked at src\\a.rs:7:9:", "src/a.rs"),
            Some(7)
        );
        assert_eq!(lines_around("a\nb\nc\nd", 1).unwrap(), "a\nb");
        assert_eq!(lines_around("a\nb\nc\nd", 4).unwrap(), "c\nd");
    }

    #[test]
    fn arity_error_names_the_method_and_drops_removal_advice() {
        let log = "error[E0061]: this method takes 2 arguments but 3 arguments were supplied\nnote: method defined here\n73 |     fn render(self, area: Rect, buf: &mut Buffer)\nhelp: remove the extra argument\n29 +     list.render(area);\nЩе помилок: 2.";
        assert_eq!(arity_error(log), Some(("render".into(), 3)));
        let kept = without_removal(log);
        assert!(
            !kept.contains("remove") && kept.ends_with("Ще помилок: 2."),
            "{kept}"
        );
    }

    #[test]
    fn steps_are_split_and_run_one_by_one() {
        let task = "# T\n\n## Завдання\nmenu\n\n## Підзадачі\n1. all\n\n## Кроки\n1. [x] first\n2. second\n   line\n\n## Крейти\n- a";
        let (header, steps) = split_steps(task);
        assert!(
            header.contains("menu") && header.contains("## Крейти"),
            "{header}"
        );
        assert!(
            !header.contains("all") && !header.contains("second"),
            "{header}"
        );
        assert_eq!(
            steps,
            [
                (true, "first".to_owned()),
                (false, "second line".to_owned())
            ]
        );
        let part = step_task(&header, &steps, 1);
        assert!(
            part.contains("- first") && part.contains("second line"),
            "{part}"
        );
        assert!(split_steps("just do it").1.is_empty());
    }

    #[test]
    fn helper_step_hides_the_final_goal_and_allows_unused_code() {
        let header = "# T\n\n## Завдання\nmenu\n\n## Файли\n- f\n\n## Крейти\n- ratatui";
        let steps = vec![(false, "a".to_owned()), (false, "b".to_owned())];
        let first = step_task(header, &steps, 0);
        assert!(!first.contains("menu") && !first.contains("- f"), "{first}");
        assert!(first.contains("- ratatui") && first.ends_with(HELPER_STEP));
        let last = step_task(header, &steps, 1);
        assert!(last.contains("menu") && !last.ends_with(HELPER_STEP));

        let log = "    Checking p\nwarning: function `a` is never used\n --> src/main.rs:1:4\n\nwarning: unused variable: `x`";
        let left = without_unused(log);
        assert!(
            !left.contains("never used") && !left.contains("main.rs"),
            "{left}"
        );
        assert!(has_warnings(&left));
    }

    #[test]
    fn done_needs_a_test_for_each_changed_function() {
        let temp = Temp::new("coverage");
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        session.execute(&read_a()).unwrap();
        let write = |content: &str| Call::WriteFile {
            path: "./src/a.rs".into(),
            content: content.into(),
        };
        let code = "fn a() {}\nfn b() -> u8 { 1 }\n";
        session.execute(&write(code)).unwrap();
        // `test` тут не запускається: перевіряється лише правило про покриття.
        session.flow.on_build(true, true, false);
        let error = format!("{}", session.allow_done().unwrap_err());
        assert!(
            error.contains("`b` (src/a.rs)") && !error.contains("`a`"),
            "{error}"
        );
        let tested = format!("{code}#[test]\nfn t() {{ assert_eq!(b(), 1); }}\n");
        session.execute(&write(&tested)).unwrap();
        session.flow.on_build(true, true, false);
        assert!(session.allow_done().is_ok());
    }

    #[test]
    fn done_is_blocked_when_a_test_disappears() {
        let temp = Temp::new("removed_test");
        let old = "fn a() -> u8 { 1 }\n#[test]\nfn t() { assert_eq!(a(), 1); }\n";
        fs::write(temp.0.join("src/a.rs"), old).unwrap();
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        session.execute(&read_a()).unwrap();
        let new = "fn a() -> u8 { 2 }\n#[test]\nfn other() { assert_eq!(a(), 2); }\n";
        let write = Call::WriteFile {
            path: "./src/a.rs".into(),
            content: new.into(),
        };
        session.execute(&write).unwrap();
        session.flow.on_build(true, true, false);
        let error = format!("{}", session.allow_done().unwrap_err());
        assert!(
            error.contains("ЗНИК ТЕСТ") && error.contains("`t` (src/a.rs)"),
            "{error}"
        );
    }

    #[test]
    fn renamed_test_does_not_block_done() {
        let temp = Temp::new("renamed_test");
        let old = "fn a() -> u8 { 1 }\n#[test]\nfn t() { assert_eq!(a(), 1); }\n";
        fs::write(temp.0.join("src/a.rs"), old).unwrap();
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        session.execute(&read_a()).unwrap();
        let new = "fn a() -> u8 { 1 }\n#[test]\nfn t_positive() { assert_eq!(a(), 1); }\n";
        let write = Call::WriteFile {
            path: "./src/a.rs".into(),
            content: new.into(),
        };
        session.execute(&write).unwrap();
        session.flow.on_build(true, true, false);
        assert!(session.allow_done().is_ok());
    }

    #[test]
    fn docs_for_std_are_refused_without_counting() {
        let temp = Temp::new("docs_std");
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        let call = Call::Docs {
            krate: "std".into(),
            query: "println".into(),
        };
        let error = session.execute(&call).unwrap_err();
        assert!(format!("{error}").contains("std відомий"), "{error}");
        assert!(!session.flow.docs_blocked());
    }

    #[test]
    fn step_is_not_done_without_a_change() {
        let temp = Temp::new("step");
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        session.require_change = true;
        let done = Call::Done {
            summary: "ok".into(),
        };
        let error = session.execute(&done).unwrap_err();
        assert!(format!("{error}").contains("ще не виконано"), "{error}");
    }

    #[test]
    fn missing_file_is_listed_and_explained() {
        let temp = Temp::new("missing");
        assert!(project_files(&temp.0).contains("src/a.rs."));
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        let read = Call::ReadFile {
            path: "src/lib.rs".into(),
        };
        let error = session.execute(&read).unwrap_err();
        assert!(format!("{error}").contains("write_file"), "{error}");
    }

    #[test]
    fn finds_failed_test_code() {
        let log = "thread 'x' (1) panicked at src\\main.rs:4:9:\nassertion failed";
        assert_eq!(panic_location(log), Some(("src/main.rs".into(), 4)));
        let source = "mod t {\n    #[test]\n    fn a() {\n        assert!(false);\n    }\n\n    fn b() {}\n}\n";
        assert_eq!(
            function_around(source, 4).unwrap(),
            "    fn a() {\n        assert!(false);\n    }"
        );
        assert!(function_around(source, 99).is_none());
    }

    #[test]
    fn unchanged_write_is_rejected() {
        let temp = Temp::new("same");
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        session.execute(&read_a()).unwrap();
        let same = Call::WriteFile {
            path: "src/a.rs".into(),
            content: "fn a() {}\n".into(),
        };
        let error = session.execute(&same).unwrap_err();
        assert!(format!("{error}").contains("не змінився"), "{error}");
    }

    #[test]
    fn write_runs_test_and_makes_done_possible() {
        let temp = Temp::new("follow");
        fs::write(
            temp.0.join("Cargo.toml"),
            "[package]\nname = \"f\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[workspace]\n",
        )
        .unwrap();
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        let bare = Call::WriteFile {
            path: "src/main.rs".into(),
            content: "fn main() {}\n".into(),
        };
        let written = session.execute(&bare);
        let report = session.follow_up(&bare, written).unwrap();
        assert!(report.contains("НЕМАЄ ЖОДНОГО ТЕСТУ"), "{report}");
        assert!(session.flow.allow_done().is_err());
        let call = Call::WriteFile {
            path: "src/main.rs".into(),
            content: "fn main() {}\n#[test]\nfn t() {}\n".into(),
        };
        let written = session.execute(&call);
        let report = session.follow_up(&call, written).unwrap();
        assert!(
            report.contains("cargo test: OK") && report.contains("done"),
            "{report}"
        );
        assert!(session.flow.allow_done().is_ok());
        // Невдалий запис і читання нічого не запускають.
        let failed = session.follow_up(&call, Err(anyhow::anyhow!("x")));
        assert!(failed.is_err());
        let read = session.follow_up(&read_a(), Ok("text".into())).unwrap();
        assert_eq!(read, "text");
    }

    #[test]
    fn yes_covers_only_code_and_tests() {
        for ok in [
            "Запустити cargo test?",
            "-a\n+b\nЗастосувати зміну в src/main.rs?",
        ] {
            assert!(auto_approves(ok), "{ok}");
        }
        for ask in [
            "Застосувати зміну в Cargo.toml?",
            "Застосувати зміну в ./Build.rs?",
            "Застосувати зміну в .cargo/config.toml?",
            "Запустити cargo add x у d?",
            "Застосувати зміну в src/main.rs?\nЗастосувати зміну в Cargo.toml?",
        ] {
            assert!(!auto_approves(ask), "{ask}");
        }
    }

    #[test]
    fn recognizes_locked_linker_output() {
        assert!(locked_output(
            "LINK : fatal error LNK1104: cannot open file 'a.exe'"
        ));
        assert!(!locked_output("error[E0425]: cannot find value"));
    }

    #[test]
    fn report_runs_program_only_after_consent() {
        let temp = Temp::new("report");
        fs::write(
            temp.0.join("Cargo.toml"),
            "[package]\nname = \"r\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[workspace]\n",
        )
        .unwrap();
        let code = "fn main() {\n    println!(\"got {:?}\", std::env::args().nth(1));\n}\n#[test]\nfn t() {}\n";
        let mut answer = |question: &str| question != "Запустити cargo run?";
        let mut session = Session::new(temp.0.clone(), &mut answer);
        let call = Call::WriteFile {
            path: "src/main.rs".into(),
            content: code.into(),
        };
        let written = session.execute(&call);
        session.follow_up(&call, written).unwrap();
        let skipped = session.report("s", 2, &[]);
        assert!(skipped.contains("запуск: пропущено"), "{skipped}");
        let report = session.report("s", 2, &["words.txt".to_owned()]);
        for part in [
            "змінені файли: src/main.rs",
            "тестів пройшло: 1",
            "`cargo run -- words.txt`: OK",
            r#"got Some("words.txt")"#,
        ] {
            assert!(report.contains(part), "{part}: {report}");
        }
        assert!(!auto_approves("Запустити cargo run -- words.txt?"));
    }

    #[test]
    fn failing_program_is_reported_as_failed() {
        let temp = Temp::new("runfail");
        fs::write(
            temp.0.join("Cargo.toml"),
            "[package]\nname = \"r\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[workspace]\n",
        )
        .unwrap();
        fs::write(
            temp.0.join("src/main.rs"),
            "fn main() {\n    std::process::exit(3);\n}\n",
        )
        .unwrap();
        let mut allow = |_: &str| true;
        let mut session = Session::new(temp.0.clone(), &mut allow);
        let (failed, text) = session.run_program(&[]);
        assert!(failed && text.contains("код помилки"), "{text}");
        fs::write(temp.0.join("src/main.rs"), "fn main() {}\n").unwrap();
        let (failed, text) = session.run_program(&[]);
        assert!(!failed && text.contains("OK"), "{text}");
        let mut deny = |_: &str| false;
        let mut skipped = Session::new(temp.0.clone(), &mut deny);
        assert_eq!(
            skipped.run_program(&[]),
            (false, "запуск: пропущено".to_owned())
        );
    }

    #[test]
    fn grammar_after_failed_run_only_writes() {
        let rules = grammar(false, false, false, false, false, true);
        let call = rules.lines().find(|l| l.starts_with("call ::=")).unwrap();
        assert_eq!(call, "call ::= write | replace | docs");
    }

    #[test]
    fn model_picks_types_only_when_task_names_none() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut allow = |_: &str| true;
        let mut session = Session::new(root, &mut allow);
        let mut asked = 0;
        let mut pick = |_: &str, names: &[String]| {
            asked += 1;
            assert!(names.iter().any(|n| n == "TextDiff"), "{names:?}");
            Ok(vec!["TextDiff".to_owned()])
        };
        for task in [
            "порівняй рядки через similar",
            "similar::TextDiff для рядків",
        ] {
            let full = with_examples(&mut session, task, &mut pick);
            assert!(full.contains("## TextDiff"), "{full}");
        }
        assert_eq!(asked, 1);
        assert!(pick_grammar(&["A".to_owned()]).contains(r#"name ::= "\"A\"""#));
    }

    #[test]
    fn task_gets_crate_api_and_run_args() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut allow = |_: &str| true;
        let mut session = Session::new(root.clone(), &mut allow);
        let task = "порівняй рядки: similar::TextDiff";
        let full = with_examples(&mut session, task, &mut |_, _| Ok(vec![]));
        assert!(full.contains("use similar::"), "{full}");
        // Картка зараховується як `docs`.
        let deps = flow::dependencies(&fs::read_to_string(root.join("Cargo.toml")).unwrap());
        let code = "use similar::TextDiff;";
        assert!(session.flow.allow_code("", code, &deps).is_ok());
        let args = ["2".to_owned(), "3".to_owned()];
        assert!(with_run_args(full, &args).contains("cargo run -- 2 3"));
        assert_eq!(with_run_args("t".into(), &[]), "t");
    }

    #[test]
    fn counts_passed_tests() {
        let log = "test result: ok. 2 passed; 0 failed\nx\ntest result: ok. 3 passed; 0 failed";
        assert_eq!(passed_tests(log), 5);
        assert_eq!(passed_tests("test result: ok. 0 passed; 0 failed"), 0);
    }

    #[test]
    fn stalled_step_is_split_into_ordered_parts() {
        let raw = r#"{"steps":[{"goal":"fn a() -> u8","test":"a() == 1"},{"goal":"fn b()  -> u8","test":"b() == 2"}]}"#;
        let parts = parse_split(raw).unwrap();
        assert_eq!(
            parts,
            ["fn a() -> u8 Тест: a() == 1", "fn b() -> u8 Тест: b() == 2"]
        );
        assert!(parse_split(r#"{"steps":[]}"#).is_err());
        assert!(parse_split(r#"{"steps":[{"goal":"x","test":" "}]}"#).is_err());
        assert!(parse_split("{\"steps\":[{\"goal\":\"x").is_err());
        assert!(SPLIT_GRAMMAR.contains("\\\"steps\\\""));
        let error: anyhow::Error = Stalled {
            reason: "r".into(),
            last: "l".into(),
        }
        .into();
        assert!(error.downcast_ref::<Stalled>().is_some());
        let steps = vec![(true, "один".to_owned()), (false, "два".to_owned())];
        assert!(step_task("h", &steps, 1).contains("- один"));
    }

    #[test]
    fn finds_test_function_names() {
        let code = "fn a() {}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn first() {}\n\n    #[test]\n    #[should_panic]\n    fn second_one() {}\n    fn helper() {}\n}\n";
        assert_eq!(test_names(code), ["first", "second_one"]);
        assert!(test_names("fn main() {}").is_empty());
    }

    #[test]
    fn typo_in_a_name_is_corrected_when_unambiguous() {
        let text = "use ratatui::buffer::Buffer;\nuse ratatui::widgets::Widget;\n";
        let done = replace_once(
            text,
            "use ratui::widgets::Widget;",
            "use ratui::widgets::{Borders, Widget};",
        )
        .unwrap();
        assert_eq!(
            done,
            "use ratatui::buffer::Buffer;\nuse ratatui::widgets::{Borders, Widget};\n"
        );
        // Два однаково схожі слова: не вгадуємо.
        assert!(replace_once("fn abcd() {}\nfn abce() {}", "fn abcf() {}", "x").is_err());
    }

    #[test]
    fn failed_calls_are_not_repeated_in_history() {
        let raw = "{\"tool\":\"replace_in_file\",\"args\":{\"old\":\"use ratui::x;\"}}".to_owned();
        let cut = "ПОМИЛКА: JSON неповний (перевищено max_tokens або модель зациклилась): EOF";
        assert!(!forget_failed(raw.clone(), cut).contains("ratui"));
        let miss = "ПОМИЛКА: old не знайдено: у файлі немає рядка `x`";
        assert!(!forget_failed(raw.clone(), miss).contains("ratui"));
        assert_eq!(forget_failed(raw.clone(), "записано src/main.rs"), raw);
    }

    #[test]
    fn history_drops_oldest_first() {
        let history = vec!["old".repeat(50), "new".to_owned()];
        let user = fit_history("t", &history, |u| u.len() < 40).unwrap();
        assert!(user.contains("new") && !user.contains("old"));
        assert!(fit_history("t", &history, |u| u.len() < 5).is_none());
    }
}
