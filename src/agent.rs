//! Цикл викликів інструментів. Порядок і перевірки контролює цей код, а не модель.
use crate::{
    config::Config,
    docs,
    flow::{self, Flow},
    llm::Engine,
    tools,
};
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
/// `test` запускається після кожного запису, тож 3 спроб на виправлення тесту замало.
const MAX_FAILED_BUILDS: usize = 5;
/// Далі модель лише повторюється, а кожен крок на CPU коштує хвилини.
const MAX_UNCHANGED: usize = 3;
const LOCK_PAUSE: Duration = Duration::from_secs(3);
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
Write tests for new code; one assert_eq per test on the whole result, e.g. assert_eq!(f(x), (1, 2)). Fix compiler warnings: call an unused function from main. #[allow] is forbidden. test runs automatically after each change; call done when it is OK."#;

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

/// Стан одного завдання.
pub struct Session<'a> {
    pub root: PathBuf,
    /// Запитує дозвіл користувача.
    pub confirm: &'a mut dyn FnMut(&str) -> bool,
    /// Що вже зроблено і що дозволено далі.
    pub flow: Flow,
}

impl<'a> Session<'a> {
    pub fn new(root: PathBuf, confirm: &'a mut dyn FnMut(&str) -> bool) -> Self {
        Self {
            root,
            confirm,
            flow: Flow::default(),
        }
    }
}

impl Session<'_> {
    pub fn execute(&mut self, call: &Call) -> Result<String> {
        match call {
            Call::ReadFile { path } => {
                let text = fs::read_to_string(resolve(&self.root, path)?)?;
                self.flow.on_read(path);
                Ok(clip(&text, MAX_RESULT_CHARS))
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
                ensure!(
                    old.chars().count() <= MAX_RESULT_CHARS,
                    "файл великий: використай replace_in_file"
                );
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
                if changed.trim_end() == text.trim_end() {
                    self.flow.on_unchanged(true);
                }
                self.save(path, &file, &text, &changed)
            }
            Call::Docs { krate, query } => {
                self.flow.begin_docs(krate, query)?;
                let found = docs::lookup(&self.root, krate, query, 3)?;
                Ok(clip(&found, MAX_RESULT_CHARS))
            }
            Call::Check {} => self.build(&["check", "--all-targets", "--color=never"]),
            Call::Test {} => self.build(&["test", "--color=never"]),
            Call::Done { summary } => {
                self.flow.allow_done()?;
                Ok(summary.clone())
            }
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
                let next = if self.flow.allow_done().is_ok() {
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
        // Інакше модель витрачає крок (до 160 с) на той самий файл чи кінцевий перенос рядка.
        ensure!(
            new.trim_end() != old.trim_end(),
            "файл не змінився: новий вміст такий самий. Зміни рядок, що спричинив помилку"
        );
        ensure!(
            allows(new) <= allows(old),
            "#[allow] заборонено: виправ причину попередження"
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
        Ok(format!("записано {name}"))
    }

    /// Для впалого тесту: його код і нагадування, що хибним може бути очікування.
    fn assert_hint(&self, log: &str) -> Option<String> {
        let (file, line) = panic_location(log)?;
        let source = fs::read_to_string(resolve(&self.root, &file).ok()?).ok()?;
        let code = function_around(&source, line)?;
        // Помилка ОС: очікуване значення ні до чого, бо тест не відкрив свій файл.
        let advice = if log.contains("Os { code:") {
            "Тест залежить від шляху, якого на цій ОС немає або який не є файлом. Створи файл у самому тесті (своя назва в кожному):\nlet p = std::env::temp_dir().join(\"a.txt\"); std::fs::write(&p, \"a b\").unwrap();"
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

    fn build(&mut self, args: &[&str]) -> Result<String> {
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
            let check_log = strip_noise(&check.log);
            warned = has_warnings(&check_log);
            out.success = check.success;
            if warned || !check.success {
                out.log.push_str("\ncargo check:\n");
                out.log.push_str(&check_log);
            }
        }
        let mut report = tools::filter_log(&out.log, 60);
        // Без `#[test]` cargo каже «ok», і модель звітує про тести, яких немає.
        let untested = args[0] == "test" && out.success && passed_tests(&out.log) == 0;
        self.flow
            .on_build(args[0] == "test", out.success, warned || untested);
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
        Ok(clip(
            &format!("cargo {}: {status}\n{report}", args[0]),
            MAX_RESULT_CHARS,
        ))
    }
}

/// Файл і номер рядка з `panicked at src\main.rs:30:9:`.
fn panic_location(log: &str) -> Option<(String, usize)> {
    let at = log.lines().find_map(|l| l.split_once("panicked at "))?.1;
    let mut parts = at.split(':');
    let file = parts.next()?.replace('\\', "/");
    Some((file, parts.next()?.parse().ok()?))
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
/// без `done`, доки він заборонений.
fn grammar(docs_blocked: bool, edit_only: bool, can_done: bool, no_replace: bool) -> String {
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
    if can_done {
        rules
    } else {
        rules.replace(" | done", "")
    }
}

/// Додає до завдання приклади крейтів, названих у ньому: інакше модель спершу
/// пише вигаданий API, а потім копіює власну помилку з історії.
fn with_examples(session: &mut Session, task: &str) -> String {
    let manifest = fs::read_to_string(session.root.join("Cargo.toml")).unwrap_or_default();
    let mut full = task.to_owned();
    for dep in flow::dependencies(&manifest) {
        let named = task
            .split(|c: char| !(c.is_ascii_alphanumeric() || "-_".contains(c)))
            .any(|word| word == dep.package || word == dep.code);
        if !named {
            continue;
        }
        match docs::task_example(&session.root, &dep.package, task) {
            Ok(Some(example)) => {
                eprintln!("{example}");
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
            Err(error) => eprintln!("увага, приклад {} не додано: {error:#}", dep.package),
        }
    }
    full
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
    // Без назви ОС модель пише в тестах `/dev/null` і на Windows.
    let system = format!(
        "{SYSTEM}\n\nФАКТИ:\n{}OS: {}",
        tools::toolchain_facts()?,
        std::env::consts::OS
    );
    let mut session = Session::new(root.to_owned(), confirm);
    let mut context = engine.session(cfg)?;
    let mut history = Vec::new();
    let full_task = with_examples(&mut session, task);
    for step in 1..=MAX_STEPS {
        let limit = cfg.n_ctx as usize - cfg.max_tokens;
        let user = fit_history(&full_task, &history, |user| {
            engine.count_tokens(&system, user) <= limit
        })
        .context("крок не вміщується в контекст: збільш n_ctx")?;

        eprintln!(
            "\n--- крок {step}/{MAX_STEPS}: {} ---",
            session.flow.phase().label()
        );
        let edit_only = session.flow.take_edit_only();
        let can_done = session.flow.allow_done().is_ok();
        let rules = grammar(
            session.flow.docs_blocked(),
            edit_only,
            can_done,
            session.flow.replace_blocked(),
        );
        let mut raw = Vec::new();
        let stats = context.generate(cfg, &system, &user, Some(&rules), &mut raw)?;
        let raw = String::from_utf8_lossy(&raw).trim().to_owned();
        eprintln!("{}\n[{stats}]", clip(&raw, 300));

        let (shown, result) = match serde_json::from_str::<Call>(&raw) {
            Ok(call) => {
                let result = session.execute(&call);
                let result = session.follow_up(&call, result);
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
        ensure!(
            session.flow.unchanged < MAX_UNCHANGED,
            "модель {MAX_UNCHANGED} рази не змінила файл: потрібна твоя допомога"
        );
        if session.flow.failed_builds >= MAX_FAILED_BUILDS {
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
        let blocked = grammar(true, false, true, false);
        let call = blocked.lines().find(|l| l.starts_with("call ::=")).unwrap();
        assert_eq!(
            call,
            "call ::= read | write | replace | check | test | done"
        );
        assert!(grammar(false, false, true, false).contains("| docs |"));
        assert!(grammar(true, true, false, false).contains("call ::= replace\n"));
        assert!(grammar(false, false, true, false).contains("| done\n"));
        assert!(!grammar(false, false, false, false).contains("| done"));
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
        let rules = grammar(false, false, false, true);
        assert!(rules.contains("| write | docs |"), "{rules}");
        session.execute(&replace()).unwrap();
        assert!(!session.flow.replace_blocked());
        assert_eq!(session.flow.unchanged, 0);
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
    fn counts_passed_tests() {
        let log = "test result: ok. 2 passed; 0 failed\nx\ntest result: ok. 3 passed; 0 failed";
        assert_eq!(passed_tests(log), 5);
        assert_eq!(passed_tests("test result: ok. 0 passed; 0 failed"), 0);
    }

    #[test]
    fn history_drops_oldest_first() {
        let history = vec!["old".repeat(50), "new".to_owned()];
        let user = fit_history("t", &history, |u| u.len() < 40).unwrap();
        assert!(user.contains("new") && !user.contains("old"));
        assert!(fit_history("t", &history, |u| u.len() < 5).is_none());
    }
}
