//! Режим PLAN: модель заповнює структуру, а повноту й шляхи перевіряє код.
use crate::{agent, config::Config, llm::Model, registry, steps, tools};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::HashSet, fmt, fs, io::Write, path::Path};

const GRAMMAR: &str = include_str!("plan.gbnf");
pub const QUERY_GRAMMAR: &str = include_str!("queries.gbnf");

const QUERY_SYSTEM: &str = r#"You choose crates.io searches for a Rust task. Reply with ONE JSON object: {"queries":["name"]}
Up to 3 searches in English: preferably the name of a crate you believe fits, else 1-2 keywords. Use [] if std is enough (1-3 command-line arguments via std::env::args, simple math, reading files)."#;

/// Цей критерій додає код, щоб він не залежав від моделі.
const TEST_CRITERION: &str = "cargo test проходить без попереджень";

/// Англійською, як і `SYSTEM` агента: так менше токенів.
pub const SYSTEM: &str = r#"You are a Rust engineer planning a task. Do not write code. Reply with ONE JSON object, text values short and in Ukrainian:
{"files":[{"path":"src/main.rs","purpose":"..."}],"steps":[{"goal":"...","test":"..."}],"crates":[{"name":"...","reason":"..."}],"criteria":["..."]}
files: files to create or change. steps: 2-4 steps done one after another; each adds ONE small function or ONE new behaviour on top of the previous one and is checked by its own unit test. goal: starts with the function signature (fn name(args) -> Type), then what must work, not which library calls to use. test: an input and the exact expected result. Start with the smallest helper that needs no later step. No separate step for main, tests or dependencies. crates: only names from the CRATES list that are really needed, [] if std is enough; async code also needs a runtime crate. criteria: checkable conditions that mean the task is done.
A small task is ONE file src/main.rs with its tests inside (#[cfg(test)] mod tests); never plan files in tests/. Do not plan Cargo.toml or dependency steps: tools create the project.
Use small structs with owned fields (String, u32) instead of tuples, and slices of values (&[Item]), never &[&Item].
Example for another task (word counter): {"steps":[{"goal":"fn count_words(text: &str) -> usize: рахує слова","test":"count_words(\"a b\") == 2"},{"goal":"fn longest(text: &str) -> Option<String>: найдовше слово","test":"longest(\"aa b\") == Some(\"aa\".to_string())"}]}"#;

/// Постачаються з компілятором, тож залежностями не є.
const BUILTIN: [&str; 4] = ["std", "core", "alloc", "proc_macro"];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanFile {
    pub path: String,
    pub purpose: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dependency {
    pub name: String,
    pub reason: String,
    /// З `cargo info`, а не від моделі.
    #[serde(skip)]
    pub version: String,
}

/// Крок BUILD: що має запрацювати і яким тестом це видно.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanStep {
    pub goal: String,
    pub test: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub files: Vec<PlanFile>,
    pub steps: Vec<PlanStep>,
    pub crates: Vec<Dependency>,
    /// Критерії готовності.
    pub criteria: Vec<String>,
}

fn filled(items: &[String]) -> bool {
    !items.is_empty() && items.iter().all(|s| !s.trim().is_empty())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Queries {
    queries: Vec<String>,
}

/// Завдання прямо забороняє крейти: тоді пошук лише витрачає час і токени.
fn std_only(task: &str) -> bool {
    let task = task.to_lowercase();
    [
        "лише стандартн",
        "тільки стандартн",
        "без крейтів",
        "без зовнішніх крейтів",
        "без зовнішніх залежностей",
        "std only",
        "only std",
    ]
    .iter()
    .any(|phrase| task.contains(phrase))
}

fn trim_steps(steps: &mut [PlanStep]) {
    for step in steps {
        steps::trim_stray(&mut step.goal);
        steps::trim_stray(&mut step.test);
    }
}

/// Граматика плану, де назвою крейта може бути лише одна зі знайдених.
/// Назви вже перевірені в `registry::parse_search`.
pub fn grammar(names: &[&str]) -> String {
    let choices: Vec<String> = names.iter().map(|n| format!(r#""\"{n}\"""#)).collect();
    GRAMMAR
        .lines()
        .map(|line| {
            if choices.is_empty() && line.starts_with("crates ::=") {
                r#"crates ::= "[" ws "]""#.to_owned()
            } else if !choices.is_empty() && line.starts_with("name ::=") {
                format!("name ::= {}", choices.join(" | "))
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// Два запити до моделі: що шукати, а потім план із крейтами з результатів пошуку.
/// Якщо завдання обмежене стандартною бібліотекою, перший запит пропускається.
pub fn run(engine: &dyn Model, cfg: &Config, task: &str, draft: &mut impl Write) -> Result<Plan> {
    let facts = tools::toolchain_facts()?;
    let mut session = engine.chat(cfg)?;
    let mut ask = |system: &str, user: &str, grammar: &str| -> Result<String> {
        let mut raw = Vec::new();
        let system = format!("{system}\n\nФАКТИ:\n{facts}");
        let mut out = Tee(&mut raw, &mut *draft);
        let stats = session.generate(cfg, &system, user, Some(grammar), &mut out)?;
        eprintln!("[{stats}]");
        Ok(String::from_utf8_lossy(&raw).into_owned())
    };

    let queries = if std_only(task) {
        Queries {
            queries: Vec::new(),
        }
    } else {
        let raw = ask(QUERY_SYSTEM, task, QUERY_GRAMMAR)?;
        serde_json::from_str(raw.trim()).context("модель не дала пошукових запитів")?
    };

    let mut found: Vec<registry::Found> = Vec::new();
    for query in &queries.queries {
        eprintln!("cargo search {query}");
        match registry::search(query) {
            Ok(results) => {
                for item in results {
                    if !found.iter().any(|f| f.name == item.name) {
                        found.push(item);
                    }
                }
            }
            // Без мережі план можливий, але лише на std.
            Err(error) => eprintln!("увага, пошук не вдався: {error:#}"),
        }
    }

    let names: Vec<&str> = found.iter().map(|f| f.name.as_str()).collect();
    let mut user = format!("{task}\n\nCRATES (from cargo search):");
    if found.is_empty() {
        user.push_str(" none");
    }
    for f in &found {
        user.push_str(&format!("\n{} {}: {}", f.name, f.version, f.description));
    }
    let grammar = grammar(&names);
    let raw = ask(SYSTEM, &user, &grammar)?;
    let mut plan = Plan::parse(&raw, &names)?;
    trim_steps(&mut plan.steps);
    // Обірваний тест чи ціль нічого не перевіряє: кроки складаються знову з підказкою.
    for _ in 0..steps::MAX_RETRIES {
        let broken = steps::broken(plan.steps.iter().map(|s| (&*s.goal, &*s.test)));
        if broken.is_empty() {
            break;
        }
        eprintln!("кроки з обірваним текстом: {}, складаю знову", broken.len());
        let again = ask(
            SYSTEM,
            &format!("{user}{}", steps::retry_note(&broken)),
            &grammar,
        )?;
        plan = Plan::parse(&again, &names)?;
        trim_steps(&mut plan.steps);
    }
    for step in &mut plan.steps {
        steps::mend(&mut step.test);
    }
    steps::only_named(&mut plan.steps, task, |s| &s.goal);
    steps::merge_repeats(
        &mut plan.steps,
        |s| &s.goal,
        |first, more| steps::join(&mut first.goal, &mut first.test, &more.goal, &more.test),
    );
    for dep in &mut plan.crates {
        dep.version = registry::latest_version(&dep.name)?;
    }
    add_runtime(&mut plan, task, registry::latest_version);
    Ok(plan)
}

/// Правила в промпті модель не дотримується, тому рантайм додає код.
/// Без мережі план лишається як був, а `main` про це попереджає.
fn add_runtime(plan: &mut Plan, task: &str, version_of: impl Fn(&str) -> Result<String>) {
    if !plan.lacks_runtime(task) {
        return;
    }
    match version_of("tokio") {
        Ok(version) => plan.crates.push(Dependency {
            name: "tokio".into(),
            reason: "рантайм для async (додано агентом)".into(),
            version,
        }),
        Err(error) => eprintln!("увага, tokio не додано: {error:#}"),
    }
}

const FILE: &str = "AGENT.md";
const RUNTIMES: [&str; 3] = ["tokio", "async-std", "smol"];

/// Текст моделі в один рядок, щоб він не міг дописати свої пункти чи позначки.
fn line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Записує `AGENT.md` у теку проєкту лише після згоди. `false` означає відмову.
pub fn save(
    root: &Path,
    task: &str,
    plan: &Plan,
    confirm: &mut dyn FnMut(&str) -> bool,
) -> Result<bool> {
    // Теки нового проєкту ще може не бути.
    let file = if root.exists() {
        agent::resolve(root, FILE)?
    } else {
        root.join(FILE)
    };
    let new = plan.markdown(task);
    let question = if file.exists() {
        let patch = agent::diff(FILE, &fs::read_to_string(&file)?, &new);
        format!("{patch}\nПерезаписати {}?", file.display())
    } else {
        format!("Затвердити план і зберегти в {}?", file.display())
    };
    if !confirm(&question) {
        return Ok(false);
    }
    fs::create_dir_all(root)?;
    fs::write(&file, new)?;
    Ok(true)
}

/// Збирає відповідь і водночас показує її.
pub(crate) struct Tee<'a, W: Write>(pub(crate) &'a mut Vec<u8>, pub(crate) &'a mut W);

impl<W: Write> Write for Tee<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.1.write_all(bytes)?;
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.1.flush()
    }
}

/// Окремий крок для `main` модель планує всупереч промпту, а `main` пишеться вже на
/// першому кроці: такий крок нічого не змінює й не закривається. Він відкидається;
/// вимогу до `main` додає `design` (`wants_main`) за аргументами в завданні.
/// Крок з `fn` відкидається лише коли це сама `fn main`: допоміжна функція «для main» лишається.
fn drop_main_steps(list: &mut Vec<PlanStep>) {
    list.retain(|step| !steps::about_main(&step.goal));
}

impl Plan {
    /// Розбирає відповідь моделі; крейти мають бути зі списку `found`.
    pub fn parse(text: &str, found: &[&str]) -> Result<Self> {
        let mut plan: Self = serde_json::from_str(text.trim())
            .context("план неповний або хибний (можливо, перевищено max_tokens)")?;

        // Бінарний крейт не імпортується з tests/: тести лишаються в самому файлі.
        let place = |f: &PlanFile| {
            f.path
                .replace('\\', "/")
                .trim_start_matches("./")
                .to_owned()
        };
        if !plan.files.iter().any(|f| place(f) == "src/lib.rs") {
            plan.files.retain(|f| !place(f).starts_with("tests/"));
        }
        ensure!(!plan.files.is_empty(), "у плані немає файлів");
        let mut paths = HashSet::new();
        for file in &plan.files {
            let path = tools::safe_path(Path::new(""), &file.path)?;
            ensure!(path.file_name().is_some(), "це не файл: `{}`", file.path);
            // `./a` і `a` це той самий файл.
            let normal: Vec<_> = path.components().filter(|c| c.as_os_str() != ".").collect();
            ensure!(
                paths.insert(normal.iter().collect::<std::path::PathBuf>()),
                "файл повторюється: {}",
                file.path
            );
        }
        let complete = |s: &PlanStep| !s.goal.trim().is_empty() && !s.test.trim().is_empty();
        ensure!(
            !plan.steps.is_empty() && plan.steps.iter().all(complete),
            "у плані немає кроків із тестами"
        );
        drop_main_steps(&mut plan.steps);
        ensure!(
            !plan.steps.is_empty(),
            "у плані лише крок для main: потрібна хоча б одна функція з тестом"
        );
        ensure!(filled(&plan.criteria), "у плані немає критеріїв готовності");

        // `-` і `_` у назвах крейтів cargo вважає однаковими.
        let mut names = HashSet::new();
        plan.crates.retain(|c| {
            let name = c.name.to_lowercase().replace('-', "_");
            !BUILTIN.contains(&name.as_str()) && names.insert(name)
        });
        if let Some(dep) = plan
            .crates
            .iter()
            .find(|d| !found.contains(&d.name.as_str()))
        {
            anyhow::bail!("крейта `{}` немає в результатах пошуку", dep.name);
        }
        plan.criteria.push(TEST_CRITERION.to_owned());
        Ok(plan)
    }
}

impl Plan {
    /// Вміст `AGENT.md`: коротко, бо його частини підуть у запити BUILD.
    pub fn markdown(&self, task: &str) -> String {
        let mut text = format!("# AGENT.md\n\n## Завдання\n{}\n\n## Файли\n", line(task));
        for file in &self.files {
            text += &format!("- `{}`: {}\n", file.path, line(&file.purpose));
        }
        text += "\n## Крейти\n";
        if self.crates.is_empty() {
            text += "Зовнішні не потрібні.\n";
        }
        for dep in &self.crates {
            text += &format!("- {} {}: {}\n", dep.name, dep.version, line(&dep.reason));
        }
        text += "\n## Критерії готовності\n";
        for item in &self.criteria {
            text += &format!("- {}\n", line(item));
        }
        // Цей розділ `task` виконує по одному пункту; `[x]` ставить людина.
        text += "\n## Кроки\n";
        for (i, step) in self.steps.iter().enumerate() {
            let (goal, test) = (line(&step.goal), line(&step.test));
            text += &format!("{}. [ ] {goal} Тест: {test}\n", i + 1);
        }
        text
    }

    /// Асинхронний код без рантайму не запрацює; модель це вже пропускала.
    pub fn lacks_runtime(&self, task: &str) -> bool {
        let text = format!("{task}\n{self}").to_lowercase();
        (text.contains("async") || text.contains("асинхрон"))
            && !self
                .crates
                .iter()
                .any(|c| RUNTIMES.contains(&c.name.as_str()))
    }
}

impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Файли:")?;
        for file in &self.files {
            writeln!(f, "  {}: {}", file.path, file.purpose)?;
        }
        writeln!(f, "\nКроки:")?;
        for (i, step) in self.steps.iter().enumerate() {
            writeln!(f, "  {}. {} Тест: {}", i + 1, step.goal, step.test)?;
        }
        if self.crates.is_empty() {
            writeln!(f, "\nКрейти: зовнішні не потрібні")?;
        } else {
            writeln!(f, "\nКрейти (знайдені на crates.io):")?;
            for dep in &self.crates {
                writeln!(f, "  {} {}: {}", dep.name, dep.version, dep.reason)?;
            }
        }
        writeln!(f, "\nКритерії готовності:")?;
        for item in &self.criteria {
            writeln!(f, "  - {item}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `goals`: рядки JSON через кому; кожен стає кроком із тестом `t`.
    fn json(files: &str, goals: &str, crates: &str, criteria: &str) -> String {
        let goals: Vec<String> = serde_json::from_str(&format!("[{goals}]")).unwrap();
        let steps: Vec<String> = goals
            .iter()
            .map(|goal| serde_json::json!({"goal": goal, "test": "t"}).to_string())
            .collect();
        let steps = steps.join(",");
        format!(
            r#"{{"files":[{files}],"steps":[{steps}],"crates":[{crates}],"criteria":[{criteria}]}}"#
        )
    }

    const FILE: &str = r#"{"path":"src/main.rs","purpose":"вхід"}"#;

    #[test]
    fn parses_and_shows_all_sections() {
        let dep = r#"{"name":"clap","reason":"аргументи"}"#;
        let plan = Plan::parse(&json(FILE, r#""крок""#, dep, r#""готово""#), &["clap"]).unwrap();
        let text = plan.to_string();
        for part in [
            "src/main.rs: вхід",
            "1. крок",
            "clap : аргументи",
            "- готово",
            TEST_CRITERION,
        ] {
            assert!(text.contains(part), "{part}: {text}");
        }
    }

    #[test]
    fn drops_builtin_and_repeated_crates() {
        let deps = r#"{"name":"std","reason":"a"},{"name":"serde_json","reason":"b"},{"name":"serde-json","reason":"c"}"#;
        let plan = Plan::parse(&json(FILE, r#""a""#, deps, r#""b""#), &["serde_json"]).unwrap();
        assert_eq!(plan.crates.len(), 1);
        assert_eq!(plan.crates[0].name, "serde_json");
    }

    #[test]
    fn rejects_incomplete_or_unsafe_plans() {
        let bad = [
            json("", r#""a""#, "", r#""b""#),
            json(FILE, "", "", r#""b""#),
            json(FILE, r#""a""#, "", ""),
            json(FILE, r#""  ""#, "", r#""b""#),
            json(
                r#"{"path":"../x.rs","purpose":"p"}"#,
                r#""a""#,
                "",
                r#""b""#,
            ),
            json(r#"{"path":".","purpose":"p"}"#, r#""a""#, "", r#""b""#),
            json(
                &format!(r#"{FILE},{{"path":"./src/main.rs","purpose":"p"}}"#),
                r#""a""#,
                "",
                r#""b""#,
            ),
            r#"{"files":["#.to_owned(),
        ];
        for text in bad {
            assert!(Plan::parse(&text, &[]).is_err(), "{text}");
        }
    }

    #[test]
    fn integration_tests_dropped_for_binary_crate() {
        let tests = r#"{"path":"tests/sum_test.rs","purpose":"тест"}"#;
        let both = format!("{FILE},{tests}");
        let plan = Plan::parse(&json(&both, r#""a""#, "", r#""b""#), &[]).unwrap();
        assert_eq!(plan.files.len(), 1);
        let lib = r#"{"path":"src/lib.rs","purpose":"бібліотека"}"#;
        let with_lib = format!("{lib},{tests}");
        let plan = Plan::parse(&json(&with_lib, r#""a""#, "", r#""b""#), &[]).unwrap();
        assert_eq!(plan.files.len(), 2);
        assert!(Plan::parse(&json(tests, r#""a""#, "", r#""b""#), &[]).is_err());
    }

    #[test]
    fn main_step_is_dropped() {
        let goals =
            r#""fn a() у src/main.rs","fn main() -> !: друкує меню","У main надрукувати меню""#;
        let plan = Plan::parse(&json(FILE, goals, "", r#""b""#), &[]).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].goal, "fn a() у src/main.rs");
        // Допоміжна функція, що лише згадує `main`, лишається.
        let helper = r#""fn parse(args: &[String]) -> Vec<String>: аргументи для main""#;
        let plan = Plan::parse(&json(FILE, helper, "", r#""b""#), &[]).unwrap();
        assert_eq!(plan.steps.len(), 1);
        // Якщо крім `main` кроків немає, плану немає.
        let only = r#""fn main() -> !: друкує меню""#;
        assert!(Plan::parse(&json(FILE, only, "", r#""b""#), &[]).is_err());
    }

    #[test]
    fn rejects_crate_that_search_did_not_return() {
        let dep = r#"{"name":"made-up","reason":"a"}"#;
        let text = json(FILE, r#""a""#, dep, r#""b""#);
        assert!(Plan::parse(&text, &["clap"]).is_err());
    }

    #[test]
    fn std_only_task_needs_no_search() {
        assert!(std_only("склад. Лише стандартна бібліотека, з тестами"));
        assert!(std_only("CLI без крейтів"));
        assert!(!std_only("HTTP-клієнт на reqwest"));
        assert!(!std_only("порівняй зі стандартним виводом"));
    }

    #[test]
    fn grammar_lists_only_found_names() {
        let some = grammar(&["clap", "serde_json"]);
        assert!(
            some.contains(r#"name ::= "\"clap\"" | "\"serde_json\"""#),
            "{some}"
        );
        assert!(grammar(&[]).contains(r#"crates ::= "[" ws "]""#));
    }

    fn sample(subtask: &str) -> Plan {
        let subtask = serde_json::to_string(subtask).unwrap();
        Plan::parse(&json(FILE, &subtask, "", r#""b""#), &[]).unwrap()
    }

    #[test]
    fn saves_only_after_consent_and_shows_diff() {
        let dir = std::env::temp_dir().join(format!("agent-plan-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let file = dir.join("AGENT.md");

        assert!(!save(&dir, "t", &sample("перший"), &mut |_| false).unwrap());
        assert!(!dir.exists());

        assert!(save(&dir, "t", &sample("перший"), &mut |_| true).unwrap());
        let saved = fs::read_to_string(&file).unwrap();
        assert!(saved.contains("1. [ ] перший Тест: t"), "{saved}");
        // PLAN пише лише цей файл, навіть коли в плані названо інші.
        let names: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["AGENT.md"]);

        let mut asked = String::new();
        let mut deny = |q: &str| {
            asked = q.to_owned();
            false
        };
        assert!(!save(&dir, "t", &sample("другий"), &mut deny).unwrap());
        assert!(asked.contains("-1. [ ] перший") && asked.contains("+1. [ ] другий"));
        assert_eq!(fs::read_to_string(&file).unwrap(), saved);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn model_text_cannot_add_lines() {
        let text = sample("a\n- [x] 9. b").markdown("t\n## x");
        assert!(text.contains("1. [ ] a - [x] 9. b Тест: t\n"), "{text}");
        assert!(text.contains("\nt ## x\n"));
    }

    #[test]
    fn warns_about_async_without_runtime() {
        let mut plan = sample("асинхронний клієнт");
        assert!(plan.lacks_runtime("t"));
        plan.crates.push(Dependency {
            name: "tokio".into(),
            reason: "r".into(),
            version: "1".into(),
        });
        assert!(!plan.lacks_runtime("t"));
        assert!(!sample("крок").lacks_runtime("t"));
    }

    #[test]
    fn code_adds_missing_runtime_once() {
        let mut plan = sample("асинхронний клієнт");
        add_runtime(&mut plan, "t", |_| anyhow::bail!("немає мережі"));
        assert!(plan.crates.is_empty() && plan.lacks_runtime("t"));
        for _ in 0..2 {
            add_runtime(&mut plan, "t", |_| Ok("1.2.3".into()));
        }
        assert_eq!(plan.crates.len(), 1);
        assert!(plan.markdown("t").contains("- tokio 1.2.3: "));

        let mut sync = sample("крок");
        add_runtime(&mut sync, "t", |_| Ok("1".into()));
        assert!(sync.crates.is_empty());
    }

    #[test]
    fn tool_call_is_not_a_plan() {
        let call = r#"{"tool":"write_file","args":{"path":"src/main.rs","content":"x"}}"#;
        assert!(Plan::parse(call, &[]).is_err());
    }

    #[test]
    fn task_reads_the_steps_that_plan_writes() {
        let text = sample("перший").markdown("t");
        let (_, steps) = agent::split_steps(&text);
        assert_eq!(steps, [(false, "перший Тест: t".to_owned())]);
    }

    #[test]
    fn prompt_example_matches_the_structure() {
        let example = SYSTEM.lines().find(|l| l.starts_with('{')).unwrap();
        serde_json::from_str::<Plan>(example).unwrap();
    }
}
