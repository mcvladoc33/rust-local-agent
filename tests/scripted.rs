//! Цикл `task` без моделі: відповіді написані заздалегідь, а файли, `cargo test`
//! і правила агента справжні. Запуск: cargo test --test scripted
//!
//! Перевіряє код агента, а не якість моделі чи промптів.
use anyhow::{Context, Result, ensure};
use rust_local_agent::{
    agent, build,
    config::Config,
    console::{self, Event},
    design,
    llm::{Chat, Model, Stats},
    plan,
};
use std::{cell::RefCell, collections::VecDeque, fs, io::Write, path::PathBuf};

/// Правильний код із тестом.
const GOOD: &str = r#"fn sum(a: i32, b: i32) -> i32 {
    a + b
}

fn main() {
    println!("{}", sum(2, 3));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds() {
        assert_eq!(sum(2, 3), 5);
    }
}
"#;

/// Що агент надіслав «моделі».
struct Request {
    user: String,
    /// Рядок `call ::= ...` граматики: які інструменти дозволені на цьому кроці.
    allowed: String,
}

struct Script {
    answers: RefCell<VecDeque<String>>,
    requests: RefCell<Vec<Request>>,
}

impl Script {
    fn new(answers: &[String]) -> Self {
        Self {
            answers: RefCell::new(answers.iter().cloned().collect()),
            requests: RefCell::new(Vec::new()),
        }
    }
}

impl Model for Script {
    fn count_tokens(&self, system: &str, user: &str) -> usize {
        (system.chars().count() + user.chars().count()) / 4
    }

    fn chat(&self, _: &Config) -> Result<Box<dyn Chat + '_>> {
        Ok(Box::new(Replay(self)))
    }
}

struct Replay<'a>(&'a Script);

impl Chat for Replay<'_> {
    fn pin(&mut self, _: &str) {}

    fn generate(
        &mut self,
        _: &Config,
        _: &str,
        user: &str,
        grammar: Option<&str>,
        out: &mut dyn Write,
    ) -> Result<Stats> {
        let answer = self
            .0
            .answers
            .borrow_mut()
            .pop_front()
            .context("заготовлені відповіді скінчились")?;
        let allowed = grammar
            .and_then(|g| g.lines().find(|l| l.starts_with("call ::=")))
            .unwrap_or_default()
            .to_owned();
        // Справжня модель не може відповісти всупереч граматиці, тож і заглушка теж.
        // Обірвану відповідь і відповіді `plan`/`design` (без `tool`) не перевіряємо.
        if let Ok(json) = serde_json::from_str::<serde_json::Value>(&answer)
            && let Some(tool) = json["tool"].as_str()
        {
            let rule = tool.split('_').next().unwrap_or_default();
            ensure!(
                allowed.split_whitespace().any(|word| word == rule),
                "граматика забороняє {tool}: {allowed}"
            );
        }
        self.0.requests.borrow_mut().push(Request {
            user: user.to_owned(),
            allowed,
        });
        out.write_all(answer.as_bytes())?;
        Ok(Stats::default())
    }
}

/// Тимчасовий порожній проєкт cargo, що прибирається після тесту.
struct Project(PathBuf);

impl Project {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("scripted-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"scripted\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        )
        .unwrap();
        fs::write(dir.join("src/main.rs"), "fn main() {}\n").unwrap();
        Self(dir)
    }

    /// Запускає `task` із заготовленими відповідями; на всі запитання агента «так».
    fn task(&self, script: &Script) -> String {
        self.task_with(script, "додай функцію суми з тестом")
    }

    fn task_with(&self, script: &Script, text: &str) -> String {
        let summary = agent::run(
            script,
            &Config::default(),
            &self.0,
            text,
            &mut |_| true,
            &[],
        )
        .unwrap();
        assert!(script.answers.borrow().is_empty(), "лишились відповіді");
        summary
    }

    fn code(&self) -> String {
        fs::read_to_string(self.0.join("src/main.rs")).unwrap()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write(content: &str) -> String {
    serde_json::json!({"tool": "write_file", "args": {"path": "src/main.rs", "content": content}})
        .to_string()
}

fn replace(old: &str, new: &str) -> String {
    serde_json::json!({"tool": "replace_in_file", "args": {"path": "src/main.rs", "old": old, "new": new}})
        .to_string()
}

fn done() -> String {
    serde_json::json!({"tool": "done", "args": {"summary": "готово"}}).to_string()
}

#[test]
fn good_code_finishes_in_two_steps() {
    let project = Project::new("good");
    let script = Script::new(&[write(GOOD), done()]);
    let summary = project.task(&script);
    assert!(summary.contains("кроків: 2"), "{summary}");
    assert!(summary.contains("тестів пройшло: 1"), "{summary}");
    let requests = script.requests.borrow();
    // До чистого `test` інструмент `done` недоступний.
    assert!(!requests[0].allowed.contains("done"));
    assert!(requests[1].allowed.contains("done"));
}

/// Вивід агента йде через `console`, а не прямо в stderr: підписник бачить кроки й токени відповіді.
#[test]
fn agent_output_goes_through_the_console_channel() {
    let project = Project::new("console");
    let script = Script::new(&[write(GOOD), done()]);
    let events = console::capture(|| {
        project.task(&script);
    });
    let lines: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            Event::Line(text) => Some(text.as_str()),
            Event::Chunk(_) => None,
        })
        .collect();
    assert!(
        lines.iter().any(|text| text.contains("крок 1/")),
        "{lines:?}"
    );
    let streamed: String = events
        .iter()
        .filter_map(|event| match event {
            Event::Chunk(text) => Some(text.as_str()),
            Event::Line(_) => None,
        })
        .collect();
    assert!(streamed.contains("write_file"), "{streamed}");
}

#[test]
fn report_counts_calls_of_every_plan_step() {
    let project = Project::new("totals");
    let second = GOOD
        .replace(
            "fn main() {",
            "fn double(x: i32) -> i32 {\n    sum(x, x)\n}\n\nfn main() {",
        )
        .replace("sum(2, 3));", "double(2));")
        .replace(
            "    #[test]",
            "    #[test]\n    fn doubles() {\n        assert_eq!(double(2), 4);\n    }\n\n    #[test]",
        );
    let script = Script::new(&[write(GOOD), done(), write(&second), done()]);
    let summary = project.task_with(
        &script,
        "## Кроки\n1. [ ] fn sum(a: i32, b: i32) -> i32 Тест: sum(2, 3) == 5\n2. [ ] fn double(x: i32) -> i32 Тест: double(2) == 4\n",
    );
    assert!(summary.contains("кроків: 4"), "{summary}");
    assert!(summary.contains("змінені файли: src/main.rs"), "{summary}");
}

#[test]
fn failed_test_allows_only_a_point_fix() {
    let project = Project::new("fix");
    let wrong = GOOD.replace("a + b", "a - b");
    let script = Script::new(&[write(&wrong), replace("a - b", "a + b"), done()]);
    project.task(&script);
    assert_eq!(project.code(), GOOD);
    let requests = script.requests.borrow();
    assert!(
        requests[1].user.contains("left: -1"),
        "{}",
        requests[1].user
    );
    assert_eq!(requests[1].allowed.trim(), "call ::= replace");
}

#[test]
fn truncated_answer_is_reported_and_recovered() {
    let project = Project::new("cut");
    let cut = r#"{"tool":"write_file","args":{"path":"src/"#.to_owned();
    let script = Script::new(&[cut, replace("fn main() {}", GOOD), done()]);
    project.task(&script);
    let requests = script.requests.borrow();
    assert!(requests[1].user.contains("JSON неповний"));
    assert_eq!(requests[1].allowed.trim(), "call ::= replace");
}

/// Хибне очікування: код правильний, тест ні. Агент зупиняється й кличе людину,
/// а не вичерпує кроки й не ділить крок.
#[test]
fn repeated_same_assert_stops_and_asks_to_check_the_expectation() {
    let project = Project::new("doubtful");
    let wrong = GOOD.replace("sum(2, 3), 5", "sum(2, 3), 6");
    let script = Script::new(&[
        write(&wrong),
        replace("a + b", "b + a"),
        replace("b + a", "a + b + 0"),
    ]);
    let error = agent::run(
        &script,
        &Config::default(),
        &project.0,
        "додай функцію суми з тестом",
        &mut |_| true,
        &[],
    )
    .unwrap_err();
    assert!(script.answers.borrow().is_empty(), "лишились відповіді");
    let message = format!("{error:#}");
    assert!(message.contains("отримав 5 замість 6"), "{message}");
}

/// Приклади людини звіряються з виводом `cargo run`: `GOOD` друкує `5` на будь-який аргумент.
#[test]
fn human_examples_are_checked_against_program_output() {
    let project = Project::new("samples");
    let script = Script::new(&[write(GOOD), done()]);
    let text = "додай суму [приклад: 2 3 => 5] [приклад: 2 3 => 6]";
    let summary = project.task_with(&script, text);
    assert!(summary.contains("ПРИКЛАДИ"), "{summary}");
    assert!(summary.contains("«2 3»: збіглось"), "{summary}");
    assert!(summary.contains("у виводі немає «6»"), "{summary}");
}

/// `--run` дорівнює входу прикладу: програма запускається один раз, звіт використовується для обох.
#[test]
fn example_equal_to_run_argument_is_not_run_twice() {
    let project = Project::new("samples-once");
    let script = Script::new(&[write(GOOD), done()]);
    let runs = std::cell::Cell::new(0);
    let summary = agent::run(
        &script,
        &Config::default(),
        &project.0,
        "додай суму [приклад: 2 3 => 5]",
        &mut |question: &str| {
            if question.contains("cargo run") {
                runs.set(runs.get() + 1);
            }
            true
        },
        &["2 3".to_owned()],
    )
    .unwrap();
    assert_eq!(runs.get(), 1, "{summary}");
    assert!(summary.contains("«2 3»: збіглось"), "{summary}");
}

/// Завдання записаного прогону: має збігатися з тим, що передавалось у `plan`.
const RECORDED_TASK: &str = "CLI, що рахує голосні та приголосні латинські літери в тексті з аргументу командного рядка, окрема функція для кожного підрахунку. Лише стандартна бібліотека, з тестами [приклад: Hello, World 123 => 3, 7]";

/// Відповіді одного етапу з `tests/fixtures/vowels/<етап>.jsonl`.
fn recorded(stage: &str) -> Script {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(format!("tests/fixtures/vowels/{stage}.jsonl"));
    let answers: Vec<String> = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .lines()
        .map(|line| {
            let json: serde_json::Value = serde_json::from_str(line).unwrap();
            json["answer"].as_str().unwrap().to_owned()
        })
        .collect();
    Script::new(&answers)
}

/// Повний шлях `plan` → `build` → `design` → `task` із записаними відповідями.
#[test]
#[ignore = "спершу запиши відповіді справжньої моделі (AGENT_RECORD)"]
fn replays_recorded_run() {
    let project = Project::new("replay");
    let root = &project.0;
    // `plan` і `build` починають з порожньої теки.
    fs::remove_dir_all(root).unwrap();
    let cfg = Config::default();
    let yes = &mut |_: &str| true;

    let script = recorded("plan");
    let mut planned = None;
    let events = console::capture(|| {
        planned = Some(plan::run(
            &script,
            &cfg,
            RECORDED_TASK,
            &mut std::io::sink(),
        ));
    });
    let draft = planned.unwrap().unwrap();
    // Статистика генерації йде в `console`, а не прямо в stderr.
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Line(text) if text.starts_with("[запит"))),
        "plan: {events:?}"
    );
    assert!(plan::save(root, RECORDED_TASK, &draft, yes).unwrap());
    assert!(
        script.answers.borrow().is_empty(),
        "plan: лишились відповіді"
    );

    assert!(build::prepare(root, yes).unwrap());

    // Без API зовнішніх крейтів design не кличе модель і лишає кроки з plan.
    let script = Script::new(&Vec::<String>::new());
    let mut designed = None;
    let events = console::capture(|| {
        designed = Some(design::run(&script, &cfg, root, &mut *yes).unwrap());
    });
    assert_eq!(designed, Some(false));
    assert!(
        events
            .iter()
            .any(|event| matches!(event, Event::Line(text) if text.contains("design пропущено"))),
        "design: {events:?}"
    );

    let script = recorded("task");
    let task = fs::read_to_string(root.join("AGENT.md")).unwrap();
    let summary = agent::run(
        &script,
        &cfg,
        root,
        task.trim(),
        yes,
        &["Hello, World 123".to_owned()],
    )
    .unwrap();
    assert!(
        script.answers.borrow().is_empty(),
        "task: лишились відповіді"
    );
    // Приклад людини збігся з виводом справжньої програми.
    assert!(
        summary.contains("«Hello, World 123»: збіглось"),
        "{summary}"
    );
}
