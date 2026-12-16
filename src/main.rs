use anyhow::{Context, Result, bail, ensure};
use rust_local_agent::{
    agent, build, config, confirm as ask, console, design, docs, llm, plan, tools, tui,
};
use std::{path::Path, time::Duration};

const CHAT_PROMPT: &str = "Ти інженер Rust. Відповідай українською, коротко і лише на поставлене питання. \
Версії бери тільки з розділу ФАКТИ. Якщо відповіді там немає і ти не впевнений, скажи, що не знаєш. \
Остання версія в інтернеті тобі невідома: ти знаєш лише встановлену.";

fn with_facts(prompt: &str) -> Result<String> {
    Ok(format!(
        "{prompt}\n\nФАКТИ (встановлено на цій машині):\n{}",
        tools::toolchain_facts()?
    ))
}

fn main() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let (yes, run_args) = task_flags(&mut args)?;
    let cfg = config::Config::load(Path::new("config.toml"))?;
    match args.first().map(String::as_str) {
        Some("plan") if args.len() > 2 => {
            let engine = llm::Engine::load(&cfg)?;
            let root = Path::new(&args[1]);
            let task = args[2..].join(" ");
            // Чернетка JSON іде в `console` (stderr): на CPU генерація триває довго.
            let plan = plan::run(&engine, &cfg, &task, &mut console::Writer::default())?;
            print!("\n{plan}");
            if plan.lacks_runtime(&task) {
                println!(
                    "\nУВАГА: код асинхронний, а рантайму (наприклад, tokio) серед крейтів немає."
                );
            }
            if plan::save(root, &task, &plan, &mut confirm)? {
                println!("збережено AGENT.md");
            } else {
                println!("план не збережено");
            }
            Ok(())
        }
        Some("build") if args.len() == 2 => {
            if build::prepare(Path::new(&args[1]), &mut confirm)? {
                println!("проєкт і залежності готові");
            } else {
                println!("зупинено; повторний build продовжить");
            }
            Ok(())
        }
        Some("design") if args.len() == 2 => {
            let engine = llm::Engine::load(&cfg)?;
            if design::run(&engine, &cfg, Path::new(&args[1]), &mut confirm)? {
                println!("кроки записано в AGENT.md");
            } else {
                println!("кроки не записано, AGENT.md без змін");
            }
            Ok(())
        }
        Some("task") if args.len() > 1 => {
            // Завдання читається до моделі: помилка в шляху не повинна чекати завантаження.
            let root = Path::new(&args[1]);
            let task = task_text(root, &args[2..])?;
            let engine = llm::Engine::load(&cfg)?;
            let mut approve = |question: &str| {
                if yes && agent::auto_approves(question) {
                    console::line(format_args!("{question} y (--yes)"));
                    return true;
                }
                confirm(question)
            };
            let summary = agent::run(&engine, &cfg, root, &task, &mut approve, &run_args)?;
            println!("\nГотово: {summary}");
            Ok(())
        }
        Some("chat") if args.len() == 1 => chat(&cfg),
        Some("tui") if args.len() == 1 => {
            // Відправник питань живе, доки відкритий екран; модель прийде в 7.3.
            let (_ask, questions) = ask::channel();
            let events = console::channel();
            let model = cfg.model.file_stem().unwrap_or_default().to_string_lossy();
            let result = tui::run(&model, &events, &questions);
            console::clear_sink();
            Ok(result?)
        }
        Some("docs") if args.len() == 4 => {
            println!(
                "{}",
                docs::lookup(Path::new(&args[1]), &args[2], &args[3], 5)?
            );
            Ok(())
        }
        Some("check") if args.len() == 2 => {
            let out = tools::cargo(
                Path::new(&args[1]),
                &["check", "--all-targets", "--color=never"],
                Duration::from_secs(900),
            )?;
            println!("{}", tools::filter_log(&out.log, 60));
            if !out.success {
                bail!("cargo check не пройшов");
            }
            println!("cargo check: OK");
            Ok(())
        }
        _ => bail!(
            "використання: rust-local-agent plan <тека> <задача> | build <тека> | design <тека> | chat | tui | task [--yes] [--run <аргумент>]... <тека> [завдання | --file шлях] | check <тека> | docs <тека> <крейт> <назва>"
        ),
    }
}

/// `--yes` і `--run X` діють лише для `task` і лише перед текою, щоб не сплутати
/// з текстом завдання. Кожен `--run` додає один аргумент програмі після `done`.
fn task_flags(args: &mut Vec<String>) -> Result<(bool, Vec<String>)> {
    let (mut yes, mut run_args) = (false, Vec::new());
    while args.len() > 1 && args[0] == "task" {
        match args[1].as_str() {
            "--yes" => yes = true,
            "--run" => {
                ensure!(args.len() > 2, "після --run потрібен аргумент");
                run_args.push(args.remove(2));
            }
            _ => break,
        }
        args.remove(1);
    }
    Ok((yes, run_args))
}

/// Без тексту завданням є `<тека>/AGENT.md`, який зберігає `plan`.
/// `--file <шлях>` читає завдання з UTF-8 файлу: PowerShell псує лапки в аргументах.
fn task_text(root: &Path, words: &[String]) -> Result<String> {
    let read = |path: &Path| {
        std::fs::read_to_string(path)
            .with_context(|| format!("не вдалося прочитати {}", path.display()))
    };
    let text = match words {
        [] => read(&root.join("AGENT.md"))?,
        [flag, path] if flag == "--file" => read(Path::new(path))?,
        _ => words.join(" "),
    };
    // PowerShell 5 додає BOM.
    let text = text.trim_start_matches('\u{feff}').trim();
    if text.is_empty() {
        bail!("порожнє завдання");
    }
    Ok(text.to_owned())
}

/// Кожен запит незалежний: історії розмови поки немає.
fn chat(cfg: &config::Config) -> Result<()> {
    let started = std::time::Instant::now();
    let engine = llm::Engine::load(cfg)?;
    eprintln!(
        "модель завантажена за {:.1} с, потоків: {}. Вихід: /exit",
        started.elapsed().as_secs_f64(),
        cfg.threads
    );
    let system = with_facts(CHAT_PROMPT)?;
    let mut session = engine.session(cfg)?;
    let mut line = String::new();
    loop {
        eprint!("> ");
        line.clear();
        if std::io::stdin().read_line(&mut line)? == 0 || line.trim() == "/exit" {
            return Ok(());
        }
        if line.trim().is_empty() {
            continue;
        }
        match session.generate(cfg, &system, line.trim(), None, &mut std::io::stdout()) {
            Ok(stats) => eprintln!("[{stats}]"),
            Err(error) => eprintln!("помилка: {error:#}"),
        }
    }
}

/// Відповідь на питання: `Some(true)` «так», `Some(false)` «ні», `None` незрозуміло.
/// Українська розкладка: клавіша Y дає «н», клавіша N дає «т», тож «н» це «так», а «т» це «ні».
/// Порожня відповідь (Enter) означає «ні».
fn parse_answer(text: &str) -> Option<bool> {
    match text.trim().to_lowercase().as_str() {
        "y" | "yes" | "н" | "так" => Some(true),
        "" | "n" | "no" | "т" | "ні" => Some(false),
        _ => None,
    }
}

/// Питає, доки відповідь не буде зрозумілою; кінець вводу означає «ні».
fn confirm(question: &str) -> bool {
    loop {
        eprint!("{question} [y/N] ");
        let mut answer = String::new();
        match std::io::stdin().read_line(&mut answer) {
            Ok(n) if n > 0 => {}
            _ => return false,
        }
        match parse_answer(&answer) {
            Some(yes) => return yes,
            None => eprintln!("Не зрозумів «{}»: введи y або n.", answer.trim()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answer_understands_both_layouts_and_asks_again_on_noise() {
        for yes in ["y", "Y", " yes\r\n", "н", "Н", "так"] {
            assert_eq!(parse_answer(yes), Some(true), "{yes:?}");
        }
        for no in ["n", "N", "т", "Т", "ні", "", "\n"] {
            assert_eq!(parse_answer(no), Some(false), "{no:?}");
        }
        for unclear in ["yy", "ь", "1", "ок"] {
            assert_eq!(parse_answer(unclear), None, "{unclear:?}");
        }
    }

    #[test]
    fn task_from_file_keeps_quotes() {
        let path = std::env::temp_dir().join(format!("agent-task-{}.txt", std::process::id()));
        std::fs::write(&path, "\u{feff}f(\"a\\n\") == 1\r\n").unwrap();
        let words = ["--file".to_owned(), path.display().to_string()];
        let root = Path::new(".");
        assert_eq!(task_text(root, &words).unwrap(), "f(\"a\\n\") == 1");
        std::fs::remove_file(&path).unwrap();
        assert!(task_text(root, &words).is_err());
        assert_eq!(task_text(root, &["a".into(), "b".into()]).unwrap(), "a b");
    }

    #[test]
    fn task_flags_stop_at_project_dir() {
        let words = |text: &str| text.split(' ').map(str::to_owned).collect::<Vec<_>>();
        let mut args = words("task --run a --yes --run --b dir --yes");
        assert_eq!(task_flags(&mut args).unwrap(), (true, words("a --b")));
        assert_eq!(args, words("task dir --yes"));
        assert!(task_flags(&mut words("task --run")).is_err());
        let mut other = words("chat --yes");
        assert_eq!(task_flags(&mut other).unwrap(), (false, Vec::new()));
    }

    #[test]
    fn task_defaults_to_project_agent_md() {
        let dir = std::env::temp_dir().join(format!("agent-plan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(task_text(&dir, &[]).is_err());
        std::fs::write(dir.join("AGENT.md"), "# план\n").unwrap();
        assert_eq!(task_text(&dir, &[]).unwrap(), "# план");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
