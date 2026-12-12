use anyhow::{Result, bail};
use rust_local_agent::{agent, build, config, docs, llm, plan, tools};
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
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cfg = config::Config::load(Path::new("config.toml"))?;
    match args.first().map(String::as_str) {
        Some("plan") if args.len() > 2 => {
            let engine = llm::Engine::load(&cfg)?;
            let root = Path::new(&args[1]);
            let task = args[2..].join(" ");
            // Чернетка JSON іде в stderr: на CPU генерація триває довго.
            let plan = plan::run(&engine, &cfg, &task, &mut std::io::stderr())?;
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
        Some("task") if args.len() > 2 => {
            let engine = llm::Engine::load(&cfg)?;
            let root = Path::new(&args[1]);
            let summary = agent::run(&engine, &cfg, root, &args[2..].join(" "), &mut confirm)?;
            println!("\nГотово: {summary}");
            Ok(())
        }
        Some("chat") if args.len() == 1 => chat(&cfg),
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
            "використання: rust-local-agent plan <тека> <задача> | build <тека> | chat | task <тека> <завдання> | check <тека> | docs <тека> <крейт> <назва>"
        ),
    }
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

/// Усе, крім «y» чи «т», означає відмову.
fn confirm(question: &str) -> bool {
    eprint!("{question} [y/N] ");
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer).is_ok()
        && matches!(answer.trim(), "y" | "Y" | "т" | "Т")
}
