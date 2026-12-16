//! BUILD, перший крок: проєкт і залежності за затвердженим `AGENT.md`.
use crate::console::say;
use crate::{agent, tools};
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path, time::Duration};

const TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Debug, PartialEq)]
pub struct Crate {
    pub name: String,
    /// Без версії `cargo add` бере найновішу.
    pub version: Option<String>,
}

/// Features задає код: без них типовий приклад крейта не компілюється.
fn features(name: &str) -> Option<&'static str> {
    match name {
        "tokio" => Some("macros,rt-multi-thread"),
        "reqwest" => Some("json"),
        "serde" | "clap" => Some("derive"),
        _ => None,
    }
}

/// Рядки `- назва версія: пояснення` з розділу «Крейти».
/// Файл редагує людина, а значення стають аргументами `cargo`, тому перевірка сувора.
pub fn read_crates(plan: &str) -> Result<Vec<Crate>> {
    let mut lines = plan.trim_start_matches('\u{feff}').lines().map(str::trim);
    ensure!(
        lines.any(|l| l == "## Крейти"),
        "в AGENT.md немає розділу «## Крейти»"
    );
    let mut crates = Vec::new();
    for line in lines.take_while(|l| !l.starts_with("## ")) {
        if line.is_empty() || line == "Зовнішні не потрібні." {
            continue;
        }
        let bad = || format!("незрозумілий рядок у «Крейти»: {line}");
        let item = line.strip_prefix("- ").with_context(bad)?;
        let mut words = item.split(':').next().unwrap_or(item).split_whitespace();
        let name = words.next().with_context(bad)?;
        let version = words.next();
        ensure!(words.next().is_none(), bad());
        ensure!(
            name.starts_with(|c: char| c.is_ascii_alphabetic())
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_".contains(c)),
            bad()
        );
        if let Some(version) = version {
            ensure!(
                version.starts_with(|c: char| c.is_ascii_digit())
                    && version
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || ".-+".contains(c)),
                bad()
            );
        }
        crates.push(Crate {
            name: name.to_owned(),
            version: version.map(str::to_owned),
        });
    }
    Ok(crates)
}

/// Аргументи `cargo` по порядку.
fn commands(has_manifest: bool, crates: &[Crate]) -> Vec<Vec<String>> {
    let mut all = Vec::new();
    if !has_manifest {
        all.push(
            ["init", "--bin", "--vcs", "none"]
                .map(String::from)
                .to_vec(),
        );
    }
    for item in crates {
        let spec = match &item.version {
            Some(version) => format!("{}@{version}", item.name),
            None => item.name.clone(),
        };
        let mut args = vec!["add".to_owned(), spec];
        if let Some(list) = features(&item.name) {
            args.extend(["--features".to_owned(), list.to_owned()]);
        }
        all.push(args);
    }
    all
}

/// Кожна команда лише після згоди. `false` означає відмову; повторний запуск безпечний.
pub fn prepare(root: &Path, confirm: &mut dyn FnMut(&str) -> bool) -> Result<bool> {
    let missing = || format!("немає {}/AGENT.md: спершу plan", root.display());
    ensure!(root.is_dir(), missing());
    let plan = fs::read_to_string(agent::resolve(root, "AGENT.md")?).with_context(missing)?;
    let crates = read_crates(&plan)?;
    // Посилання назовні дозволило б `cargo add` змінити чужий проєкт.
    let manifest = agent::resolve(root, "Cargo.toml")?;
    for args in commands(manifest.is_file(), &crates) {
        let shown = args.join(" ");
        if !confirm(&format!("Запустити cargo {shown} у {}?", root.display())) {
            return Ok(false);
        }
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = tools::cargo(root, &args, TIMEOUT)?;
        ensure!(out.success, "cargo {shown}: {}", out.log.trim());
        say!("{}", out.log.trim());
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::Plan;
    use std::path::PathBuf;

    fn item(name: &str, version: Option<&str>) -> Crate {
        Crate {
            name: name.into(),
            version: version.map(Into::into),
        }
    }

    fn temp(name: &str, plan: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("agent-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("AGENT.md"), plan).unwrap();
        dir
    }

    #[test]
    fn reads_what_plan_writes() {
        let json = r#"{"files":[{"path":"src/main.rs","purpose":"p"}],"steps":[{"goal":"s","test":"t"}],"crates":[{"name":"serde_json","reason":"a: b"}],"criteria":["c"]}"#;
        let mut plan = Plan::parse(json, &["serde_json"]).unwrap();
        plan.crates[0].version = "1.0.1".into();
        let crates = read_crates(&plan.markdown("## Крейти\n- evil 1")).unwrap();
        assert_eq!(crates, [item("serde_json", Some("1.0.1"))]);
        plan.crates.clear();
        assert!(read_crates(&plan.markdown("t")).unwrap().is_empty());
    }

    #[test]
    fn accepts_hand_edits_but_not_flags() {
        let edited = "\u{feff}## Крейти\r\n- clap\r\n\r\n## Далі\r\n- ні";
        assert_eq!(read_crates(edited).unwrap(), [item("clap", None)]);
        for line in ["- --git x", "- a --path", "- a 1 b", "* a 1", "- a/b 1"] {
            assert!(
                read_crates(&format!("## Крейти\n{line}\n")).is_err(),
                "{line}"
            );
        }
        assert!(read_crates("# без розділу").is_err());
    }

    #[test]
    fn init_only_without_manifest_and_features_from_code() {
        let crates = [item("tokio", Some("1.2.3")), item("log", None)];
        let new = commands(false, &crates);
        assert_eq!(new[0][0], "init");
        assert_eq!(
            new[1],
            ["add", "tokio@1.2.3", "--features", "macros,rt-multi-thread"]
        );
        assert_eq!(new[2], ["add", "log"]);
        assert_eq!(commands(true, &[]).len(), 0);
    }

    #[test]
    fn creates_project_only_after_consent() {
        let dir = temp("build", "## Крейти\nЗовнішні не потрібні.\n");
        assert!(!prepare(&dir, &mut |_| false).unwrap());
        assert!(!dir.join("Cargo.toml").exists());
        assert!(prepare(&dir, &mut |_| true).unwrap());
        assert!(dir.join("Cargo.toml").is_file() && dir.join("src/main.rs").is_file());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "потрібна мережа"]
    fn adds_real_crates_with_features() {
        let plan = "## Крейти\n- tokio 1\n- reqwest 0.13\n- serde 1\n- clap 4\n";
        let dir = temp("add", plan);
        assert!(prepare(&dir, &mut |_| true).unwrap());
        let manifest = fs::read_to_string(dir.join("Cargo.toml")).unwrap();
        for part in ["rt-multi-thread", "json", "derive", "reqwest"] {
            assert!(manifest.contains(part), "{part}: {manifest}");
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
