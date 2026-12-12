//! Дані crates.io через `cargo search` і `cargo info`.
use crate::tools;
use anyhow::{Context, Result, ensure};
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(120);
const LIMIT: &str = "4";
const MAX_DESCRIPTION: usize = 80;

#[derive(Debug, PartialEq)]
pub struct Found {
    pub name: String,
    pub version: String,
    pub description: String,
}

/// Рядки `name = "1.0"    # опис`; все інше (підказки, прогрес) пропускається.
pub fn parse_search(log: &str) -> Vec<Found> {
    log.lines()
        .filter_map(|line| {
            let (name, rest) = line.split_once(" = \"")?;
            let (version, rest) = rest.split_once('"')?;
            // Назва потрапляє в граматику, тож сторонніх символів бути не може.
            let valid = !name.is_empty()
                && name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_".contains(c));
            let description = rest.trim().trim_start_matches('#').trim();
            valid.then(|| Found {
                name: name.to_owned(),
                version: version.to_owned(),
                description: description.chars().take(MAX_DESCRIPTION).collect(),
            })
        })
        .collect()
}

/// Версія з виводу `cargo info`.
pub fn parse_version(log: &str) -> Option<&str> {
    log.lines()
        .find_map(|l| l.strip_prefix("version: "))
        .and_then(|v| v.split_whitespace().next())
}

/// Запуск поза проєктом: інакше `cargo info` покаже версію з його Cargo.lock.
fn run(args: &[&str]) -> Result<String> {
    let out = tools::cargo(&std::env::temp_dir(), args, TIMEOUT)?;
    ensure!(out.success, "cargo {}: {}", args[0], out.log.trim());
    Ok(out.log)
}

pub fn search(query: &str) -> Result<Vec<Found>> {
    let log = run(&["search", "--color=never", "--limit", LIMIT, "--", query])?;
    Ok(parse_search(&log))
}

pub fn latest_version(name: &str) -> Result<String> {
    let log = run(&["info", "--color=never", "--", name])?;
    parse_version(&log)
        .map(str::to_owned)
        .with_context(|| format!("cargo info {name}: немає версії"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_search_lines_only() {
        let log = "clap_lex = \"1.1.2\"    # Minimal parser\nbare = \"0.1.0\"\n\
... and 7021 crates more (use --limit N to see more)\n\
note: to learn more\nbad\"name = \"1.0.0\"\n";
        let found = parse_search(log);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].name, "clap_lex");
        assert_eq!(found[0].version, "1.1.2");
        assert_eq!(found[0].description, "Minimal parser");
        assert_eq!(found[1].description, "");
    }

    #[test]
    #[ignore = "потрібна мережа"]
    fn finds_real_crate() {
        let found = search("clap").unwrap();
        assert!(found.iter().any(|f| f.name == "clap"), "{found:?}");
        assert!(
            latest_version("clap")
                .unwrap()
                .starts_with(char::is_numeric)
        );
    }

    #[test]
    fn reads_version_from_info() {
        let log = "clap #cli\nversion: 4.6.10\nrust-version: 1.85\n";
        assert_eq!(parse_version(log), Some("4.6.10"));
        assert_eq!(parse_version("rust-version: 1.85"), None);
    }
}
