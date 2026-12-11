//! Пошук сигнатур у вихідниках саме тієї версії крейта, що в Cargo.lock.
use crate::tools;
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

/// Тека крейта з виводу `cargo metadata`.
pub fn crate_dir(metadata: &str, name: &str) -> Result<(String, PathBuf)> {
    // Попередження cargo можуть стояти поруч із JSON.
    let json = metadata
        .lines()
        .find(|l| l.starts_with('{'))
        .context("cargo metadata не повернув JSON")?;
    let value: serde_json::Value = serde_json::from_str(json)?;
    let package = value["packages"]
        .as_array()
        .context("немає списку packages")?
        .iter()
        .find(|p| p["name"] == name)
        .with_context(|| format!("крейт {name} не є залежністю проєкту"))?;
    let version = package["version"].as_str().context("немає version")?;
    let manifest = package["manifest_path"]
        .as_str()
        .context("немає manifest_path")?;
    let dir = Path::new(manifest)
        .parent()
        .context("хибний manifest_path")?;
    Ok((version.to_owned(), dir.to_owned()))
}

/// Публічні елементи, назва яких містить `query`, разом із doc-коментарями.
pub fn search_source(source: &str, query: &str) -> Vec<String> {
    let query = query.to_lowercase();
    let mut docs: Vec<&str> = Vec::new();
    let mut found = Vec::new();
    let mut lines = source.lines().map(str::trim);
    while let Some(line) = lines.next() {
        if line.starts_with("///") {
            docs.push(line);
            continue;
        }
        if line.starts_with("#[") {
            continue;
        }
        let is_item = [
            "fn ",
            "struct ",
            "enum ",
            "trait ",
            "const fn ",
            "async fn ",
        ]
        .iter()
        .any(|kind| {
            line.strip_prefix("pub ")
                .is_some_and(|r| r.starts_with(kind))
        });
        if is_item {
            let mut signature = line.to_owned();
            while !signature.contains(['{', ';']) {
                let Some(next) = lines.next() else { break };
                signature.push(' ');
                signature.push_str(next);
            }
            let end = signature.find(['{', ';']).unwrap_or(signature.len());
            let signature = signature[..end].trim_end();
            let name = signature
                .split(['(', '<'])
                .next()
                .and_then(|head| head.split_whitespace().last())
                .unwrap_or_default();
            if name.to_lowercase().contains(&query) {
                let skip = docs.len().saturating_sub(12);
                let mut entry = docs[skip..].join("\n");
                if !entry.is_empty() {
                    entry.push('\n');
                }
                entry.push_str(signature);
                found.push(entry);
            }
        }
        docs.clear();
    }
    found
}

fn rust_files(dir: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            rust_files(&entry.path(), files)?;
        } else if kind.is_file() && entry.path().extension().is_some_and(|e| e == "rs") {
            files.push(entry.path());
        }
    }
    Ok(())
}

pub fn lookup(project: &Path, name: &str, query: &str, limit: usize) -> Result<String> {
    let out = tools::cargo(
        project,
        &["metadata", "--format-version=1", "--color=never"],
        Duration::from_secs(300),
    )?;
    ensure!(out.success, "cargo metadata: {}", out.log);
    let (version, dir) = crate_dir(&out.log, name)?;

    let mut files = Vec::new();
    rust_files(&dir.join("src"), &mut files)?;
    files.sort();

    let mut report = format!("{name} {version}\n");
    let mut count = 0;
    for file in files {
        let source = fs::read_to_string(&file)?;
        for entry in search_source(&source, query) {
            if count == limit {
                return Ok(report);
            }
            let shown = file.strip_prefix(&dir).unwrap_or(&file);
            report.push_str(&format!("\n// {}\n{entry}\n", shown.display()));
            count += 1;
        }
    }
    ensure!(count > 0, "у {name} {version} немає `{query}`");
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: &str = "
/// Додає токен.
#[must_use]
pub fn add_token(
    &mut self,
    id: i32,
) -> bool {
    true
}
fn add_private() {}
pub struct Adder<T>(T);
";

    #[test]
    fn finds_multiline_signature_with_docs() {
        let found = search_source(SOURCE, "add_token");
        assert_eq!(found.len(), 1);
        assert!(found[0].starts_with("/// Додає токен.\npub fn add_token("));
        assert!(found[0].ends_with("-> bool"));
    }

    #[test]
    fn skips_private_and_unknown() {
        assert_eq!(search_source(SOURCE, "add").len(), 2);
        assert!(search_source(SOURCE, "invented_method").is_empty());
    }

    #[test]
    fn unknown_crate_is_error() {
        assert!(crate_dir(r#"{"packages":[]}"#, "nope").is_err());
    }

    #[test]
    fn looks_up_real_dependency() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let report = lookup(root, "wait-timeout", "wait_timeout", 5).unwrap();
        assert!(report.contains("fn wait_timeout"));
    }
}
