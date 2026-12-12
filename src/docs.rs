//! Пошук сигнатур у вихідниках саме тієї версії крейта, що в Cargo.lock.
use crate::tools;
use anyhow::{Context, Result, ensure};
use std::{
    collections::HashSet,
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

/// Найбільший приклад у символах: контекст малий, а обрізаний приклад гірший за жодний.
const MAX_EXAMPLE: usize = 900;

/// Блоки коду Rust з markdown (doc-коментарі без префікса або README).
/// Приховані рядки doctest (`# ...`) прибираються; `ignore`, `compile_fail`, `text` пропускаються.
pub fn code_blocks(markdown: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    // `None` поза блоком; `Some(None)` у блоці, який не беремо.
    let mut block: Option<Option<Vec<&str>>> = None;
    for line in markdown.lines() {
        if let Some(info) = line.trim_start().strip_prefix("```") {
            match block.take() {
                Some(done) => blocks.extend(done.map(|lines| lines.join("\n"))),
                None => {
                    let rust = info
                        .split(',')
                        .all(|tag| matches!(tag.trim(), "" | "rust" | "no_run" | "should_panic"));
                    block = Some(rust.then(Vec::new));
                }
            }
        } else if let Some(Some(lines)) = block.as_mut() {
            let hidden = line.trim_start() == "#" || line.trim_start().starts_with("# ");
            if !hidden {
                lines.push(line);
            }
        }
    }
    blocks
}

/// Текст doc-коментарів вихідника: окремо `//!` (опис модуля) і `///`.
fn doc_text(source: &str, marker: &str) -> String {
    let mut text = String::new();
    for line in source.lines().map(str::trim_start) {
        match line.strip_prefix(marker) {
            Some(rest) => text.push_str(rest.strip_prefix(' ').unwrap_or(rest)),
            // Кінець коментаря закриває незакритий блок.
            None if text.ends_with("```\n") || text.is_empty() => continue,
            None => {}
        }
        text.push('\n');
    }
    text
}

/// Чи є `term` у коді окремим словом (без урахування регістру).
fn uses_word(code: &str, term: &str) -> bool {
    let term = term.to_lowercase();
    code.split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .any(|word| word.to_lowercase() == term)
}

/// Найкращий приклад із `term`: спершу з опису крейта чи README (`main`),
/// потім із власним `use крейт::` (його можна скопіювати), потім коротший.
fn best_example<'a>(examples: &'a [(bool, String)], krate: &str, term: &str) -> Option<&'a str> {
    let import = format!("use {}::", krate.replace('-', "_"));
    examples
        .iter()
        .filter(|(_, code)| code.chars().count() <= MAX_EXAMPLE && uses_word(code, term))
        .min_by_key(|(main, code)| (!main, !code.contains(&import), code.len()))
        .map(|(_, code)| code.as_str())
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

/// Модель питає `Type::method`, а назви елементів у вихідниках голі: беремо останній сегмент.
pub fn search_term(query: &str) -> &str {
    query.rsplit("::").next().unwrap_or(query).trim()
}

/// Версія, тека й відсортовані `.rs` файли залежності.
fn sources(project: &Path, name: &str) -> Result<(String, PathBuf, Vec<PathBuf>)> {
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
    Ok((version, dir, files))
}

/// Приклади з README та doc-коментарів: (чи це опис крейта, код).
fn examples(dir: &Path, files: &[PathBuf]) -> Result<Vec<(bool, String)>> {
    let mut found = Vec::new();
    if let Ok(readme) = fs::read_to_string(dir.join("README.md")) {
        found.extend(code_blocks(&readme).into_iter().map(|c| (true, c)));
    }
    for file in files {
        let source = fs::read_to_string(file)?;
        let root = *file == dir.join("src").join("lib.rs");
        for (marker, main) in [("//!", root), ("///", false)] {
            let blocks = code_blocks(&doc_text(&source, marker));
            found.extend(blocks.into_iter().map(|c| (main, c)));
        }
    }
    Ok(found)
}

/// Слова тексту, `diff_lines` дає `diff` і `lines`.
fn words(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() > 2)
        .map(str::to_lowercase)
        .collect()
}

/// Приклад опису крейта, найближчий до завдання: більше спільних слів, потім коротший.
fn closest_example<'a>(examples: &'a [(bool, String)], krate: &str, task: &str) -> Option<&'a str> {
    let import = format!("use {}::", krate.replace('-', "_"));
    let mut wanted = words(task);
    // Назва крейта є в кожному прикладі й нічого не каже.
    wanted.remove(&krate.to_lowercase());
    examples
        .iter()
        .filter(|(main, code)| {
            *main && code.contains(&import) && code.chars().count() <= MAX_EXAMPLE
        })
        .min_by_key(|(_, code)| {
            let common = words(code).intersection(&wanted).count();
            (usize::MAX - common, code.len())
        })
        .map(|(_, code)| code.as_str())
}

/// Приклад для крейта, названого в завданні, щоб модель бачила його до першого коду.
pub fn task_example(project: &Path, name: &str, task: &str) -> Result<Option<String>> {
    let (version, dir, files) = sources(project, name)?;
    let examples = examples(&dir, &files)?;
    Ok(closest_example(&examples, name, task)
        .map(|code| format!("ПРИКЛАД з документації {name} {version}:\n```rust\n{code}\n```")))
}

pub fn lookup(project: &Path, name: &str, query: &str, limit: usize) -> Result<String> {
    let wanted = search_term(query);
    ensure!(!wanted.is_empty(), "порожній запит");
    let (version, dir, files) = sources(project, name)?;
    let examples = examples(&dir, &files)?;
    let mut entries = Vec::new();
    for file in files {
        let source = fs::read_to_string(&file)?;
        let shown = file.strip_prefix(&dir).unwrap_or(&file);
        for entry in search_source(&source, wanted) {
            if entries.len() < limit {
                entries.push((shown.display().to_string(), entry));
            }
        }
    }

    let example = best_example(&examples, name, wanted);
    ensure!(
        !entries.is_empty() || example.is_some(),
        "у {name} {version} немає `{query}`. Шукай за назвою без шляху (from_lines, а не TextDiff::from_lines) або іншим словом"
    );
    let mut report = format!("{name} {version}\n");
    if let Some(code) = example {
        report.push_str(&format!(
            "\nПРИКЛАД з документації:\n```rust\n{code}\n```\n"
        ));
    }
    for (file, mut entry) in entries {
        // Поруч із прикладом довгі коментарі лише займають контекст.
        if example.is_some() {
            entry = entry
                .lines()
                .filter(|l| !l.starts_with("///"))
                .collect::<Vec<_>>()
                .join("\n");
        }
        report.push_str(&format!("\n// {file}\n{entry}\n"));
    }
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
    fn path_queries_use_last_segment() {
        assert_eq!(search_term("TextDiff::from_lines"), "from_lines");
        assert_eq!(search_term(" from_lines "), "from_lines");
        assert_eq!(search_term("Foo::"), "");
    }

    #[test]
    fn finds_method_by_type_path() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let report = lookup(root, "similar", "TextDiff::from_lines", 5).unwrap();
        assert!(report.contains("fn from_lines"), "{report}");
        assert!(lookup(root, "similar", "Foo::", 5).is_err());
    }

    #[test]
    fn looks_up_real_dependency() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let report = lookup(root, "wait-timeout", "wait_timeout", 5).unwrap();
        assert!(report.contains("fn wait_timeout"));
    }

    #[test]
    fn takes_only_runnable_rust_blocks() {
        let source = "//! ```\n//! # fn hidden() {\n//! let a = 1;\n//! # }\n//! ```\n//! ```text\n//! no\n//! ```\n/// ```ignore\n/// no\n/// ```\nfn x() {}\n/// ```no_run\n/// #[derive(Debug)]\n/// struct S;\n/// ```\n";
        assert_eq!(code_blocks(&doc_text(source, "//!")), ["let a = 1;"]);
        assert_eq!(
            code_blocks(&doc_text(source, "///")),
            ["#[derive(Debug)]\nstruct S;"]
        );
    }

    #[test]
    fn prefers_complete_crate_level_example() {
        let examples = [
            (false, "use my_lib::Diff;\nDiff::new();".to_owned()),
            (true, "let d: Diff;".to_owned()),
            (
                true,
                "use my_lib::Diff;\nlet d = Diff::new(); d.run();".to_owned(),
            ),
            (true, "DiffOp;".to_owned()),
        ];
        let best = best_example(&examples, "my-lib", "diff").unwrap();
        assert!(best.contains("d.run()"), "{best}");
        assert!(best_example(&examples, "my-lib", "absent").is_none());
        let long = [(true, format!("Diff;{}", "x".repeat(MAX_EXAMPLE)))];
        assert!(best_example(&long, "my-lib", "Diff").is_none());
    }

    #[test]
    fn shows_working_example_for_type() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for query in ["TextDiff", "TextDiff::from_lines"] {
            let report = lookup(root, "similar", query, 3).unwrap();
            for part in ["use similar::", "iter_all_changes()", "change.tag()"] {
                assert!(report.contains(part), "{query}: {report}");
            }
        }
    }

    #[test]
    fn task_picks_the_relevant_crate_example() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let task = "додай функцію diff_lines(a, b) через крейт similar";
        let example = task_example(root, "similar", task).unwrap().unwrap();
        assert!(example.contains("iter_all_changes()"), "{example}");
    }
}
