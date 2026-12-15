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
    let mut deprecated = false;
    let mut lines = source.lines().map(str::trim);
    while let Some(line) = lines.next() {
        if line.starts_with("///") {
            docs.push(line);
            continue;
        }
        if line.starts_with("#[") {
            deprecated |= line.starts_with("#[deprecated");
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
            if !std::mem::take(&mut deprecated) && name.to_lowercase().contains(&query) {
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

/// Приклад тримається сам: кожна змінна, у якої викликають метод, з'являється в ньому
/// ще й не як отримувач (`let x`, `|x|`, `x: T`). Інакше модель копіює приклад разом
/// зі змінною, якої немає (`frame.render(..)` без термінала).
fn self_contained(code: &str) -> bool {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut receivers: HashSet<&str> = HashSet::new();
    let mut bound: HashSet<&str> = HashSet::new();
    for line in code.lines().map(|l| l.split("//").next().unwrap_or(l)) {
        let mut at = 0;
        while let Some(offset) = line[at..].find(ident) {
            let start = at + offset;
            let end = line[start..]
                .find(|c| !ident(c))
                .map_or(line.len(), |i| start + i);
            at = end;
            let (before, word) = (&line[..start], &line[start..end]);
            // Поле чи сегмент шляху (`a.b`, `A::b`), але не межа діапазону `0..b`.
            if (before.ends_with('.') && !before.ends_with("..")) || before.ends_with("::") {
                continue;
            }
            let calls = line[end..].strip_prefix('.').is_some_and(|rest| {
                let after = rest.trim_start_matches(ident);
                after.len() < rest.len() && (after.starts_with('(') || after.starts_with("::<"))
            });
            if !calls {
                bound.insert(word);
            } else if word != "self" && word.starts_with(|c: char| c.is_ascii_lowercase()) {
                receivers.insert(word);
            }
        }
    }
    receivers.is_subset(&bound)
}

/// Приклад, що оголошує власний тип із тією ж назвою (`struct ListState`), показує не крейт:
/// модель копіює з нього чужий тип.
fn redeclares(code: &str, name: &str) -> bool {
    let words: Vec<&str> = code
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
        .collect();
    words.windows(2).any(|pair| {
        matches!(pair[0], "struct" | "enum" | "trait") && pair[1].eq_ignore_ascii_case(name)
    })
}

/// Найкращий приклад із `term`: спершу з опису крейта чи README (`main`),
/// потім із власним `use крейт::` (його можна скопіювати), потім коротший.
fn best_example<'a>(examples: &'a [(bool, String)], krate: &str, term: &str) -> Option<&'a str> {
    let import = format!("use {}::", krate.replace('-', "_"));
    examples
        .iter()
        .filter(|(_, code)| {
            code.chars().count() <= MAX_EXAMPLE
                && uses_word(code, term)
                && self_contained(code)
                && !redeclares(code, term)
        })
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
            *main
                && code.contains(&import)
                && code.chars().count() <= MAX_EXAMPLE
                && self_contained(code)
        })
        .min_by_key(|(_, code)| {
            let common = words(code).intersection(&wanted).count();
            (usize::MAX - common, code.len())
        })
        .map(|(_, code)| code.as_str())
}

/// Приклад, де названі типи вживаються разом (щонайменше два, якщо їх кілька):
/// приклад лише з одним часто показує зовсім інший спосіб використання.
fn joint_example<'a>(examples: &'a [(bool, String)], types: &[&str]) -> Option<&'a str> {
    let used = |code: &str| {
        let kinds = types.iter().map(|t| search_term(t));
        // З урахуванням регістру: пункт меню `New` не є викликом `::new`.
        kinds
            .filter(|t| {
                code.split(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .any(|word| word == *t)
            })
            .count()
    };
    examples
        .iter()
        .map(|(_, code)| code.as_str())
        .filter(|code| {
            code.chars().count() <= MAX_EXAMPLE
                && used(code) >= types.len().min(2)
                && self_contained(code)
                && !types.iter().any(|t| redeclares(code, search_term(t)))
        })
        // Більше типів, потім більше викликів, потім коротший.
        .max_by_key(|code| {
            (
                used(code),
                code.matches('(').count(),
                usize::MAX - code.len(),
            )
        })
}

pub fn type_example(project: &Path, name: &str, types: &[&str]) -> Result<Option<String>> {
    let (_, dir, files) = sources(project, name)?;
    let examples = examples(&dir, &files)?;
    // Для одного типу досить короткого прикладу з описом крейта чи `use`.
    let found = match types {
        [] => None,
        [only] => best_example(&examples, name, search_term(only)),
        _ => joint_example(&examples, types),
    };
    Ok(found.map(str::to_owned))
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

/// Назва з першої пари зворотних лапок після `marker`.
fn quoted<'a>(line: &'a str, marker: &str) -> Option<&'a str> {
    line.split_once(marker)?
        .1
        .split_once('`')
        .map(|(name, _)| name)
}

/// Сигнатури публічних методів з блоків `impl Type` (без реалізацій трейтів).
fn methods(source: &str, kind: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut lines = source.lines();
    while let Some(line) = lines.next() {
        let head = line.trim_start();
        if !(head.starts_with("impl ") || head.starts_with("impl<")) || head.contains(" for ") {
            continue;
        }
        let is_kind = head
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .any(|word| word == kind);
        if !is_kind || head.ends_with('}') {
            continue;
        }
        let closing = format!("{}}}", &line[..line.len() - head.len()]);
        let body: Vec<&str> = lines.by_ref().take_while(|l| *l != closing).collect();
        for entry in search_source(&body.join("\n"), "") {
            let signature = entry.lines().filter(|l| !l.starts_with("///"));
            found.push(signature.collect::<Vec<_>>().join(" "));
        }
    }
    found
}

/// Публічні поля `pub struct Type`: часто потрібне не методом, а полем.
fn fields(source: &str, kind: &str) -> Vec<String> {
    let mut lines = source.lines();
    let opens = |line: &str| {
        line.strip_prefix("pub struct ")
            .and_then(|rest| rest.strip_prefix(kind))
            .is_some_and(|rest| rest.starts_with([' ', '<']) && rest.ends_with('{'))
    };
    if !lines.by_ref().any(opens) {
        return Vec::new();
    }
    lines
        .take_while(|l| *l != "}")
        .map(str::trim)
        .filter(|l| l.starts_with("pub "))
        .map(|l| l.trim_end_matches(',').to_owned())
        .collect()
}

/// Шлях `use krate::...::name` з прикладів у коментарях: так крейт радить імпортувати.
pub fn import_path(sources: &[(PathBuf, String)], krate: &str, name: &str) -> Option<String> {
    let prefix = format!("use {krate}::");
    let mut paths: Vec<String> = Vec::new();
    for line in sources.iter().flat_map(|(_, s)| s.lines()) {
        let line = line.trim_start().trim_start_matches(['/', '!', ' ']);
        let Some(rest) = line.strip_prefix(&prefix) else {
            continue;
        };
        let Some(rest) = rest.strip_suffix(';') else {
            continue;
        };
        // `a::{B, c::D}`: кожен елемент групи з її префіксом.
        let (base, items) = match rest.split_once('{') {
            Some((base, items)) => (base, items.trim_end_matches('}')),
            None => ("", rest),
        };
        for item in items.split(',') {
            let path = format!("{base}{}", item.trim());
            if path == name || path.ends_with(&format!("::{name}")) {
                paths.push(format!("{prefix}{path};"));
            }
        }
    }
    // Найчастіший шлях, за рівності коротший.
    paths
        .iter()
        .min_by_key(|p| {
            let count = paths.iter().filter(|other| other == p).count();
            (usize::MAX - count, p.len(), p.as_str())
        })
        .cloned()
        .or_else(|| reexport_path(sources, krate, name))
}

/// Модуль файла всередині крейта `krate`: `.../demo-1.0.0/src/a/b.rs` це `[a, b]`.
fn module_of(file: &Path, krate: &str) -> Option<Vec<String>> {
    let parts: Vec<String> = file
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    let is_crate = |dir: &str| {
        // Тека в реєстрі це `назва-версія`.
        let version = dir
            .match_indices('-')
            .find(|(i, _)| dir[i + 1..].starts_with(|c: char| c.is_ascii_digit()));
        let name = version.map_or(dir, |(i, _)| &dir[..i]);
        name.replace('-', "_") == krate
    };
    let src = (1..parts.len()).find(|&i| parts[i] == "src" && is_crate(&parts[i - 1]))?;
    let mut module: Vec<String> = parts[src + 1..]
        .iter()
        .map(|p| p.trim_end_matches(".rs").to_owned())
        .collect();
    if module.last().is_some_and(|m| m == "mod") || module == ["lib"] {
        module.pop();
    }
    Some(module)
}

/// Шлях із реекспорту самого крейта (`pub use other::{Name}` у `widgets.rs`):
/// не кожен тип чи трейт має `use` у прикладах.
fn reexport_path(sources: &[(PathBuf, String)], krate: &str, name: &str) -> Option<String> {
    let public = |module: &str| {
        let (file, inline) = (format!("pub mod {module};"), format!("pub mod {module} {{"));
        sources
            .iter()
            .filter(|(path, _)| module_of(path, krate).is_some())
            .flat_map(|(_, text)| text.lines())
            .any(|l| l.trim() == file || l.trim() == inline)
    };
    let mut paths: Vec<Vec<String>> = Vec::new();
    for (file, text) in sources {
        let Some(module) = module_of(file, krate) else {
            continue;
        };
        let mut lines = text.lines();
        while let Some(line) = lines.next() {
            // Лише верхній рівень файла: вкладені блоки мають відступ.
            let Some(rest) = line.strip_prefix("pub use ") else {
                continue;
            };
            let mut statement = rest.to_owned();
            while !statement.contains(';') {
                let Some(next) = lines.next() else { break };
                statement.push_str(next.trim());
            }
            let statement = statement.split(';').next().unwrap_or_default();
            let exported = statement.split(['{', '}', ',']).any(|item| {
                let last = item.rsplit("::").next().unwrap_or(item);
                last.split_whitespace().last() == Some(name)
            });
            if exported && module.iter().all(|m| public(m)) {
                paths.push(module.clone());
            }
        }
    }
    let best = paths
        .into_iter()
        .min_by_key(|m| (m.iter().any(|p| p == "prelude"), m.len()))?;
    let mut path = vec![krate.to_owned()];
    path.extend(best);
    path.push(name.to_owned());
    Some(format!("use {};", path.join("::")))
}

/// Ознака в підказці, що тип власним кодом не створити.
pub const NOT_CONSTRUCTIBLE: &str = "не можна створити у своєму коді";

/// `false` лише для структури без публічних полів, конструкторів, `Default` і `From`.
/// Сумнів трактується як `true`: хибна заборона гірша за відсутню підказку.
fn constructible(sources: &[(PathBuf, String)], kind: &str, members: &[String]) -> bool {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    let braced = sources.iter().flat_map(|(_, text)| text.lines()).any(|l| {
        l.strip_prefix("pub struct ")
            .and_then(|rest| rest.strip_prefix(kind))
            .is_some_and(|rest| !rest.starts_with(ident) && rest.ends_with('{'))
    });
    if !braced || members.iter().any(|m| !m.contains("fn ")) {
        return true;
    }
    let built = members.iter().any(|m| {
        let Some((_, rest)) = m.split_once("fn ") else {
            return false;
        };
        let output = rest.split_once("->").map_or("", |(_, output)| output);
        !rest.contains("self")
            && output
                .split(|c: char| !ident(c))
                .any(|word| word == "Self" || word == kind)
    });
    built
        || sources.iter().any(|(_, text)| {
            let mut derived = false;
            text.lines().map(str::trim).any(|l| {
                if l.starts_with("#[") {
                    derived |= l.contains("derive") && l.contains("Default");
                    return false;
                }
                if l.starts_with("///") {
                    return false;
                }
                let declares = l
                    .strip_prefix("pub struct ")
                    .and_then(|rest| rest.strip_prefix(kind))
                    .is_some_and(|rest| !rest.starts_with(ident));
                let converts = l.starts_with("impl")
                    && (l.contains("Default for ") || l.contains("From<"))
                    && l.split_once(" for ").is_some_and(|(_, target)| {
                        target.split(|c: char| !ident(c)).next() == Some(kind)
                    });
                let found = converts || (declares && derived);
                derived = false;
                found
            })
        })
}

/// Чи стоїть `kind` на початку `rest` окремим словом.
fn starts_with_name(rest: &str, kind: &str) -> bool {
    rest.strip_prefix(kind)
        .is_some_and(|r| !r.starts_with(|c: char| c.is_alphanumeric() || c == '_'))
}

/// Тип має `Default` (derive чи impl): тоді `Type::default()` працює, хоч `new` і немає.
pub fn has_default(sources: &[(PathBuf, String)], kind: &str) -> bool {
    sources.iter().any(|(_, text)| {
        let mut derived = false;
        text.lines().map(str::trim_start).any(|line| {
            if line.starts_with("#[") {
                derived |= line.contains("derive") && line.contains("Default");
                return false;
            }
            if line.starts_with("//") {
                return false;
            }
            let declares = ["pub struct ", "pub enum "].iter().any(|start| {
                line.strip_prefix(start)
                    .is_some_and(|rest| starts_with_name(rest, kind))
            });
            let implemented = line.starts_with("impl")
                && line.split_once(" for ").is_some_and(|(head, target)| {
                    head.ends_with("Default") && starts_with_name(target, kind)
                });
            let found = implemented || (declares && derived);
            derived = false;
            found
        })
    })
}

/// Тексти вихідників крейта та його частин (`ratatui` → `ratatui-core`, ...).
pub fn family(metadata: &str, krate: &str) -> Result<Vec<(PathBuf, String)>> {
    let json = metadata
        .lines()
        .find(|l| l.starts_with('{'))
        .context("cargo metadata не повернув JSON")?;
    let value: serde_json::Value = serde_json::from_str(json)?;
    let mut texts = Vec::new();
    let mut packages: Vec<&serde_json::Value> = value["packages"]
        .as_array()
        .context("немає packages")?
        .iter()
        .collect();
    packages.sort_by_key(|p| p["name"].as_str().unwrap_or_default().replace('-', "_") != krate);
    for package in packages {
        let name = package["name"]
            .as_str()
            .unwrap_or_default()
            .replace('-', "_");
        if name != krate && !name.starts_with(&format!("{krate}_")) {
            continue;
        }
        let manifest = package["manifest_path"].as_str().unwrap_or_default();
        let Some(dir) = Path::new(manifest).parent() else {
            continue;
        };
        let mut files = Vec::new();
        rust_files(&dir.join("src"), &mut files)?;
        files.sort();
        for file in files {
            texts.push((file.clone(), fs::read_to_string(&file)?));
        }
    }
    Ok(texts)
}

/// Публічні поля та власні методи типу.
pub fn members(sources: &[(PathBuf, String)], kind: &str) -> Vec<String> {
    let mut found = Vec::new();
    for (_, text) in sources {
        found.extend(fields(text, kind));
        found.extend(methods(text, kind));
    }
    found
}

pub fn metadata(project: &Path) -> Result<String> {
    let out = tools::cargo(
        project,
        &["metadata", "--format-version=1", "--color=never"],
        Duration::from_secs(300),
    )?;
    ensure!(out.success, "cargo metadata: {}", out.log);
    Ok(out.log)
}

/// Однойменні типи (`buffer::Cell` і `table::Cell`) розрізняє модуль із шляху помилки.
fn type_methods(sources: &[(PathBuf, String)], path: &str) -> Vec<String> {
    let mut modules: Vec<&str> = path.split("::").skip(1).collect();
    let kind = modules.pop().unwrap_or(path);
    let collect = |only_module: bool| -> Vec<String> {
        sources
            .iter()
            .filter(|(file, _)| {
                !only_module
                    || modules.iter().all(|m| {
                        file.components()
                            .any(|c| Path::new(c.as_os_str()).file_stem() == Some(m.as_ref()))
                    })
            })
            .flat_map(|(_, text)| {
                let mut found = fields(text, kind);
                found.extend(methods(text, kind));
                found
            })
            .collect()
    };
    let found = collect(true);
    if found.is_empty() {
        collect(false)
    } else {
        found
    }
}

const MAX_FIELD_DOC: usize = 160;

/// Поле з першим абзацом його коментаря: `Vec<Cell>` не каже, як у ньому лежать дані.
/// Не-поля повертаються без змін.
pub fn with_field_doc(sources: &[(PathBuf, String)], kind: &str, member: &str) -> String {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    if member.contains("fn ") || !member.starts_with("pub ") {
        return member.to_owned();
    }
    for (_, text) in sources {
        let mut lines = text.lines();
        let opens = lines.by_ref().any(|l| {
            l.strip_prefix("pub struct ")
                .and_then(|rest| rest.strip_prefix(kind))
                .is_some_and(|rest| !rest.starts_with(ident))
        });
        if !opens {
            continue;
        }
        let mut doc: Vec<&str> = Vec::new();
        let mut closed = false;
        for line in lines.take_while(|l| *l != "}").map(str::trim) {
            if let Some(comment) = line.strip_prefix("///") {
                closed |= comment.trim().is_empty() && !doc.is_empty();
                if !closed && !comment.trim().is_empty() {
                    doc.push(comment.trim());
                }
                continue;
            }
            if line.starts_with("#[") {
                continue;
            }
            if line.trim_end_matches(',') == member && !doc.is_empty() {
                let text: String = doc.join(" ").chars().take(MAX_FIELD_DOC).collect();
                return format!("{member} // {text}");
            }
            doc.clear();
            closed = false;
        }
    }
    member.to_owned()
}

/// Скільки пов'язаних типів і читань кожного показати.
const MAX_HELD: usize = 2;
const MAX_GETTERS: usize = 6;

/// Типи, які цей тип тримає чи віддає (`content: Vec<Cell>`), та як їх прочитати:
/// без цього модель знає, де лежать дані, але не як їх дістати.
fn held_types(sources: &[(PathBuf, String)], kind: &str, members: &[String]) -> String {
    let mut found: Vec<(&str, usize)> = Vec::new();
    for member in members {
        let output = match member.split_once("fn ") {
            Some((_, rest)) if rest.contains("(&self") => {
                rest.split_once("->").map_or("", |(_, output)| output)
            }
            Some(_) => "",
            None => member.split_once(':').map_or("", |(_, output)| output),
        };
        for word in output.split(|c: char| !(c.is_alphanumeric() || c == '_')) {
            if word.starts_with(|c: char| c.is_ascii_uppercase()) && word != kind && word != "Self"
            {
                match found.iter_mut().find(|f| f.0 == word) {
                    Some(f) => f.1 += 1,
                    None => found.push((word, 1)),
                }
            }
        }
    }
    // Найчастіший тип найімовірніше і є вмістом.
    found.sort_by_key(|f| usize::MAX - f.1);
    found
        .iter()
        .filter_map(|(name, _)| {
            let getters: Vec<String> = type_methods(sources, name)
                .into_iter()
                .filter(|m| m.contains("(&self)") && m.contains("->"))
                .take(MAX_GETTERS)
                .collect();
            (!getters.is_empty()).then(|| format!("Читати `{name}`:\n{}\n", getters.join("\n")))
        })
        .take(MAX_HELD)
        .collect()
}

/// Скільки методів і імпортів показати: контекст моделі малий.
const MAX_METHODS: usize = 16;
const MAX_IMPORTS: usize = 3;

/// Тип і метод з E0599: `no method named .. found for ..` або `the method .. exists
/// for .., but its trait bounds were not satisfied`. Посилання не є частиною типу.
fn missing_method(line: &str) -> Option<(&str, &str)> {
    let (_, rest) = line
        .split_once(" found for ")
        .or_else(|| line.split_once(" exists for "))?;
    let path = quoted(rest, "`")?
        .trim_start_matches('&')
        .trim_start_matches("mut ");
    let path = path.split('<').next().unwrap_or(path);
    let method = quoted(line, "named `").or_else(|| quoted(line, "the method `"));
    Some((path, method.unwrap_or_default()))
}

/// За помилками компілятора дістає з вихідників те, що модель вигадала:
/// справжні методи типу та правильний `use`. Модель сама `docs` тут не кличе.
pub fn error_hints(project: &Path, log: &str, crates: &[String]) -> Result<Option<String>> {
    let mut types: Vec<(Option<String>, &str, &str, &str)> = Vec::new();
    let mut names: Vec<(Option<String>, &str)> = Vec::new();
    for line in log.lines().filter(|l| l.starts_with("error[")) {
        if line.starts_with("error[E0599]") {
            let Some((path, method)) = missing_method(line) else {
                continue;
            };
            // Компілятор пише й голе `Buffer`: тоді тип шукається в усіх залежностях.
            let root = path.split_once("::").map(|(root, _)| root.to_owned());
            let known = root.as_ref().is_none_or(|r| crates.contains(r));
            if known && !types.iter().any(|t| t.1 == path) {
                types.push((root, path, method, "методу"));
            }
        } else if line.starts_with("error[E0609]") {
            let Some(path) = quoted(line, "on type `") else {
                continue;
            };
            let path = path.trim_start_matches('&').trim_start_matches("mut ");
            let path = path.split('<').next().unwrap_or(path);
            let root = path.split_once("::").map(|(root, _)| root.to_owned());
            let field = quoted(line, "no field `").unwrap_or_default();
            let known = root.as_ref().is_none_or(|r| crates.contains(r));
            if known && !types.iter().any(|t| t.1 == path) {
                types.push((root, path, field, "поля"));
            }
        } else if line.contains("cannot find ") || line.starts_with("error[E0432]") {
            let Some(first) = quoted(line, "`") else {
                continue;
            };
            let name = first.rsplit("::").next().unwrap_or(first);
            // `in `ratatui`` називає крейт; `in `widgets`` чи нічого: шукаємо в усіх.
            let root = quoted(line, " in `")
                .or(Some(first))
                .and_then(|p| p.split("::").next())
                .filter(|p| crates.iter().any(|c| c == p));
            // Імпортуємо типи, а не змінні з друкарською помилкою.
            if name.starts_with(char::is_uppercase) && !names.iter().any(|n| n.1 == name) {
                names.push((root.map(str::to_owned), name));
            }
        }
    }
    let suggested = compiler_imports(log);
    if types.is_empty() && names.is_empty() {
        return Ok((!suggested.is_empty())
            .then(|| format!("З ВИХІДНИКІВ КРЕЙТА:\nКомпілятор підказує додати {suggested}\n")));
    }
    let found = metadata(project)?;

    let mut report = String::new();
    if !suggested.is_empty() {
        report.push_str(&format!("Компілятор підказує додати {suggested}\n"));
    }
    for (root, name) in names.iter().take(MAX_IMPORTS) {
        let roots = match root {
            Some(root) => std::slice::from_ref(root),
            None => crates,
        };
        for root in roots {
            if let Some(line) = import_path(&family(&found, root)?, root, name) {
                report.push_str(&format!("`{name}` імпортуй так: {line}\n"));
                break;
            }
        }
    }
    for (root, path, wrong, what) in &types {
        let kind = path.rsplit("::").next().unwrap_or(path);
        let roots = match root {
            Some(root) => std::slice::from_ref(root),
            None => crates,
        };
        let mut all = Vec::new();
        let mut texts = Vec::new();
        for root in roots {
            texts = family(&found, root)?;
            all = type_methods(&texts, path);
            if !all.is_empty() {
                break;
            }
        }
        // `Type::wrong(..)` у типу без конструктора: перелік методів лише заохотить
        // шукати інший спосіб його створити.
        let associated = log
            .lines()
            .any(|l| l.starts_with("error[E0599]") && l.contains("associated") && l.contains(path));
        if associated && !all.is_empty() && !constructible(&texts, kind, &all) {
            report.push_str(&format!(
                "`{kind}` {NOT_CONSTRUCTIBLE}: у крейті немає публічного конструктора. Прибери `{kind}` і зроби це інакше.\n"
            ));
            break;
        }
        // Модель пише `Type::new()` за звичкою: одразу кажемо, чим його замінити.
        if *wrong == "new" && !all.is_empty() && has_default(&texts, kind) {
            report.push_str(&format!(
                "Замість `{kind}::new` пиши `{kind}::default()`.\n"
            ));
        }
        // Поля, потім читання (`&self`): воно потрібне частіше за конструктори й зміни.
        all.sort_by_key(|m| (m.contains("fn "), !m.contains("(&self")));
        all.truncate(MAX_METHODS);
        if !all.is_empty() {
            report.push_str(&format!(
                "У `{kind}` немає {what} `{wrong}`. Є лише такі (і методи трейтів):\n{}\n",
                all.iter()
                    .map(|m| with_field_doc(&texts, kind, m))
                    .collect::<Vec<_>>()
                    .join("\n")
            ));
            report.push_str(&held_types(&texts, kind, &all));
            break;
        }
    }
    Ok((!report.is_empty()).then(|| format!("З ВИХІДНИКІВ КРЕЙТА:\n{report}")))
}

/// `use ...;` із підказок компілятора («trait .. is implemented but not in scope»).
/// Вони стоять нижче за помилку й губляться, коли вивід обрізано.
fn compiler_imports(log: &str) -> String {
    let mut found: Vec<&str> = Vec::new();
    for line in log.lines() {
        let Some((_, rest)) = line.split_once("+ use ") else {
            continue;
        };
        let Some(path) = rest.trim().strip_suffix(';') else {
            continue;
        };
        if found.len() < 3 && !found.contains(&path) {
            found.push(path);
        }
    }
    found
        .iter()
        .map(|path| format!("`use {path};`"))
        .collect::<Vec<_>>()
        .join(", ")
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

    #[test]
    fn lists_only_inherent_methods_of_the_type() {
        let source = "impl Cell {\n    /// Текст.\n    pub fn symbol(&self) -> &str {\n        \"\"\n    }\n    fn hidden(&self) {}\n}\nimpl Default for Cell {\n    pub fn no(&self) {}\n}\nimpl CellGroup {\n    pub fn other(&self) {}\n}\n";
        assert_eq!(methods(source, "Cell"), ["pub fn symbol(&self) -> &str"]);
    }

    #[test]
    fn lists_public_fields() {
        let source = "pub struct Buffer {\n    /// Область.\n    pub area: Rect,\n    hidden: u8,\n    pub content: Vec<Cell>,\n}\npub struct BufferX {\n    pub no: u8,\n}\n";
        assert_eq!(
            fields(source, "Buffer"),
            ["pub area: Rect", "pub content: Vec<Cell>"]
        );
    }

    #[test]
    fn deprecated_items_are_hidden() {
        let source = "#[deprecated(note = \"x\")]\npub fn old() {}\npub fn new() {}\n";
        assert_eq!(search_source(source, ""), ["pub fn new()"]);
    }

    #[test]
    fn example_must_join_the_named_types() {
        let examples = [
            (true, "Paragraph::new(a()).draw(b());".to_owned()),
            (false, "Paragraph::new(x).render(Buffer);".to_owned()),
        ];
        let types = ["x::Buffer", "Paragraph"];
        assert_eq!(
            joint_example(&examples, &types),
            Some(examples[1].1.as_str())
        );
        assert_eq!(joint_example(&examples[..1], &types), None);
        assert_eq!(joint_example(&examples, &["Paragraph", "New"]), None);
    }

    #[test]
    fn finds_default_from_derive_or_impl() {
        let text = "#[derive(Debug, Default)]\n#[non_exhaustive]\npub struct State {}\npub struct Plain;\nimpl Default for Grid<'_> {}\npub struct StateX;\n";
        let sources = [(PathBuf::from("a.rs"), text.to_owned())];
        assert!(has_default(&sources, "State"));
        assert!(has_default(&sources, "Grid"));
        assert!(!has_default(&sources, "Plain"));
        assert!(!has_default(&sources, "StateX"));
    }

    #[test]
    fn example_with_its_own_type_of_the_same_name_is_rejected() {
        let examples = [(
            true,
            "struct State;\nlet s = State; View::new(s);".to_owned(),
        )];
        assert_eq!(joint_example(&examples, &["State", "View"]), None);
        assert!(best_example(&examples, "demo", "State").is_none());
    }

    #[test]
    fn module_picks_between_types_with_the_same_name() {
        let file = |path: &str, method: &str| {
            let code = format!("impl Cell {{\n    pub fn {method}(&self) {{}}\n}}\n");
            (PathBuf::from(path), code)
        };
        let sources = [
            file("src/buffer/cell.rs", "a"),
            file("src/table/cell.rs", "b"),
        ];
        assert_eq!(
            type_methods(&sources, "x::buffer::Cell"),
            ["pub fn a(&self)"]
        );
    }

    #[test]
    fn takes_import_path_from_doc_examples() {
        let sources = [(
            PathBuf::new(),
            "//! use ratatui::layout::{Position, Rect};\n/// use ratatui::layout::Rect;\n/// use ratatui::prelude::Rect;\n".to_owned()),
        ];
        assert_eq!(
            import_path(&sources, "ratatui", "Rect").unwrap(),
            "use ratatui::layout::Rect;"
        );
        assert_eq!(import_path(&sources, "ratatui", "Border"), None);
    }

    #[test]
    fn example_with_unknown_variable_is_rejected() {
        assert!(!self_contained("let a = 1;\nframe.render(a);"));
        assert!(self_contained("let mut s = S::new();\ns.select(1);"));
        assert!(self_contained("run(|frame| {\n    frame.render(1);\n});"));
        assert!(self_contained("for i in 0..v.len() {}\nlet v = 1;"));
        assert!(self_contained(
            "fn f(b: &mut B) {\n    b.draw();\n    self.x.go();\n}"
        ));
    }

    #[test]
    fn import_path_falls_back_to_reexport() {
        let file = |path: &str, text: &str| (PathBuf::from(path), text.to_owned());
        let sources = [
            file(
                "reg/demo-1.0.0/src/lib.rs",
                "pub mod widgets;\npub mod prelude;\n",
            ),
            file(
                "reg/demo-1.0.0/src/prelude.rs",
                "pub use crate::widgets::Draw;\n",
            ),
            file(
                "reg/demo-1.0.0/src/widgets.rs",
                "pub use demo_core::widgets::{\n    Draw, Size as Other,\n};\n",
            ),
            file("reg/demo-core-1.0.0/src/lib.rs", "pub use a::Draw;\n"),
        ];
        assert_eq!(
            import_path(&sources, "demo", "Draw").unwrap(),
            "use demo::widgets::Draw;"
        );
        assert_eq!(import_path(&sources, "demo", "Size"), None);
    }

    #[test]
    fn only_types_without_any_constructor_are_refused() {
        let check = |text: &str| {
            let sources = [(PathBuf::from("a.rs"), text.to_owned())];
            constructible(&sources, "Frame", &members(&sources, "Frame"))
        };
        let frame = "pub struct Frame<'a> {\n    buf: &'a u8,\n}\nimpl Frame<'_> {\n    pub fn area(&self) -> u8 {\n        0\n    }\n}\n";
        assert!(!check(frame));
        assert!(check(&format!("#[derive(Debug, Default)]\n{frame}")));
        assert!(check(&format!("{frame}impl Default for Frame<'_> {{}}\n")));
        let new = frame.replace("area(&self) -> u8", "new() -> Self");
        assert!(check(&new));
        assert!(check("pub struct Frame;\n"));
    }

    #[test]
    fn missing_method_ignores_references() {
        for line in [
            "error[E0599]: no method named `get` found for reference `&a::Cell` in the current scope",
            "error[E0599]: the method `get` exists for mutable reference `&mut a::Cell<'_>`, but its trait bounds were not satisfied",
        ] {
            assert_eq!(missing_method(line), Some(("a::Cell", "get")), "{line}");
        }
    }

    #[test]
    fn field_keeps_the_first_paragraph_of_its_comment() {
        let text = "pub struct Grid {\n    /// Cells, width * height\n    /// of them.\n    ///\n    /// More.\n    pub cells: Vec<u8>,\n    pub bare: u8,\n}\n";
        let sources = [(PathBuf::from("a.rs"), text.to_owned())];
        assert_eq!(
            with_field_doc(&sources, "Grid", "pub cells: Vec<u8>"),
            "pub cells: Vec<u8> // Cells, width * height of them."
        );
        assert_eq!(
            with_field_doc(&sources, "Grid", "pub bare: u8"),
            "pub bare: u8"
        );
    }

    #[test]
    fn shows_how_to_read_what_a_type_holds() {
        let text = "pub struct Grid {\n    pub cells: Vec<Dot>,\n}\npub struct Dot;\nimpl Dot {\n    pub fn symbol(&self) -> &str {\n        \"\"\n    }\n}\n";
        let sources = [(PathBuf::from("a.rs"), text.to_owned())];
        let shown = held_types(&sources, "Grid", &members(&sources, "Grid"));
        assert!(shown.contains("Читати `Dot`"), "{shown}");
        assert!(shown.contains("fn symbol(&self)"), "{shown}");
    }

    #[test]
    fn takes_imports_from_compiler_suggestions() {
        let log = "help: trait `Widget` which provides `render` is implemented but not in scope; perhaps you want to import it\n   |\n 1 + use ratatui::widgets::Widget;\n   |\n";
        assert_eq!(compiler_imports(log), "`use ratatui::widgets::Widget;`");
        assert_eq!(compiler_imports("error: x"), "");
    }

    #[test]
    fn hints_come_from_compiler_errors() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let crates = ["similar".to_owned()];
        let log = "error[E0599]: no method named `diff` found for struct `similar::TextDiff<'a>` in the current scope\nerror[E0433]: cannot find `ChangeTag` in `similar`";
        let hint = error_hints(root, log, &crates).unwrap().unwrap();
        assert!(hint.contains("fn iter_all_changes"), "{hint}");
        assert!(hint.contains("немає методу `diff`"), "{hint}");
        assert!(hint.contains("use similar::ChangeTag;"), "{hint}");
        // Без шляху, як у `found for struct `Buffer``.
        let bare =
            "error[E0599]: no method named `diff` found for struct `TextDiff` in the current scope";
        let hint = error_hints(root, bare, &crates).unwrap().unwrap();
        assert!(hint.contains("fn iter_all_changes"), "{hint}");
        let own = "error[E0425]: cannot find value `x` in this scope";
        assert!(error_hints(root, own, &crates).unwrap().is_none());
    }
}
