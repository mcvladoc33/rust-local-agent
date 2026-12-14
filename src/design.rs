//! DESIGN, між `build` і `task`: завдання з `AGENT.md` ділиться на кроки-функції за справжнім
//! API залежностей. Модель обирає, які методи з карток викликає кожна функція (граматика
//! пускає лише їх), а код дописує їхні сигнатури в текст кроку. `task` потім виконує по одному.
use crate::{agent, api, config::Config, flow, llm::Model, samples, steps};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

const GRAMMAR: &str = include_str!("design.gbnf");
const MAX_SIGNATURE: usize = 150;
/// Скільки типів додати до карток, коли вони трапляються в полях і результатах.
const MAX_EXTRA_TYPES: usize = 2;

/// Англійською, як і решта промптів: так менше токенів.
const SYSTEM: &str = r#"You are a Rust engineer designing a small program from a task and the REAL API of its crates (cards below). Do not write code. Reply with ONE JSON object, text values short and in Ukrainian:
{"steps":[{"goal":"...","uses":["Type::method"],"test":"..."}]}
1-4 steps done one after another, bottom-up: every step is ONE small function; a task that names a single function is ONE step. goal: starts with its exact Rust signature (fn name(args) -> Type), then in a few words what it does; helpers take and return std types where possible. uses: library methods and fields from the API cards that this function calls (only names from the cards, [] if none). test: an input built by the test itself and the exact expected result of THIS function alone. Early steps are helpers that need nothing later; the last step is the function the task names, built from the helpers. No step for main, tests or dependencies. Use small structs with owned fields (String, u32) instead of tuples, and slices of values (&[Item]), never &[&Item]. The test calls only this function and checks what it returns.
Example for another task (word counter): {"steps":[{"goal":"fn count_words(text: &str) -> usize: рахує слова","uses":[],"test":"count_words(\"a b\") == 2"},{"goal":"fn longest(text: &str) -> Option<String>: найдовше слово","uses":[],"test":"longest(\"aa b\") == Some(\"aa\".to_string())"}]}"#;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Draft {
    steps: Vec<DraftStep>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DraftStep {
    goal: String,
    uses: Vec<String>,
    test: String,
}

/// Граматика, де в `uses` можливі лише назви з карток (`Type::method`, `Type.field`).
fn grammar(names: &[String]) -> String {
    let choices: Vec<String> = names.iter().map(|n| format!(r#""\"{n}\"""#)).collect();
    GRAMMAR
        .lines()
        .map(|line| {
            if choices.is_empty() && line.starts_with("uses ::=") {
                r#"uses ::= "[" ws "]""#.to_owned()
            } else if !choices.is_empty() && line.starts_with("item ::=") {
                format!("item ::= {}", choices.join(" | "))
            } else {
                line.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// Крок для `main` модель не складає (промпт забороняє), а без нього програма нічого не друкує.
const MAIN_NOTE: &str =
    " Також: main бере аргументи командного рядка, виконує для них ці функції й друкує результат.";

/// Завдання передає аргументи командного рядка, тож останній крок має ще й з'єднати все в `main`.
fn wants_main(brief: &str) -> bool {
    let brief = brief.to_lowercase();
    brief.contains("аргумент") || brief.contains("командного рядка")
}

/// Назва й рядок сигнатури кожного методу, поля чи методу трейта з карток.
fn api_items(cards: &str) -> Vec<(String, String)> {
    let mut items: Vec<(String, String)> = Vec::new();
    let mut add = |name: String, signature: &str| {
        let valid = !name.starts_with([':', '.'])
            && !name.ends_with([':', '.'])
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "_:.".contains(c));
        if valid && !items.iter().any(|(n, _)| *n == name) {
            items.push((name, signature.trim().to_owned()));
        }
    };
    let mut owner = String::new();
    for line in cards.lines() {
        if let Some(name) = line.strip_prefix("## ") {
            owner = name.trim().to_owned();
        } else if let Some(rest) = line.strip_prefix("трейт ") {
            let name = rest.split([' ', ':']).next().unwrap_or_default();
            for part in line.split("fn ").skip(1) {
                let method = part.split(['(', '<']).next().unwrap_or_default();
                let signature = format!("{name}::fn {}", part.trim_end_matches([';', ' ']));
                add(format!("{name}::{method}"), &signature);
            }
        } else if let Some(rest) = line.strip_prefix("pub ") {
            let rest = rest.strip_prefix("const ").unwrap_or(rest);
            let signature = line.split(" // ").next().unwrap_or(line);
            if let Some(function) = rest.strip_prefix("fn ") {
                let name = function.split(['(', '<']).next().unwrap_or_default();
                add(format!("{owner}::{name}"), signature);
            } else if let Some((field, _)) = rest.split_once(':') {
                add(format!("{owner}.{}", field.trim()), signature);
            }
        }
    }
    items
}

/// Типи, що трапляються в полях і результатах карток, але самі карток не мають
/// (`Cell` у `-> &[Cell]`): без них з прочитаного результату нічого не зібрати.
fn missing_types(cards: &str, known: &[String]) -> Vec<String> {
    let have: BTreeSet<&str> = cards
        .lines()
        .filter_map(|l| l.strip_prefix("## "))
        .map(str::trim)
        .collect();
    let mut count: BTreeMap<&str, usize> = BTreeMap::new();
    for line in cards.lines() {
        let line = line.split(" // ").next().unwrap_or(line);
        let shown = if let Some((_, output)) = line.split_once("->") {
            output
        } else if line.starts_with("pub ") && !line.contains("fn ") {
            line.split_once(':').map_or("", |(_, field)| field)
        } else {
            continue;
        };
        for word in shown.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if word.starts_with(|c: char| c.is_ascii_uppercase())
                && word != "Self"
                && !have.contains(word)
                && known.iter().any(|k| k == word)
            {
                *count.entry(word).or_default() += 1;
            }
        }
    }
    let mut ranked: Vec<(&str, usize)> = count.into_iter().collect();
    ranked.sort_by_key(|(name, n)| (std::cmp::Reverse(*n), *name));
    ranked
        .into_iter()
        .take(MAX_EXTRA_TYPES)
        .map(|(name, _)| name.to_owned())
        .collect()
}

/// Картки типів із завдання та типів, без яких їхній результат не прочитати.
fn crate_cards(root: &Path, dep: &flow::Dep, brief: &str) -> Result<Option<String>> {
    let sources = api::sources(root, &dep.package)?;
    let known = api::type_names(&sources);
    let named: Vec<&str> = api::mentioned(brief)
        .into_iter()
        .filter(|path| {
            let name = path.rsplit("::").next().unwrap_or("");
            known.iter().any(|k| k == name)
        })
        .collect();
    let Some(mut cards) = api::cards(&sources, &dep.code, &named) else {
        return Ok(None);
    };
    let extra = missing_types(&cards, &known);
    if !extra.is_empty() {
        let extra: Vec<&str> = extra.iter().map(String::as_str).collect();
        if let Some(more) = api::cards(&sources, &dep.code, &extra) {
            for block in more.split("## ").filter(|b| !b.trim().is_empty()) {
                let title = block.lines().next().unwrap_or_default();
                if !cards.contains(&format!("## {title}\n")) {
                    cards.push_str("## ");
                    cards.push_str(block);
                }
            }
        }
    }
    Ok(Some(cards))
}

/// Усе в `AGENT.md` до розділу «## Кроки»: завдання, файли, крейти, критерії.
fn before_steps(text: &str) -> String {
    let lines: Vec<&str> = text
        .lines()
        .take_while(|l| l.trim() != "## Кроки")
        .collect();
    lines.join("\n").trim().to_owned()
}

/// Підміняє розділ «## Кроки»; решта файла лишається.
fn replace_steps(text: &str, steps: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    let mut skipping = false;
    for line in text.lines() {
        if line.trim() == "## Кроки" {
            skipping = true;
            continue;
        }
        if skipping && line.starts_with("## ") {
            skipping = false;
        }
        if !skipping {
            kept.push(line);
        }
    }
    format!("{}\n\n## Кроки\n{steps}", kept.join("\n").trim_end())
}

fn one_line(text: &str, max: usize) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(max)
        .collect()
}

/// Рядки `N. [ ] ціль Використай з API: сигнатури. Тест: ...`, які розбирає `task`.
fn render(draft: &Draft, items: &[(String, String)]) -> Result<String> {
    ensure!(
        !draft.steps.is_empty()
            && draft
                .steps
                .iter()
                .all(|s| !s.goal.trim().is_empty() && !s.test.trim().is_empty()),
        "у проєкті немає кроків із тестами"
    );
    let mut out = String::new();
    for (i, step) in draft.steps.iter().enumerate() {
        let mut signatures: Vec<String> = Vec::new();
        for used in &step.uses {
            if let Some((_, signature)) = items.iter().find(|(name, _)| name == used) {
                let signature = one_line(signature, MAX_SIGNATURE);
                if !signatures.contains(&signature) {
                    signatures.push(signature);
                }
            }
        }
        let goal = one_line(&step.goal, usize::MAX);
        out.push_str(&format!("{}. [ ] {goal}", i + 1));
        if !goal.ends_with(['.', '!', '?', ';']) {
            out.push('.');
        }
        if !signatures.is_empty() {
            out.push_str(&format!(" Використай з API: {}.", signatures.join("; ")));
        }
        out.push_str(&format!(" Тест: {}\n", one_line(&step.test, usize::MAX)));
    }
    Ok(out)
}

/// Записує кроки в `AGENT.md` лише після згоди. `false` означає відмову.
pub fn run(
    engine: &dyn Model,
    cfg: &Config,
    root: &Path,
    confirm: &mut dyn FnMut(&str) -> bool,
) -> Result<bool> {
    let file = agent::resolve(root, "AGENT.md")?;
    let text = fs::read_to_string(&file)
        .with_context(|| format!("немає {}: спершу plan", file.display()))?;
    let manifest = fs::read_to_string(agent::resolve(root, "Cargo.toml")?)
        .context("немає Cargo.toml: спершу build")?;
    let brief = before_steps(&text);

    let mut cards = String::new();
    for dep in flow::dependencies(&manifest) {
        let named = brief
            .split(|c: char| !(c.is_ascii_alphanumeric() || "-_".contains(c)))
            .any(|word| word == dep.package || word == dep.code);
        if !named {
            continue;
        }
        match crate_cards(root, &dep, &brief) {
            Ok(Some(block)) => cards.push_str(&format!("API {}:\n{block}\n", dep.package)),
            Ok(None) => {}
            Err(error) => eprintln!("увага, API {} не додано: {error:#}", dep.package),
        }
    }
    eprintln!("{cards}");
    let items = api_items(&cards);
    let names: Vec<String> = items.iter().map(|(name, _)| name.clone()).collect();

    let grammar = grammar(&names);
    let generate = |note: &str| -> Result<Draft> {
        let user = format!("{brief}\n\n{cards}{note}");
        let mut raw = Vec::new();
        engine
            .chat(cfg)?
            .generate(cfg, SYSTEM, &user, Some(&grammar), &mut raw)?;
        let mut draft: Draft = serde_json::from_slice(&raw)
            .context("кроки неповні або хибні (можливо, перевищено max_tokens)")?;
        for step in &mut draft.steps {
            steps::trim_stray(&mut step.goal);
            steps::trim_stray(&mut step.test);
        }
        Ok(draft)
    };
    let mut draft = generate("")?;
    // Обірваний тест чи ціль нічого не перевіряє: кроки складаються знову з підказкою.
    for _ in 0..steps::MAX_RETRIES {
        let broken = steps::broken(draft.steps.iter().map(|s| (&*s.goal, &*s.test)));
        if broken.is_empty() {
            break;
        }
        eprintln!("кроки з обірваним текстом: {}, складаю знову", broken.len());
        draft = generate(&steps::retry_note(&broken))?;
    }
    // `main` пишеться на останньому кроці (`wants_main`); окремий крок про нього не виконати.
    draft.steps.retain(|step| !steps::about_main(&step.goal));
    for step in &mut draft.steps {
        steps::mend(&mut step.test);
    }
    if wants_main(&brief)
        && let Some(last) = draft.steps.last_mut()
    {
        last.goal.push_str(MAIN_NOTE);
    }
    // Приклади «вхід → вихід» від людини: останній крок знає, що має надрукувати програма.
    let given = samples::parse(&brief);
    if !given.is_empty()
        && let Some(last) = draft.steps.last_mut()
    {
        last.goal.push_str(&samples::note(&given));
    }
    let new = replace_steps(&text, &render(&draft, &items)?);
    let patch = agent::diff("AGENT.md", &text, &new);
    if !confirm(&format!("{patch}\nЗаписати кроки в {}?", file.display())) {
        return Ok(false);
    }
    fs::write(&file, new)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CARDS: &str = "## Buffer\nuse ratatui::buffer::Buffer;\npub area: Rect // The area\npub content: Vec<Cell> // cells\npub fn empty(area: Rect) -> Self\npub const fn area(&self) -> &Rect\npub fn cell<P: Into<Position>>(&self, position: P) -> Option<&Cell>\n## List\nпідказка\npub fn block(mut self, block: Block<'a>) -> Self\nтрейт StatefulWidget (use ratatui::widgets::StatefulWidget;): fn render(self, area: Rect, buf: &mut Buffer, state: &mut Self::State)\n";

    #[test]
    fn reads_methods_fields_and_trait_methods_from_cards() {
        let items = api_items(CARDS);
        let names: Vec<&str> = items.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "Buffer.area",
                "Buffer.content",
                "Buffer::empty",
                "Buffer::area",
                "Buffer::cell",
                "List::block",
                "StatefulWidget::render"
            ]
        );
        let cell = items.iter().find(|(n, _)| n == "Buffer::cell").unwrap();
        assert!(cell.1.starts_with("pub fn cell<P") && !cell.1.contains("//"));
        let field = items.iter().find(|(n, _)| n == "Buffer.area").unwrap();
        assert_eq!(field.1, "pub area: Rect");
        let render = items.iter().find(|(n, _)| n.ends_with("::render")).unwrap();
        assert!(render.1.starts_with("StatefulWidget::fn render(self"));
    }

    #[test]
    fn asks_for_types_that_results_and_fields_need() {
        let known: Vec<String> = ["Buffer", "Cell", "Rect", "List", "Block"]
            .map(String::from)
            .to_vec();
        // `Cell` у двох результатах і полі, `Rect` у двох; `Block` лише параметр.
        assert_eq!(missing_types(CARDS, &known), ["Cell", "Rect"]);
        let with_cell = format!("{CARDS}## Cell\npub fn symbol(&self) -> &str\n");
        assert_eq!(missing_types(&with_cell, &known), ["Rect"]);
    }

    #[test]
    fn grammar_allows_only_card_names() {
        let names = vec!["Buffer::cell".to_owned(), "Cell::symbol".to_owned()];
        let text = grammar(&names);
        assert!(text.contains(r#"item ::= "\"Buffer::cell\"" | "\"Cell::symbol\"""#));
        assert!(!text.contains(r#"item ::= "\"api\"""#));
        let none = grammar(&[]);
        assert!(none.contains(r#"uses ::= "[" ws "]""#));
    }

    #[test]
    fn steps_replace_the_old_section_and_stay_readable_by_task() {
        let items = api_items(CARDS);
        let draft: Draft = serde_json::from_str(
            r#"{"steps":[{"goal":"fn text(b: &Buffer) -> String читає рядки","uses":["Buffer::cell","Buffer::cell","Nope::x"],"test":"text(&Buffer::with_lines([\"ab\"])) == \"ab\""},{"goal":"fn menu() -> String збирає меню.","uses":[],"test":"menu() містить X"}]}"#,
        )
        .unwrap();
        let steps = render(&draft, &items).unwrap();
        assert_eq!(steps.lines().count(), 2);
        assert_eq!(steps.matches("pub fn cell").count(), 1);
        assert!(!steps.contains("Nope"));
        let old = "# AGENT.md\n\n## Завдання\nt\n\n## Кроки\n1. [ ] старий Тест: x\n\n## Далі\nя\n";
        let new = replace_steps(old, &steps);
        assert!(!new.contains("старий") && new.contains("## Далі") && new.contains("fn text"));
        let (_, parsed) = agent::split_steps(&new);
        assert_eq!(parsed.len(), 2);
        assert!(parsed[0].1.contains("Використай з API: pub fn cell"));
        assert!(!parsed[1].1.contains("Використай"));
        assert_eq!(before_steps(old), "# AGENT.md\n\n## Завдання\nt");
    }

    #[test]
    fn last_step_gets_main_when_task_has_arguments() {
        assert!(wants_main("команди з аргументів командного рядка"));
        assert!(wants_main("Читає Командного Рядка"));
        assert!(!wants_main("лише функція суми"));
    }

    #[test]
    fn rejects_empty_steps() {
        let draft: Draft = serde_json::from_str(r#"{"steps":[]}"#).unwrap();
        assert!(render(&draft, &[]).is_err());
        let blank: Draft =
            serde_json::from_str(r#"{"steps":[{"goal":"g","uses":[],"test":" "}]}"#).unwrap();
        assert!(render(&blank, &[]).is_err());
    }
}
