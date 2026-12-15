//! DESIGN, між `build` і `task`: завдання з `AGENT.md` ділиться на кроки-функції за справжнім
//! API залежностей. Модель обирає, які методи з карток викликає кожна функція (граматика
//! пускає лише їх), а код дописує їхні сигнатури в текст кроку. `task` потім виконує по одному.
use crate::{
    agent, api,
    config::Config,
    console::{self, say},
    flow,
    llm::Model,
    plan::Tee,
    samples, steps,
};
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
/// Скільки функцій із завдання код фіксує в кроках (як і в `design.gbnf`).
const MAX_FIXED: usize = 4;
/// Найдовша частина рядка `test:` у граматиці: один оператор або одна умова. Ціла лінія в 240
/// різала тести з `Buffer::empty(..)` посередині (`.symbol() == ">" && buf.cell((0,`), а без
/// меж на оператори модель на `semver1` писала `let mut v_a = ..;` до обриву (480 символів).
const TEST_MAX: usize = 160;
/// Скільки операторів `let ..; f(..);` може стояти перед умовою (`buf`, `menu`, виклик).
const MAX_STMTS: usize = 4;
const DOES_MAX: usize = 240;
/// Опис перед `| struct ..`: 100 символів різали його на `для Menu { item`.
const DOES_BEFORE_STRUCT: usize = 200;

/// Англійською, як і решта промптів: так менше токенів.
const SYSTEM: &str = r#"You are a Rust engineer designing a small program from a task and the REAL API of its crates (cards below). Do not write code. Reply with ONE JSON object, text values short and in Ukrainian:
{"steps":[{"goal":"...","uses":["Type::method"],"test":"..."}]}
1-4 steps done one after another, bottom-up: every step is ONE small function; a task that names a single function is ONE step. goal: starts with its exact Rust signature (fn name(args) -> Type), then in a few words what it does; helpers take and return std types where possible. uses: library methods and fields from the API cards that this function calls (only names from the cards, [] if none). test: an input built by the test itself and the exact expected result of THIS function alone. Early steps are helpers that need nothing later; the last step is the function the task names, built from the helpers. No step for main, tests or dependencies. Use small structs with owned fields (String, u32) instead of tuples, and slices of values (&[Item]), never &[&Item]. The test calls only this function and checks what it returns.
Example for another task (word counter): {"steps":[{"goal":"fn count_words(text: &str) -> usize: рахує слова","uses":[],"test":"count_words(\"a b\") == 2"},{"goal":"fn longest(text: &str) -> Option<String>: найдовше слово","uses":[],"test":"longest(\"aa b\") == Some(\"aa\".to_string())"}]}"#;

/// Коли завдання називає функції, їхні сигнатури фіксує код, а модель пише для кожної лише
/// опис, `uses` і тест рядками, без JSON: в лапках JSON тест із `vec!["a"]` обривався на першій лапці.
const LINE_SYSTEM: &str = r#"You are a Rust engineer designing a small program from a task and the REAL API of its crates (cards below). Do not write function bodies. The functions are fixed: for each `fn` line listed under Functions, reply with exactly these four lines, in the same order:
fn <the signature, copied>
does: what it does in under 100 characters, in Ukrainian, only what the signature says (no return value if the signature has none); a function that draws or writes into a buffer or a list says exactly WHERE and WHAT (for example row y = i of item i, column x = 0) so that a test can check it
uses: at most 3 library methods or fields from the API cards that the body of THIS function really calls, separated by ", " (only names from the cards; no constructor of a type that the signature and the test do not mention), or - if none
test: ONE line of Rust under 300 characters, without a trailing semicolon, that builds its input in the test itself with as few statements as possible (every String value with .to_string(), never a bare literal) and compares the result of THIS function with the exact expected value (the line MUST contain a call of this very function, for example is_newer(..); a test that only calls library methods such as Version::cmp_precedence is rejected), ONE comparison for a function without `->` and at most two joined by && for a function with a result, only about what the does line states (a changed cell or field, never blank cells or other rows); it checks the boundary case the task names (wrap-around, empty input, zero), not a middle value, for example count_words("a b") == 2; a function whose arguments are plain literals (&str, numbers) needs NO `let` at all: call it directly, for example is_newer("2.0.0", "1.0.0") == true && is_newer("1.0.0", "1.0.0") == false; never bind a variable that the comparison does not use and never write the same call twice; a function whose signature has no `->` returns nothing: NEVER use its call as a value (no `f(..).field`, no `f(..) == x`); bind the input first and compare what it changed, for example `let mut v = Counter { total: 0, step: 1 }; add(&mut v); v.total == 1`
When the task names a struct, the does line of the first function ends with ` | struct Name { field: Type, ... }`, for example ` | struct Counter { total: u32, step: u32 }`. Every test builds that struct with a struct literal and exactly these field names (Counter { total: 0, step: 1 }), never as a tuple. When a test reads a cell of a grid or buffer, the position is (x, y) = (column, row): item number i of a vertical list is in row y = i. So with `current: 2` in a struct literal the marked item is item 2 and its cell is (0, 2), never (0, 0): copy the index you put in the struct literal into y (example for another task: Playlist { songs: vec![..], current: 2 } and a marker at buf.cell((0, 2))). The test calls only this function and the types above."#;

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

/// Граматика рядкового формату: сигнатури з завдання вписані буквально, `uses` лише з карток.
/// Назва першої `struct` із завдання: її визначення модель дописує в `does` першої функції.
fn struct_name(task: &str) -> Option<String> {
    let rest = task.split("struct ").nth(1)?;
    let name: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    let first = name.chars().next()?;
    first.is_ascii_uppercase().then_some(name)
}

fn line_grammar(signatures: &[String], names: &[String], structure: Option<&str>) -> String {
    let quote = |text: &str| format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""));
    let mut root: Vec<String> = Vec::new();
    let mut rules: Vec<String> = Vec::new();
    for (i, signature) in signatures.iter().enumerate() {
        root.push(format!("step{i}"));
        // Визначення структури з іменованими полями змушує всі тести будувати її однаково.
        let does = match (i, structure) {
            (0, Some(name)) => format!(
                "text{{1,{DOES_BEFORE_STRUCT}}} {} field (\", \" field){{0,7}} \" }}\"",
                quote(&format!(" | struct {name} {{ "))
            ),
            _ => format!("text{{1,{DOES_MAX}}}"),
        };
        // Функція без `->` перевіряється однією умовою, інакше модель пише по сім умов,
        // половина з них суперечлива; з результатом можна дві.
        let test_rule = if signature.contains("->") {
            "twotest"
        } else {
            "onetest"
        };
        rules.push(format!(
            "step{i} ::= {} \"\\n\" \"does: \" {does} \"\\n\" \"uses: \" uses \"\\n\" \"test: \" {test_rule} \"\\n\"",
            quote(signature)
        ));
    }
    let uses = if names.is_empty() {
        "uses ::= \"-\"".to_owned()
    } else {
        let item: Vec<String> = names.iter().map(|n| quote(n.as_str())).collect();
        format!(
            "uses ::= \"-\" | item (\", \" item){{0,3}}\nitem ::= {}",
            item.join(" | ")
        )
    };
    let mut text = format!(
        "root ::= {}\n{}\ntext ::= [^\\x00-\\x1F]\n{uses}\n",
        root.join(" "),
        rules.join("\n")
    );
    // `&&` і `;` усередині оператора чи умови заборонено: умови з'єднує лише `twotest`, оператори
    // (до `MAX_STMTS`) стоять перед першою умовою і закінчуються на `; `, тож після умови
    // повторити `let .. ;` граматика не дає.
    text.push_str(&format!(
        "onetest ::= tpart\ntwotest ::= tpart (\" && \" cond)?\ntpart ::= stmt{{0,{MAX_STMTS}}} cond\nstmt ::= tchar{{1,{TEST_MAX}}} \"; \"\ncond ::= tchar{{1,{TEST_MAX}}}\ntchar ::= [^\\x00-\\x1F&;] | \"&\" [^&;\\x00-\\x1F]\n"
    ));
    if structure.is_some() {
        text.push_str(
            "field ::= [a-z_] [a-z0-9_]{0,30} \": \" ftype\nftype ::= [A-Za-z0-9_<>&:,' \\[\\]()]{1,40}\n",
        );
    }
    text
}

/// Читає відповідь у рядковому форматі: `fn ...`, `does: ...`, `uses: a, b` чи `-`, `test: ...`.
fn parse_lines(raw: &str) -> Result<Draft> {
    let mut steps: Vec<DraftStep> = Vec::new();
    for line in raw.lines() {
        let line = line.trim_end();
        if line.starts_with("fn ") {
            steps.push(DraftStep {
                goal: line.to_owned(),
                uses: Vec::new(),
                test: String::new(),
            });
        } else if let Some(text) = line.strip_prefix("does: ")
            && let Some(step) = steps.last_mut()
        {
            step.goal = format!("{}: {}", step.goal, text.trim());
        } else if let Some(list) = line.strip_prefix("uses: ")
            && let Some(step) = steps.last_mut()
        {
            step.uses = list
                .split(", ")
                .map(str::trim)
                .filter(|name| !name.is_empty() && *name != "-")
                .map(str::to_owned)
                .collect();
        } else if let Some(text) = line.strip_prefix("test: ")
            && let Some(step) = steps.last_mut()
        {
            step.test = text.trim().to_owned();
        }
    }
    ensure!(
        !steps.is_empty() && steps.iter().all(|s| !s.test.is_empty()),
        "кроки неповні (можливо, перевищено max_tokens)"
    );
    Ok(Draft { steps })
}

/// Ділить текст по комах верхнього рівня: лапки й дужки (за потреби й `<>`) не рвуться.
fn split_top(text: &str, angles: bool) -> Vec<&str> {
    let mut parts: Vec<&str> = Vec::new();
    let (mut depth, mut start, mut quoted, mut escaped, mut previous) =
        (0i32, 0, false, false, ' ');
    for (i, c) in text.char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                quoted = false;
            }
        } else {
            match c {
                '"' => quoted = true,
                '(' | '[' | '{' => depth += 1,
                '<' if angles => depth += 1,
                '>' if previous == '-' => {}
                '>' if angles => depth -= 1,
                ')' | ']' | '}' => depth -= 1,
                ',' if depth == 0 => {
                    parts.push(&text[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        previous = c;
    }
    parts.push(&text[start..]);
    parts
}

/// Де закінчується рядковий літерал, що починається з `"`: індекс після закривної лапки.
fn literal_end(text: &str) -> Option<usize> {
    let mut escaped = false;
    for (i, c) in text.char_indices().skip(1) {
        if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if c == '"' {
            return Some(i + 1);
        }
    }
    None
}

/// Поля першої структури в тексті: `struct Menu { items: Vec<String>, index: usize }`.
fn struct_fields(text: &str) -> Vec<(String, String)> {
    let Some(at) = text.find("struct ") else {
        return Vec::new();
    };
    let rest = &text[at..];
    let Some(open) = rest.find('{') else {
        return Vec::new();
    };
    let mut depth = 0i32;
    let mut close = None;
    for (i, c) in rest[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(open + i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(close) = close else {
        return Vec::new();
    };
    split_top(&rest[open + 1..close], true)
        .into_iter()
        .filter_map(|field| {
            let (name, ty) = field
                .trim()
                .strip_prefix("pub ")
                .unwrap_or(field.trim())
                .split_once(':')?;
            let name = name.trim();
            (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
                .then(|| (name.to_owned(), ty.split_whitespace().collect::<String>()))
        })
        .collect()
}

/// Голі літерали `"a"` у переліку елементів стають `"a".to_string()`.
fn own_literals(body: &str) -> String {
    split_top(body, false)
        .into_iter()
        .map(|piece| {
            let trimmed = piece.trim();
            if trimmed.starts_with('"') && literal_end(trimmed) == Some(trimmed.len()) {
                let lead = &piece[..piece.len() - piece.trim_start().len()];
                let trail = &piece[piece.trim_end().len()..];
                format!("{lead}{trimmed}.to_string(){trail}")
            } else {
                piece.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// Де закривається `[` у тексті, що йде після нього: індекс відповідної `]`.
fn closing_bracket(text: &str) -> Option<usize> {
    let (mut depth, mut quoted, mut escaped) = (1i32, false, false);
    for (i, c) in text.char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                quoted = false;
            }
        } else {
            match c {
                '"' => quoted = true,
                '[' => depth += 1,
                ']' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Поля `String` і `Vec<String>` у структурному літералі тесту мають власні рядки:
/// `items: vec!["a"]` не збирається, а `vec!["a".to_string()]` так. Типи беруться з
/// оголошення структури, тож це працює для будь-якої структури із завдання.
fn own_strings(test: &str, fields: &[(String, String)]) -> String {
    let mut out = test.to_owned();
    for (name, ty) in fields {
        let list = ty == "Vec<String>";
        if !list && ty != "String" {
            continue;
        }
        let key = format!("{name}: ");
        let mut from = 0;
        while let Some(found) = out[from..].find(&key) {
            let at = from + found;
            let start = at + key.len();
            from = start;
            if out[..at]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                continue;
            }
            if list && out[start..].starts_with("vec![") {
                let inner = start + "vec![".len();
                if let Some(len) = closing_bracket(&out[inner..]) {
                    let fixed = own_literals(&out[inner..inner + len]);
                    out.replace_range(inner..inner + len, &fixed);
                    from = inner + fixed.len();
                }
            } else if !list
                && out[start..].starts_with('"')
                && let Some(len) = literal_end(&out[start..])
            {
                let end = start + len;
                if !out[end..].starts_with('.') {
                    out.insert_str(end, ".to_string()");
                }
                from = end;
            }
        }
    }
    out
}

/// Методи карток з `-> Option<..>`, після яких у тесті одразу йде метод вмісту
/// (`buf.cell((0, 1)).symbol()`), не збираються: перед ним потрібен `.unwrap()`.
/// Методи самого `Option` (`is_some`, `map`, ...) лишаються як є.
fn unwrap_options(test: &str, items: &[(String, String)]) -> String {
    const OWN: [&str; 14] = [
        "unwrap",
        "expect",
        "is_some",
        "is_none",
        "map",
        "and_then",
        "unwrap_or",
        "unwrap_or_else",
        "unwrap_or_default",
        "ok_or",
        "cloned",
        "copied",
        "as_ref",
        "filter",
    ];
    let mut out = test.to_owned();
    for (name, signature) in items {
        let Some((_, method)) = name.rsplit_once("::") else {
            continue;
        };
        if !signature.contains("-> Option<") {
            continue;
        }
        let key = format!(".{method}(");
        let mut from = 0;
        while let Some(found) = out[from..].find(&key) {
            let open = from + found + key.len();
            from = open;
            let Some(end) = closing_paren(&out[open..]) else {
                continue;
            };
            let close = open + end + 1;
            let Some(after) = out[close..].strip_prefix('.') else {
                continue;
            };
            let next: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !next.is_empty() && !OWN.contains(&next.as_str()) {
                out.insert_str(close, ".unwrap()");
                from = close + ".unwrap()".len();
            }
        }
    }
    out
}

/// Рядки `трейт X: fn ...` лишаються, лише якщо завдання називає трейт чи його метод: решта
/// (`Styled`, `CellWidth` біля кожного типу) лише забиває картки й `uses` і заплутує модель.
fn keep_named_traits(cards: &mut String, brief: &str) {
    let words: BTreeSet<&str> = brief
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
        .collect();
    let kept: Vec<&str> = cards
        .lines()
        .filter(|line| {
            let Some(rest) = line.strip_prefix("трейт ") else {
                return true;
            };
            let name = rest.split([' ', ':']).next().unwrap_or_default();
            words.contains(name)
                || line
                    .split("fn ")
                    .skip(1)
                    .any(|part| words.contains(part.split(['(', '<']).next().unwrap_or_default()))
        })
        .collect();
    let mut text = kept.join("\n");
    text.push('\n');
    *cards = text;
}

/// Де закривається `(`, що стоїть перед текстом: індекс відповідної `)`.
fn closing_paren(text: &str) -> Option<usize> {
    let (mut depth, mut quoted, mut escaped) = (1i32, false, false);
    for (i, c) in text.char_indices() {
        if quoted {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                quoted = false;
            }
        } else {
            match c {
                '"' => quoted = true,
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Чому тест не годиться, видно з нього й сигнатури: немає порівняння, або функція без `->`
/// використана як значення (`next(&mut m).index == 2` не збереться). `None`, коли все гаразд.
fn test_flaws(goal: &str, test: &str) -> Option<String> {
    if test == steps::GENERIC_TEST {
        return None;
    }
    if !["==", "!=", "assert"].iter().any(|m| test.contains(m)) {
        return Some("has a test without a comparison with an expected value".to_owned());
    }
    // На `semver1` модель переписала логіку функції всередині тесту (`match (..) { .. => .. }`).
    if test.contains("=>") || test.contains("match ") {
        return Some(
            "re-implements the function inside the test: call it with literal arguments and compare the result".to_owned(),
        );
    }
    let signature = steps::signatures(goal).into_iter().next()?;
    let name = steps::function_names(&signature).next()?.to_owned();
    let key = format!("{name}(");
    // На `semver1` тест перевіряв лише `Version::cmp_precedence` і не викликав саму функцію.
    let called = test.match_indices(&key).any(|(at, _)| {
        !test[..at]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
    });
    if !called {
        return Some(format!(
            "never calls `{name}`: the test must call `{name}(..)` itself and compare ITS result, not a library method"
        ));
    }
    if signature.contains("->") {
        return None;
    }
    let mut from = 0;
    while let Some(found) = test[from..].find(&key) {
        let at = from + found;
        from = at + key.len();
        if test[..at]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            continue;
        }
        let Some(end) = closing_paren(&test[from..]) else {
            continue;
        };
        let after = test[from + end + 1..].trim_start();
        if after.starts_with(['.', '=', '!']) {
            return Some(format!(
                "uses the result of `{name}`, which returns nothing: bind the input with `let mut v = ...;`, call `{name}(&mut v);`, then compare the field it changed"
            ));
        }
    }
    None
}

/// Сигнатура з параметрами й результатом лише з простих типів: тест із літералів не потребує
/// карток API, тож тест із `plan` (з прикладами людини) кращий за тест від `design`.
fn plain_signature(signature: &str) -> bool {
    const PLAIN: [&str; 16] = [
        "&str", "String", "bool", "char", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64",
        "usize", "isize", "f32", "f64",
    ];
    let Some(open) = signature.find('(') else {
        return false;
    };
    let Some(close) = closing_paren(&signature[open + 1..]) else {
        return false;
    };
    let params = &signature[open + 1..open + 1 + close];
    let simple = split_top(params, true)
        .iter()
        .filter(|p| !p.trim().is_empty())
        .all(|p| PLAIN.contains(&p.rsplit(':').next().unwrap_or_default().trim()));
    let result = signature[open + 1 + close + 1..]
        .trim()
        .strip_prefix("->")
        .map(str::trim);
    simple && result.is_some_and(|ty| PLAIN.contains(&ty))
}

/// Кроки, які треба скласти знову: обірвані й, у рядковому форматі, з хибним тестом.
fn problems(draft: &Draft, line_mode: bool) -> Vec<(usize, String)> {
    let mut broken = steps::broken(draft.steps.iter().map(|s| (&*s.goal, &*s.test)));
    if line_mode {
        for (i, step) in draft.steps.iter().enumerate() {
            if broken.iter().any(|(n, _)| *n == i + 1) {
                continue;
            }
            if let Some(why) = test_flaws(&step.goal, &step.test) {
                broken.push((i + 1, why));
            }
        }
    }
    broken
}

/// Крок, чий тест лишився обірваним, бере цілий тест тієї ж функції з попередніх спроб.
fn rescue(draft: &mut Draft, earlier: &[Draft], strict: bool) {
    let bad = |step: &DraftStep| {
        steps::unfinished(&step.test) || (strict && test_flaws(&step.goal, &step.test).is_some())
    };
    for step in &mut draft.steps {
        if !bad(step) {
            continue;
        }
        let name = first_name(&step.goal);
        let whole = earlier
            .iter()
            .flat_map(|d| &d.steps)
            .find(|s| first_name(&s.goal) == name && !s.test.is_empty() && !bad(s));
        if let Some(whole) = whole {
            step.test = whole.test.clone();
        }
    }
}

/// Підказка для повторного запиту в рядковому форматі. Без «менше 100 символів» і «жодного
/// JSON»: після них модель кидала `.to_string()`, а тест усе одно обривався.
fn line_retry_note(broken: &[(usize, String)]) -> String {
    let list: Vec<String> = broken
        .iter()
        .map(|(number, reason)| format!("function {number} {reason}"))
        .collect();
    format!(
        "\n\nYOUR PREVIOUS ANSWER WAS REJECTED ({}). Keep the same four-line format and the same fn lines. Write the test line again as ONE complete expression under 300 characters with all brackets and quotes closed: fewer statements, ONE comparison (two joined by && only for a function with a result). Keep .to_string() on every String value and the struct field names of the does line.",
        list.join("; ")
    )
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

/// Методи, названі в завданні як `Type::method`, мають бути в картці, навіть якщо відбір їх
/// відсіяв: інакше модель не побачить їхньої сигнатури й візьме інший спосіб.
fn pin_named_methods(cards: &mut String, sources: &[(std::path::PathBuf, String)], brief: &str) {
    for word in brief.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':')) {
        let Some((kind, method)) = word.trim_matches(':').split_once("::") else {
            continue;
        };
        if !kind.starts_with(|c: char| c.is_ascii_uppercase())
            || !method.starts_with(|c: char| c.is_ascii_lowercase())
            || method.contains(':')
        {
            continue;
        }
        let header = format!("## {kind}\n");
        let Some(at) = cards.find(&header) else {
            continue;
        };
        let start = at + header.len();
        let end = cards[start..]
            .find("\n## ")
            .map_or(cards.len(), |i| start + i + 1);
        let (plain, generic) = (format!("fn {method}("), format!("fn {method}<"));
        let present = cards[start..end].contains(&plain) || cards[start..end].contains(&generic);
        if present {
            continue;
        }
        let Some(line) = crate::docs::members(sources, kind)
            .into_iter()
            .find(|m| m.contains(&plain) || m.contains(&generic))
        else {
            continue;
        };
        let mut at = end;
        if end == cards.len() && !cards.ends_with('\n') {
            cards.push('\n');
            at = cards.len();
        }
        cards.insert_str(at, &format!("{line}\n"));
    }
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
    pin_named_methods(&mut cards, &sources, brief);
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
    keep_named_traits(&mut cards, brief);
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

/// Лише переноси й табуляції стають пробілами: подвійний пробіл усередині літерала
/// (`"  "`) має лишитись, а `one_line` його стискає.
fn flat(text: &str) -> String {
    text.replace(['\n', '\r', '\t'], " ").trim().to_owned()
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
                let signature = signature.trim_end_matches([',', ' ']).to_owned();
                if !signatures.contains(&signature) {
                    signatures.push(signature);
                }
            }
        }
        let goal = flat(&step.goal);
        out.push_str(&format!("{}. [ ] {goal}", i + 1));
        if !goal.ends_with(['.', '!', '?', ';']) {
            out.push('.');
        }
        if !signatures.is_empty() {
            out.push_str(&format!(" Використай з API: {}.", signatures.join("; ")));
        }
        out.push_str(&format!(" Тест: {}\n", flat(&step.test)));
    }
    Ok(out)
}

/// Ціль без дописаного кодом: сигнатур API, вимоги до `main` і прикладів людини.
fn clean_goal(goal: &str) -> String {
    let end = [" Використай з API:", MAIN_NOTE, " Приклад: з аргументом"]
        .iter()
        .filter_map(|mark| goal.find(*mark))
        .min()
        .unwrap_or(goal.len());
    goal[..end].trim().to_owned()
}

/// Ціль і тест кроку, як їх записали `plan` чи попередній `design`: `ціль Тест: тест`.
fn split_old(body: &str) -> (String, String) {
    let (goal, test) = body.rsplit_once(" Тест: ").unwrap_or((body, ""));
    (clean_goal(goal), test.trim().to_owned())
}

/// Назва першої функції в тексті кроку.
fn first_name(goal: &str) -> Option<String> {
    steps::function_names(goal).next().map(str::to_owned)
}

/// `design` бачить лише завдання, а не кроки плану, тож його тести коротші й гірші за тести плану
/// (в них приклади людини). Для функції, що вже є в плані, лишається тест із плану, а без API
/// з карток ще й ціль із плану. Остання функція плану названа в завданні: без неї мети не досягти.
fn keep_plan_steps(draft: &mut Draft, old: &[(String, String)], restore_goals: bool) {
    for step in &mut draft.steps {
        let Some(name) = first_name(&step.goal) else {
            continue;
        };
        let Some((goal, test)) = old
            .iter()
            .find(|(g, _)| first_name(g).as_deref() == Some(name.as_str()))
        else {
            continue;
        };
        if restore_goals && step.uses.is_empty() && !goal.is_empty() {
            step.goal = goal.clone();
        }
        if !test.is_empty() && test.as_str() != steps::GENERIC_TEST {
            step.test = test.clone();
        }
    }
    if let Some((goal, test)) = old.last()
        && let Some(name) = first_name(goal)
        && !draft
            .steps
            .iter()
            .any(|s| first_name(&s.goal).as_deref() == Some(name.as_str()))
    {
        say!("design загубив останній крок плану `{name}`: повертаю");
        let test = if test.is_empty() {
            steps::GENERIC_TEST.to_owned()
        } else {
            test.clone()
        };
        draft.steps.push(DraftStep {
            goal: goal.clone(),
            uses: Vec::new(),
            test,
        });
    }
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
            Err(error) => say!("увага, API {} не додано: {error:#}", dep.package),
        }
    }
    say!("{cards}");
    let items = api_items(&cards);
    // Без API з карток design нічого не додає до кроків plan, а лише переписує їх гірше.
    if items.is_empty() {
        say!("design пропущено: немає API зовнішніх крейтів, кроки з plan лишаються як є");
        return Ok(false);
    }
    let names: Vec<String> = items.iter().map(|(name, _)| name.clone()).collect();
    let task = brief
        .split("## Завдання")
        .nth(1)
        .and_then(|rest| rest.split("\n## ").next())
        .unwrap_or_default();
    // Функції, названі в завданні, фіксує код; без них лишається вибір кроків моделлю (JSON).
    let sigs: Vec<String> = steps::signatures(task)
        .into_iter()
        .take(MAX_FIXED)
        .collect();
    if !sigs.is_empty() {
        say!("функції із завдання: {}", sigs.len());
    }
    let grammar = grammar(&names);
    let fixed = line_grammar(&sigs, &names, struct_name(task).as_deref());
    let functions = sigs.join("\n");
    // Один контекст на всі запити: спільний початок (завдання й картки) береться з кешу.
    let mut chat = engine.chat(cfg)?;
    // Підказка повтору дописується в кінець: без закріпленого початку знімок кешу
    // перекривався запитом із підказкою, і наступна спроба читала з кешу лише початок.
    let shared = if sigs.is_empty() {
        format!("{brief}\n\n{cards}")
    } else {
        format!("{brief}\n\n{cards}\nFunctions, in this order:\n{functions}\n")
    };
    chat.pin(&shared);
    let from_task = struct_fields(task);
    let fields = (!from_task.is_empty()).then_some(from_task);
    let mut generate = |note: &str| -> Result<Draft> {
        let mut raw = Vec::new();
        let mut screen = console::Writer::default();
        let stats = if sigs.is_empty() {
            let user = format!("{brief}\n\n{cards}{note}");
            let mut out = Tee(&mut raw, &mut screen);
            chat.generate(cfg, SYSTEM, &user, Some(&grammar), &mut out)?
        } else {
            let user =
                format!("{brief}\n\n{cards}\nFunctions, in this order:\n{functions}\n{note}");
            let mut out = Tee(&mut raw, &mut screen);
            chat.generate(cfg, LINE_SYSTEM, &user, Some(&fixed), &mut out)?
        };
        say!("[{stats}]");
        let mut draft: Draft = if sigs.is_empty() {
            serde_json::from_slice(&raw)
                .context("кроки неповні або хибні (можливо, перевищено max_tokens)")?
        } else {
            parse_lines(&String::from_utf8_lossy(&raw))?
        };
        // Поля структури: з завдання, а коли там лише назва, з `| struct ...` у цілях.
        let fields = fields.clone().unwrap_or_else(|| {
            draft
                .steps
                .iter()
                .map(|s| struct_fields(&s.goal))
                .find(|f| !f.is_empty())
                .unwrap_or_default()
        });
        for step in &mut draft.steps {
            steps::trim_stray(&mut step.goal);
            steps::trim_stray(&mut step.test);
            steps::salvage(&mut step.test);
            step.test = unwrap_options(&own_strings(&step.test, &fields), &items);
        }
        Ok(draft)
    };
    let mut draft = generate("")?;
    let mut earlier: Vec<Draft> = Vec::new();
    // Обірваний тест чи ціль нічого не перевіряє: кроки складаються знову з підказкою.
    for _ in 0..steps::MAX_RETRIES {
        let broken = problems(&draft, !sigs.is_empty());
        if broken.is_empty() {
            break;
        }
        say!("кроки з обірваним текстом: {}, складаю знову", broken.len());
        let note = if sigs.is_empty() {
            steps::retry_note(&broken)
        } else {
            line_retry_note(&broken)
        };
        let next = generate(&note)?;
        earlier.push(std::mem::replace(&mut draft, next));
    }
    // Цілий тест із попередньої спроби кращий за загальну заглушку.
    rescue(&mut draft, &earlier, !sigs.is_empty());
    // Хибний тест, який не вдалось замінити, гірший за загальний: агент не зможе його виконати.
    if !sigs.is_empty() {
        for step in &mut draft.steps {
            if test_flaws(&step.goal, &step.test).is_some() {
                step.test = steps::GENERIC_TEST.to_owned();
            }
        }
    }
    // `main` пишеться на останньому кроці (`wants_main`); окремий крок про нього не виконати.
    draft.steps.retain(|step| !steps::about_main(&step.goal));
    for step in &mut draft.steps {
        steps::mend(&mut step.test);
    }
    steps::only_named(&mut draft.steps, task, |s| &s.goal);
    steps::merge_repeats(
        &mut draft.steps,
        |s| &s.goal,
        |first, more| {
            steps::join(&mut first.goal, &mut first.test, &more.goal, &more.test);
            first.uses.extend(more.uses);
        },
    );
    let old: Vec<(String, String)> = agent::split_steps(&text)
        .1
        .iter()
        .map(|(_, body)| split_old(body))
        .collect();
    // Тести з рядкового формату кращі за тести `plan` (той не бачив карток і структури).
    if sigs.is_empty() {
        keep_plan_steps(&mut draft, &old, true);
    } else {
        // Для простих сигнатур і замість заглушки береться тест із плану (приклади людини).
        for step in &mut draft.steps {
            let Some(name) = first_name(&step.goal) else {
                continue;
            };
            let Some((_, test)) = old
                .iter()
                .find(|(g, _)| first_name(g).as_deref() == Some(name.as_str()))
            else {
                continue;
            };
            let plain = steps::signatures(&step.goal)
                .first()
                .is_some_and(|signature| plain_signature(signature));
            if (plain || step.test == steps::GENERIC_TEST)
                && !test.is_empty()
                && test.as_str() != steps::GENERIC_TEST
                && !steps::unfinished(test)
                && test_flaws(&step.goal, test).is_none()
            {
                step.test = test.clone();
            }
        }
    }
    if wants_main(&brief)
        && let Some(last) = draft.steps.last_mut()
    {
        if !last.goal.trim_end().ends_with(['.', '!', '?', ';']) {
            last.goal = format!("{}.", last.goal.trim_end());
        }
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
    if new == text {
        say!("design нічого не змінив у кроках");
        return Ok(false);
    }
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
    fn option_result_gets_unwrap_before_content_method() {
        let items = api_items(CARDS);
        let test = "buf.cell((0, 1)).symbol() == \">\" && buf.cell((0, 0)).is_some()";
        assert_eq!(
            unwrap_options(test, &items),
            "buf.cell((0, 1)).unwrap().symbol() == \">\" && buf.cell((0, 0)).is_some()"
        );
        let done = "buf.cell((0, 1)).unwrap().symbol() == \">\"";
        assert_eq!(unwrap_options(done, &items), done);
    }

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
    fn plan_tests_and_last_step_survive_design() {
        let (goal, test) = split_old(
            "fn f(x: u8) -> u8: подвоює Використай з API: pub fn g() -> u8. Також: main бере аргументи командного рядка, виконує для них ці функції й друкує результат. Тест: f(1) == 2 && f(2) == 4",
        );
        assert_eq!(goal, "fn f(x: u8) -> u8: подвоює");
        assert_eq!(test, "f(1) == 2 && f(2) == 4");
        let old = vec![
            (
                "fn f(x: u8) -> u8: подвоює".to_owned(),
                "f(1) == 2 && f(2) == 4".to_owned(),
            ),
            (
                "fn total(a: u8) -> u8: сума".to_owned(),
                "total(1) == 1".to_owned(),
            ),
        ];
        let mut draft: Draft = serde_json::from_str(
            r#"{"steps":[{"goal":"fn f(x: u8) -> u8: інакше","uses":[],"test":"f(1) == 2"}]}"#,
        )
        .unwrap();
        keep_plan_steps(&mut draft, &old, true);
        assert_eq!(draft.steps.len(), 2);
        assert_eq!(draft.steps[0].goal, "fn f(x: u8) -> u8: подвоює");
        assert_eq!(draft.steps[0].test, "f(1) == 2 && f(2) == 4");
        assert!(draft.steps[1].goal.starts_with("fn total"));
    }

    #[test]
    fn line_grammar_fixes_signatures_and_card_names() {
        let sigs = vec![
            "fn next(menu: &mut Menu)".to_owned(),
            "fn say(t: &str) -> String".to_owned(),
        ];
        let text = line_grammar(&sigs, &["Buffer::cell".to_owned()], None);
        assert!(text.starts_with("root ::= step0 step1\n"), "{text}");
        assert!(
            text.contains(r#"step0 ::= "fn next(menu: &mut Menu)" "\n" "does: ""#),
            "{text}"
        );
        assert!(text.contains(r#"item ::= "Buffer::cell""#), "{text}");
        assert!(line_grammar(&sigs, &[], None).contains(r#"uses ::= "-""#));
        assert!(!text.contains("field ::="));
        let with = line_grammar(&sigs, &[], Some("Counter"));
        assert!(with.contains(r#"" | struct Counter { ""#), "{with}");
        assert!(with.contains("field ::="), "{with}");
        assert_eq!(struct_name("struct Menu має Vec").as_deref(), Some("Menu"));
        assert_eq!(struct_name("без структур"), None);
        assert_eq!(struct_name("struct menu"), None);
    }

    #[test]
    fn methods_named_in_the_task_reach_the_card() {
        let source = "impl Buffer {\n    pub fn cell(&self) -> u8 {\n        0\n    }\n    pub fn set_string(&mut self, x: u16) {\n    }\n}\n";
        let sources = vec![(std::path::PathBuf::from("buffer.rs"), source.to_owned())];
        let mut cards =
            "## Rect\npub fn new() -> Self\n## Buffer\npub fn cell(&self) -> u8\n".to_owned();
        pin_named_methods(
            &mut cards,
            &sources,
            "пиши через Buffer::set_string і Buffer::cell, а не Line::raw",
        );
        assert!(
            cards.contains("fn set_string(&mut self, x: u16)"),
            "{cards}"
        );
        assert_eq!(cards.matches("fn cell").count(), 1, "{cards}");
        assert!(cards.ends_with('\n'), "{cards}");
        assert!(
            cards.find("fn set_string") > cards.find("## Buffer"),
            "{cards}"
        );
    }

    #[test]
    fn reads_steps_from_lines() {
        let raw = "fn next(menu: &mut Menu)\ndoes: наступний пункт\nuses: -\ntest: let mut m = Menu { items: vec![\"a\".to_string()] }; next(&mut m)\nfn render(menu: &Menu, buf: &mut Buffer)\ndoes: малює\nuses: Buffer::cell, Line::raw\ntest: render(&Menu::new(), &mut Buffer::empty(Rect::new(0, 0, 4, 1)))\n";
        let draft = parse_lines(raw).unwrap();
        assert_eq!(draft.steps.len(), 2);
        assert_eq!(
            draft.steps[0].goal,
            "fn next(menu: &mut Menu): наступний пункт"
        );
        assert!(draft.steps[0].uses.is_empty());
        assert!(draft.steps[0].test.contains("vec![\"a\""));
        assert_eq!(draft.steps[1].uses, ["Buffer::cell", "Line::raw"]);
        assert!(parse_lines("fn f()\ndoes: x\nuses: -\n").is_err());
    }

    #[test]
    fn last_step_gets_main_when_task_has_arguments() {
        assert!(wants_main("команди з аргументів командного рядка"));
        assert!(wants_main("Читає Командного Рядка"));
        assert!(!wants_main("лише функція суми"));
    }

    #[test]
    fn reads_struct_fields_with_generics() {
        let fields = struct_fields(
            "| struct Menu { items: Vec<String>, index: usize, map: HashMap<String, u8>, f: fn(u8) -> u8 }",
        );
        assert_eq!(
            fields,
            [
                ("items".to_owned(), "Vec<String>".to_owned()),
                ("index".to_owned(), "usize".to_owned()),
                ("map".to_owned(), "HashMap<String,u8>".to_owned()),
                ("f".to_owned(), "fn(u8)->u8".to_owned()),
            ]
        );
        assert!(struct_fields("struct Menu без полів").is_empty());
        assert!(struct_fields("struct Menu { items: Vec<String>").is_empty());
    }

    #[test]
    fn bare_literals_in_string_fields_become_owned() {
        let fields = struct_fields("struct Menu { items: Vec<String>, title: String, n: usize }");
        let test = "let mut m = Menu { items: vec![\"a\", \"b, c\", \"d\".to_string()], title: \"t\", n: 2 }; next(&mut m); m.n == 0";
        assert_eq!(
            own_strings(test, &fields),
            "let mut m = Menu { items: vec![\"a\".to_string(), \"b, c\".to_string(), \"d\".to_string()], title: \"t\".to_string(), n: 2 }; next(&mut m); m.n == 0"
        );
        // Уже власні рядки, поле з іншою назвою й тест без структури не чіпаються.
        let done = "Menu { items: vec![\"a\".to_string()], title: \"t\".to_string() }";
        assert_eq!(own_strings(done, &fields), done);
        let other = "Menu { subitems: vec![\"a\"] }; count(\"x\") == 1";
        assert_eq!(own_strings(other, &fields), other);
        assert_eq!(own_strings("f(\"a\") == 1", &[]), "f(\"a\") == 1");
    }

    #[test]
    fn traits_stay_only_when_the_task_names_them_or_their_methods() {
        let mut cards = "## Line\npub fn raw() -> Self\nтрейт Styled: fn style(&self) -> Style; fn set_style<S>(self, s: S)\nтрейт Widget (use a::Widget;): fn render(self, area: Rect, buf: &mut Buffer)\nтрейт CellWidth: fn cell_width(&self) -> u16\n".to_owned();
        keep_named_traits(&mut cards, "fn render(menu: &Menu) малює через Rect");
        assert!(
            cards.contains("трейт Widget") && cards.contains("pub fn raw()"),
            "{cards}"
        );
        assert!(
            !cards.contains("Styled") && !cards.contains("CellWidth"),
            "{cards}"
        );
        assert!(cards.ends_with('\n'));
    }

    #[test]
    fn whole_test_from_an_earlier_attempt_beats_a_cut_one() {
        let step = |goal: &str, test: &str| DraftStep {
            goal: goal.to_owned(),
            uses: Vec::new(),
            test: test.to_owned(),
        };
        let mut draft = Draft {
            steps: vec![
                step("fn a(x: u8) -> u8", "a(1) == 2 && a("),
                step("fn b(x: u8) -> u8", "b(1) == 1"),
            ],
        };
        let earlier = vec![Draft {
            steps: vec![
                step("fn b(x: u8) -> u8", "b(2) == 2"),
                step("fn a(x: u8) -> u8", "a(1) == 2"),
            ],
        }];
        rescue(&mut draft, &earlier, true);
        assert_eq!(draft.steps[0].test, "a(1) == 2");
        assert_eq!(draft.steps[1].test, "b(1) == 1");
    }

    #[test]
    fn line_retry_keeps_the_format_and_owned_strings() {
        let note = line_retry_note(&[(3, "ends with «x»".to_owned())]);
        assert!(note.contains("function 3 ends with") && note.contains(".to_string()"));
        assert!(
            !note.contains("JSON") && !note.contains("100 characters"),
            "{note}"
        );
        let grammar = line_grammar(&["fn f()".to_owned()], &[], None);
        assert!(
            grammar.contains(&format!("cond ::= tchar{{1,{TEST_MAX}}}")),
            "{grammar}"
        );
        assert!(
            grammar.contains(&format!("tpart ::= stmt{{0,{MAX_STMTS}}} cond")),
            "{grammar}"
        );
        assert!(grammar.contains("[^\\x00-\\x1F&;]"), "{grammar}");
        assert!(grammar.contains("\"test: \" onetest"), "{grammar}");
        let two = line_grammar(&["fn g() -> u8".to_owned()], &[], None);
        assert!(two.contains("\"test: \" twotest"), "{two}");
    }

    #[test]
    fn tests_that_cannot_compile_or_check_nothing_are_flawed() {
        let unit = "fn next(menu: &mut Menu): збільшує index";
        assert!(test_flaws(unit, "next(&mut Menu { index: 1 }).index == 2").is_some());
        // Тест, що не викликає саму функцію, а лише методи бібліотеки, хибний.
        assert!(test_flaws(unit, "render(&m, &mut Buffer::empty(r)).content[0] == 1").is_some());
        let newer = "fn is_newer(a: &str, b: &str) -> bool: порівнює";
        let library =
            "let v = Version::parse(\"1.0.0\").unwrap(); v.cmp_precedence(&v) == Ordering::Equal";
        assert!(test_flaws(newer, library).is_some());
        let logic = "match (a, b) { (Ok(x), Ok(y)) => x > y, _ => false } && is_newer(\"2\", \"1\") == true";
        assert!(test_flaws(newer, logic).is_some());
        assert!(test_flaws(newer, "is_newer(\"2.0.0\", \"1.0.0\") == true").is_none());
        assert!(test_flaws(unit, "next(&mut Menu { index: 1 })").is_some());
        let ok = "let mut m = Menu { index: 2 }; next(&mut m); m.index == 0";
        assert!(test_flaws(unit, ok).is_none());
        let value = "fn sum(a: i32) -> i32: сума";
        assert!(test_flaws(value, "sum(1) == 1").is_none());
        assert!(test_flaws(value, "sum(1)").is_some());
        assert!(test_flaws(unit, steps::GENERIC_TEST).is_none());
        // Виклик у `let`, а не як значення: гаразд навіть із дужками в аргументі.
        let nested = "let mut m = M { v: vec![(1, 2)] }; next(&mut m); m.v[0].0 == 2";
        assert!(test_flaws(unit, nested).is_none());
    }

    #[test]
    fn plain_signatures_take_the_plan_test() {
        assert!(plain_signature("fn is_newer(a: &str, b: &str) -> bool"));
        assert!(plain_signature("fn litres(time: f64) -> i32"));
        assert!(!plain_signature("fn next(menu: &mut Menu)"));
        assert!(!plain_signature("fn show(m: &Menu) -> String"));
        assert!(!plain_signature("fn all() -> Vec<u8>"));
    }

    #[test]
    fn double_spaces_in_literals_survive_rendering() {
        let draft: Draft = serde_json::from_str(
            r#"{"steps":[{"goal":"fn pad(s: &str) -> String: додає\nпробіли","uses":[],"test":"pad(\"a\") == \"a  \""}]}"#,
        )
        .unwrap();
        let text = render(&draft, &[]).unwrap();
        assert!(text.contains("pad(\"a\") == \"a  \""), "{text}");
        assert!(text.contains("додає пробіли"), "{text}");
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
