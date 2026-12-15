//! Чи доходить хоч один `#[test]` до кожної нової чи зміненої функції.
//! Перевірка лише за назвами: що саме тест порівнює, код не знає. Однакові назви
//! в різних `impl` не розрізняються, тож помилка можлива тільки в бік дозволу.
use std::collections::HashSet;

struct Function {
    name: String,
    /// Текст без коментарів і зайвих пробілів: за ним видно, чи функція змінилась.
    code: String,
    /// Лише тіло `{ ... }` без коментарів і зайвих пробілів: за ним видно перейменований тест.
    body: String,
    /// Назви, які тіло викликає чи передає як значення.
    calls: HashSet<String>,
    /// Усі назви тіла: за ними видно, що тест працює з типом.
    words: HashSet<String>,
    test: bool,
    /// Допоміжний код тестів (`#[cfg(test)]`): тестів на нього не треба.
    test_only: bool,
    /// Тип із `impl Trait for Type`: такі методи часто викликаються неявно (`format!`).
    owner: Option<String>,
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Заміняє коментарі (а з `literals` також рядки й символи) пробілами, зберігаючи позиції.
fn blank(source: &str, literals: bool) -> String {
    let bytes = source.as_bytes();
    let mut out = bytes.to_vec();
    let mut i = 0;
    while i < bytes.len() {
        let rest = &bytes[i..];
        let after_ident = source[..floor(source, i)]
            .chars()
            .next_back()
            .is_some_and(is_ident);
        let (end, erase) = if rest.starts_with(b"//") {
            let end = rest.iter().position(|&b| b == b'\n');
            (end.map_or(bytes.len(), |n| i + n), true)
        } else if rest.starts_with(b"/*") {
            (comment_end(bytes, i), true)
        } else if let Some(end) = raw_end(bytes, i).filter(|_| !after_ident) {
            (end, literals)
        } else if rest[0] == b'"' {
            (quoted_end(bytes, i + 1, b'"'), literals)
        } else if rest[0] == b'\'' {
            match char_end(source, i) {
                Some(end) => (end, literals),
                // Час життя `'a`, а не символ.
                None => (i + 1, false),
            }
        } else {
            (i + 1, false)
        };
        if erase {
            for byte in &mut out[i..end] {
                if *byte != b'\n' {
                    *byte = b' ';
                }
            }
        }
        i = end;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Найближча межа символу не далі за `at`.
fn floor(text: &str, mut at: usize) -> usize {
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

/// Блокові коментарі в Rust вкладаються.
fn comment_end(bytes: &[u8], start: usize) -> usize {
    let (mut depth, mut i) = (0usize, start);
    while i < bytes.len() {
        if bytes[i..].starts_with(b"/*") {
            depth += 1;
            i += 2;
        } else if bytes[i..].starts_with(b"*/") {
            depth -= 1;
            i += 2;
            if depth == 0 {
                return i;
            }
        } else {
            i += 1;
        }
    }
    bytes.len()
}

/// Кінець `r"..."`, `r#"..."#`, `br"..."`, якщо він починається тут.
fn raw_end(bytes: &[u8], start: usize) -> Option<usize> {
    let rest = &bytes[start..];
    let prefix = if rest.starts_with(b"br") {
        2
    } else if rest.starts_with(b"r") {
        1
    } else {
        return None;
    };
    let hashes = rest[prefix..].iter().take_while(|&&b| b == b'#').count();
    if rest.get(prefix + hashes) != Some(&b'"') {
        return None;
    }
    let mut closing = vec![b'"'];
    closing.resize(hashes + 1, b'#');
    let body = start + prefix + hashes + 1;
    let found = bytes[body..]
        .windows(closing.len())
        .position(|w| w == closing.as_slice());
    Some(found.map_or(bytes.len(), |n| body + n + closing.len()))
}

fn quoted_end(bytes: &[u8], mut i: usize, quote: u8) -> usize {
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
        } else if bytes[i] == quote {
            return i + 1;
        } else {
            i += 1;
        }
    }
    bytes.len()
}

/// `None`, якщо апостроф починає час життя.
fn char_end(source: &str, start: usize) -> Option<usize> {
    let mut chars = source[start + 1..].chars();
    let first = chars.next()?;
    if first == '\\' {
        return Some(quoted_end(source.as_bytes(), start + 1, b'\''));
    }
    (chars.next() == Some('\'')).then(|| start + 2 + first.len_utf8())
}

/// Позиція після `}`, що закриває `{` на `open`.
fn block_end(code: &str, open: usize) -> usize {
    let mut depth = 0usize;
    for (i, byte) in code.bytes().enumerate().skip(open) {
        if byte == b'{' {
            depth += 1;
        } else if byte == b'}' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return i + 1;
            }
        }
    }
    code.len()
}

/// Скільки разів код поза `#[cfg(test)]` відкидає результат своєї функції: `let _ = f(..)`.
/// Так `dead_code` зникає, а програма нічого з функцією не робить.
pub fn discarded_calls(source: &str) -> usize {
    let mut code = blank(source, true);
    while let Some(at) = code.find("#[cfg(test)]") {
        let end = code[at..]
            .find('{')
            .map_or(code.len(), |open| block_end(&code, at + open));
        code.replace_range(at..end, "");
    }
    code.match_indices("let _")
        .filter(|(at, found)| {
            if code[..*at].chars().next_back().is_some_and(is_ident) {
                return false;
            }
            let rest = &code[at + found.len()..];
            let statement = &rest[..rest.find(';').unwrap_or(rest.len())];
            let Some((_, value)) = statement.split_once('=') else {
                return false;
            };
            let value = value.trim_start();
            let end = value.find(|c| !is_ident(c)).unwrap_or(value.len());
            let (name, after) = value.split_at(end);
            !name.is_empty()
                && (after.starts_with('(') || after.starts_with("::<"))
                && (code.contains(&format!("fn {name}(")) || code.contains(&format!("fn {name}<")))
        })
        .count()
}

/// Слова з їхніми позиціями.
fn words(code: &str) -> Vec<(usize, &str)> {
    let mut all = Vec::new();
    let mut start = None;
    for (i, c) in code.char_indices().chain([(code.len(), ' ')]) {
        match (is_ident(c), start) {
            (true, None) => start = Some(i),
            (false, Some(from)) => {
                all.push((from, &code[from..i]));
                start = None;
            }
            _ => {}
        }
    }
    all
}

/// Виклик `f(..)`, `f::<T>(..)`, шлях `Type::f` чи аргумент `map(f)`.
/// Змінна чи поле з такою самою назвою здебільшого не рахуються.
fn is_call(body: &str, at: usize, word: &str) -> bool {
    let before = body[..at].trim_end();
    let after = body[at + word.len()..].trim_start();
    after.starts_with('(')
        || after.starts_with("::<")
        || before.ends_with("::")
        || (before.ends_with(['(', ',']) && after.starts_with([')', ',']))
}

/// Блоки `impl Trait for Type`: межі та назва типу.
fn trait_impls(code: &str) -> Vec<(usize, usize, String)> {
    let mut all = Vec::new();
    for (at, word) in words(code) {
        if word != "impl" {
            continue;
        }
        let Some(open) = code[at..].find('{').map(|n| at + n) else {
            continue;
        };
        let Some((_, target)) = code[at..open].split_once(" for ") else {
            continue;
        };
        let path = target.split(['<', '\n']).next().unwrap_or_default();
        if let Some((_, name)) = words(path).last() {
            all.push((open, block_end(code, open), (*name).to_owned()));
        }
    }
    all
}

fn functions(source: &str) -> Vec<Function> {
    let clean = blank(source, true);
    let plain = blank(source, false);
    let test_blocks: Vec<(usize, usize)> = clean
        .match_indices("#[cfg(test)]")
        .filter_map(|(at, _)| {
            let open = at + clean[at..].find(['{', ';'])?;
            clean[open..]
                .starts_with('{')
                .then(|| (open, block_end(&clean, open)))
        })
        .collect();
    let impls = trait_impls(&clean);
    let all = words(&clean);
    let mut found = Vec::new();
    for pair in all.windows(2) {
        let ((at, keyword), (name_at, name)) = (pair[0], pair[1]);
        if keyword != "fn" || !clean[at + 2..name_at].trim().is_empty() {
            continue;
        }
        // Тіло починається з першої `{` поза дужками: `[u8; 4]` у сигнатурі не заважає.
        let mut depth = 0i32;
        let open = clean
            .bytes()
            .enumerate()
            .skip(name_at + name.len())
            .find(|&(_, byte)| {
                match byte {
                    b'(' | b'[' => depth += 1,
                    b')' | b']' => depth -= 1,
                    b'{' | b';' => return depth == 0,
                    _ => {}
                }
                false
            });
        let Some((open, b'{')) = open else {
            continue;
        };
        let end = block_end(&clean, open);
        let head = &clean[..at];
        let attributes = &head[head.rfind([';', '{', '}']).map_or(0, |i| i + 1)..];
        let test = attributes.contains("#[test]")
            || attributes.contains("::test]")
            || attributes.contains("::test(");
        let body = &clean[open..end];
        let names = words(body);
        found.push(Function {
            name: name.to_owned(),
            code: plain[at..end]
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "),
            body: plain[open..end]
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "),
            calls: names
                .iter()
                .filter(|(i, word)| is_call(body, *i, word))
                .map(|(_, word)| (*word).to_owned())
                .collect(),
            words: names.iter().map(|(_, word)| (*word).to_owned()).collect(),
            test,
            test_only: test
                || attributes.contains("#[cfg(test)]")
                || test_blocks.iter().any(|&(a, b)| a < at && at < b),
            owner: impls
                .iter()
                .find(|(a, b, _)| *a < at && at < *b)
                .map(|(_, _, owner)| owner.clone()),
        });
    }
    found
}

/// Нові й змінені функції, крім `main` і коду тестів.
fn changed(old: &str, new: &str) -> Vec<Function> {
    let before = functions(old);
    functions(new)
        .into_iter()
        .filter(|f| !f.test_only && f.name != "main")
        .filter(|f| !before.iter().any(|b| b.name == f.name && b.code == f.code))
        .collect()
}

/// `changes`: (файл, вміст до завдання, вміст тепер); `sources`: весь код проєкту.
/// Повертає (файл, функція), до яких не доходить жоден тест.
pub fn untested(changes: &[(String, String, String)], sources: &[String]) -> Vec<(String, String)> {
    let all: Vec<Function> = sources.iter().flat_map(|s| functions(s)).collect();
    let mut calls = HashSet::new();
    let mut seen = HashSet::new();
    for test in all.iter().filter(|f| f.test) {
        calls.extend(test.calls.iter().map(String::as_str));
        seen.extend(test.words.iter().map(String::as_str));
    }
    let mut visited = vec![false; all.len()];
    let mut grew = true;
    while grew {
        grew = false;
        for (i, f) in all.iter().enumerate() {
            let reached = calls.contains(f.name.as_str())
                || f.owner.as_deref().is_some_and(|o| seen.contains(o));
            if !visited[i] && reached {
                visited[i] = true;
                grew = true;
                calls.extend(f.calls.iter().map(String::as_str));
                seen.extend(f.words.iter().map(String::as_str));
            }
        }
    }
    let mut missing = Vec::new();
    for (file, old, new) in changes {
        for f in changed(old, new) {
            let reached = calls.contains(f.name.as_str())
                || f.owner.as_deref().is_some_and(|o| seen.contains(o));
            if !reached {
                missing.push((file.clone(), f.name));
            }
        }
    }
    missing.sort();
    missing.dedup();
    missing
}

/// Тести, що були до завдання, а тепер зникли з усього коду проєкту.
/// Перенесений в інший файл тест не рахується зниклим. Перейменований теж: якщо серед
/// нових тестів (назв яких не було до завдання) є тест із тим самим тілом, старий не зник.
pub fn removed_tests(
    changes: &[(String, String, String)],
    sources: &[String],
) -> Vec<(String, String)> {
    let old_names: HashSet<String> = changes
        .iter()
        .flat_map(|(_, old, _)| functions(old))
        .filter(|f| f.test)
        .map(|f| f.name)
        .collect();
    let current: Vec<Function> = sources
        .iter()
        .flat_map(|s| functions(s))
        .filter(|f| f.test)
        .collect();
    let now: HashSet<&str> = current.iter().map(|f| f.name.as_str()).collect();
    let renamed: HashSet<&str> = current
        .iter()
        .filter(|f| !old_names.contains(&f.name))
        .map(|f| f.body.as_str())
        .collect();
    let mut gone = Vec::new();
    for (file, old, _) in changes {
        for f in functions(old).into_iter().filter(|f| f.test) {
            if !now.contains(f.name.as_str()) && !renamed.contains(f.body.as_str()) {
                gone.push((file.clone(), f.name));
            }
        }
    }
    gone.sort();
    gone.dedup();
    gone
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_results_thrown_away_to_hide_dead_code() {
        let code = "fn f(x: u8) -> u8 { x }\nfn main() {\n    let _ = f(1);\n    let _unused: u8 = f(2);\n}\n";
        assert_eq!(discarded_calls(code), 2);
        for fine in [
            "fn f() {}\nfn main() { let x = f(); }",
            "fn main() { let _ = std::fs::remove_file(\"a\"); }",
            "fn f() {}\nfn main() { // let _ = f();\n}",
            "fn f() {}\n#[cfg(test)]\nmod tests { fn t() { let _ = f(); } }",
        ] {
            assert_eq!(discarded_calls(fine), 0, "{fine}");
        }
    }

    /// Назви без тестів, коли `old` замінено на `new` у єдиному файлі.
    fn missing(old: &str, new: &str) -> Vec<String> {
        let changes = [("src/main.rs".to_owned(), old.to_owned(), new.to_owned())];
        untested(&changes, &[new.to_owned()])
            .into_iter()
            .map(|(_, name)| name)
            .collect()
    }

    #[test]
    fn new_function_needs_a_test() {
        let code = "fn add(a: u8) -> u8 { a }\nfn main() { add(1); }\n#[test]\nfn t() {}\n";
        assert_eq!(missing("", code), ["add"]);
        let tested = format!("{code}#[test]\nfn u() {{ assert_eq!(add(1), 1); }}\n");
        assert_eq!(missing("", &tested), Vec::<String>::new());
    }

    #[test]
    fn only_changed_functions_are_checked() {
        let old = "fn a() -> u8 { 1 }\nfn b() -> u8 { 2 }\n";
        let new = "// новий коментар\nfn a() -> u8 {\n    1 // той самий\n}\nfn b() -> u8 { 3 }\n";
        assert_eq!(missing(old, new), ["b"]);
    }

    #[test]
    fn changed_string_is_a_change() {
        let old = "fn a() -> &'static str { \"x\" }";
        let new = "fn a() -> &'static str { \"y\" }";
        assert_eq!(missing(old, new), ["a"]);
    }

    #[test]
    fn test_reaches_functions_through_other_functions() {
        let code = "fn inner() {}\nfn outer() { inner() }\n#[cfg(test)]\nmod tests {\n    fn check() { super::outer() }\n    #[test]\n    fn t() { check() }\n}\n";
        assert_eq!(missing("", code), Vec::<String>::new());
    }

    #[test]
    fn strings_comments_and_variables_are_not_calls() {
        let code = "fn count() {}\n#[test]\nfn t() {\n    // count()\n    let s = \"count() {\";\n    let c = '{';\n    let count = r#\"count()\"#;\n    assert!(count.len() > 0, \"{s}{c}\");\n}\n";
        assert_eq!(missing("", code), ["count"]);
    }

    #[test]
    fn function_passed_as_value_counts() {
        let code = "fn double(x: u8) -> u8 { x * 2 }\n#[test]\nfn t() { assert_eq!(Some(1).map(double), Some(2)); }\n";
        assert_eq!(missing("", code), Vec::<String>::new());
    }

    #[test]
    fn trait_method_counts_when_test_uses_the_type() {
        let code = "struct P;\nimpl std::fmt::Display for P {\n    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { text(f) }\n}\nfn text(f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str(\"p\") }\n";
        assert_eq!(missing("", code), ["fmt", "text"]);
        let tested = format!("{code}#[test]\nfn t() {{ assert_eq!(P.to_string(), \"p\"); }}\n");
        assert_eq!(missing("", &tested), Vec::<String>::new());
    }

    #[test]
    fn removed_test_is_reported() {
        let old = "fn a() -> u8 { 1 }\n#[test]\nfn keeps() { assert_eq!(a(), 1); }\n#[test]\nfn goes() { assert_eq!(a(), 1); }\n";
        let new = "fn a() -> u8 { 1 }\n#[test]\nfn keeps() { assert_eq!(a(), 1); }\n";
        let changes = [("src/main.rs".to_owned(), old.to_owned(), new.to_owned())];
        let gone = removed_tests(&changes, &[new.to_owned()]);
        assert_eq!(gone, [("src/main.rs".to_owned(), "goes".to_owned())]);
        // Тест, перенесений в інший файл, не зник.
        assert!(removed_tests(&changes, &[new.to_owned(), old.to_owned()]).is_empty());
    }

    #[test]
    fn renamed_test_with_the_same_body_is_not_removed() {
        let old = "fn a() -> u8 { 1 }\n#[test]\nfn t() { assert_eq!(a(), 1); }\n";
        let new = "fn a() -> u8 { 1 }\n#[test]\nfn t_positive() { assert_eq!(a(), 1); }\n";
        let changes = [("src/main.rs".to_owned(), old.to_owned(), new.to_owned())];
        assert!(removed_tests(&changes, &[new.to_owned()]).is_empty());
        // Інше очікування це вже інший тест: старий справді зник.
        let other = "fn a() -> u8 { 1 }\n#[test]\nfn t_positive() { assert_eq!(a(), 2); }\n";
        let changes = [("src/main.rs".to_owned(), old.to_owned(), other.to_owned())];
        assert_eq!(removed_tests(&changes, &[other.to_owned()]).len(), 1);
    }
}
