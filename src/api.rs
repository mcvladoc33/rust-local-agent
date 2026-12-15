//! Картки API для будь-якого крейта: що за тип, як його створити, прочитати й
//! імпортувати. Усе береться з вихідників тієї версії, що в `Cargo.lock`.
use crate::docs;
use anyhow::Result;
use std::path::{Path, PathBuf};

/// Найбільше типів із завдання і пов'язаних з ними.
const MAX_NAMED: usize = 3;
const MAX_RELATED: usize = 3;
/// Картки лежать у кожному запиті, а контекст малий.
const MAX_CHARS: usize = 2400;
/// Такі назви є в `std`: картка однойменного типу залежності лише заплутає.
const STD: [&str; 8] = [
    "String", "Vec", "Option", "Result", "Box", "Self", "Error", "Default",
];
/// Реалізації цих трейтів нічого не кажуть про те, як користуватись типом.
const PLAIN_TRAITS: [&str; 16] = [
    "Debug",
    "Display",
    "Clone",
    "Copy",
    "Default",
    "PartialEq",
    "Eq",
    "Hash",
    "From",
    "Into",
    "Serialize",
    "Deserialize",
    "Add",
    "Sub",
    "PartialOrd",
    "Ord",
];

type Sources = [(PathBuf, String)];

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Назва типу в рядку `pub struct X`, `pub enum X`, `pub trait X`.
fn declared(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix("pub ")?;
    let rest = ["struct ", "enum ", "trait "]
        .iter()
        .find_map(|kind| rest.strip_prefix(kind))?;
    let name = rest.split(|c: char| !is_ident(c)).next()?;
    (!name.is_empty()).then_some(name)
}

/// Публічні типи крейта: з них модель обирає, коли завдання їх не називає.
pub fn type_names(sources: &Sources) -> Vec<String> {
    let mut names: Vec<String> = sources
        .iter()
        .flat_map(|(_, text)| text.lines().filter_map(declared))
        .filter(|name| !STD.contains(name))
        .map(str::to_owned)
        .collect();
    names.sort();
    names.dedup();
    names
}

/// Слова з великої літери та шляхи `a::b::Type` із тексту завдання чи плану.
pub fn mentioned(text: &str) -> Vec<&str> {
    let mut found: Vec<&str> = Vec::new();
    for word in text.split(|c: char| !(is_ident(c) || c == ':')) {
        let word = word.trim_matches(':');
        // `semver::Version::parse`: тип стоїть перед методом, тож шлях обрізається по ньому.
        let mut at = 0;
        let mut typed: Option<(usize, &str)> = None;
        for segment in word.split("::") {
            at += segment.len();
            if segment.starts_with(|c: char| c.is_ascii_uppercase()) {
                typed = Some((at, segment));
            }
            at += 2;
        }
        let Some((end, name)) = typed else {
            continue;
        };
        if !STD.contains(&name) && !found.iter().any(|w| w.rsplit("::").next() == Some(name)) {
            found.push(&word[..end]);
        }
    }
    found
}

/// Скільки різних файлів оголошують тип.
fn declarations(sources: &Sources, name: &str) -> usize {
    sources
        .iter()
        .filter(|(_, text)| text.lines().any(|l| declared(l) == Some(name)))
        .count()
}

/// Чи є модуль `name` у шляху файла.
fn in_module(file: &Path, name: &str) -> bool {
    file.components()
        .any(|c| Path::new(c.as_os_str()).file_stem() == Some(name.as_ref()))
}

/// Файл, де оголошено тип. Однойменні розрізняє шлях із завдання або тека того,
/// хто на тип посилається; далі перший за порядком (головний крейт), але не `bytes`.
fn declaring<'a>(sources: &'a Sources, path: &str, near: Option<&Path>) -> Option<&'a Path> {
    let mut modules: Vec<&str> = path.split("::").collect();
    let name = modules.pop()?;
    sources
        .iter()
        .rev()
        .filter(|(_, text)| text.lines().any(|l| declared(l) == Some(name)))
        .max_by_key(|(file, _)| {
            let matched = modules.iter().filter(|m| in_module(file, m)).count();
            let close = near.is_some_and(|n| n.parent() == file.parent());
            (matched, close, !in_module(file, "bytes"))
        })
        .map(|(file, _)| file.as_path())
}

/// `use` для типу. Якщо однойменних кілька, чужий шлях гірший за жодний.
fn import_line(sources: &Sources, krate: &str, name: &str, file: &Path) -> Option<String> {
    let line = docs::import_path(sources, krate, name)?;
    let mut modules: Vec<&str> = line.trim_end_matches(';').split("::").skip(1).collect();
    modules.pop();
    let fits = declarations(sources, name) < 2 || modules.iter().all(|m| in_module(file, m));
    fits.then_some(line)
}

/// `impl Trait for Type` разом із сигнатурами трейту: так знаходиться `render` тощо.
fn trait_methods(sources: &Sources, krate: &str, kind: &str) -> Vec<String> {
    let mut traits: Vec<&str> = Vec::new();
    for line in sources.iter().flat_map(|(_, text)| text.lines()) {
        let line = line.trim_start();
        if !(line.starts_with("impl ") || line.starts_with("impl<")) {
            continue;
        }
        let Some((head, target)) = line.split_once(" for ") else {
            continue;
        };
        let target = target.trim_start_matches('&');
        if target.split(|c: char| !is_ident(c)).next() != Some(kind) {
            continue;
        }
        let head = head.split('<').rfind(|part| !part.trim().is_empty());
        let name = line
            .split_once(" for ")
            .map(|_| head.unwrap_or_default())
            .and_then(|h| h.rsplit([' ', ':']).next())
            .unwrap_or_default();
        if !name.is_empty() && !PLAIN_TRAITS.contains(&name) && !traits.contains(&name) {
            traits.push(name);
        }
    }
    let mut found = Vec::new();
    for name in traits {
        for (_, text) in sources {
            let mut lines = text.lines();
            if !lines
                .by_ref()
                .any(|l| declared(l) == Some(name) && l.contains("trait ") && l.ends_with('{'))
            {
                continue;
            }
            let methods: Vec<&str> = lines
                .take_while(|l| *l != "}")
                .map(str::trim)
                .filter(|l| l.starts_with("fn ") && l.contains("self"))
                .map(|l| l.trim_end_matches([';', '{', ' ']))
                .take(2)
                .collect();
            if !methods.is_empty() {
                let import = docs::import_path(sources, krate, name);
                let import = import.map_or(String::new(), |line| format!(" ({line})"));
                found.push(format!("трейт {name}{import}: {}", methods.join("; ")));
                break;
            }
        }
    }
    found.truncate(2);
    found
}

/// Трейти типів, які код уже імпортує: ними роблять те, чого не вдалось іншим типом.
pub fn trait_lines(sources: &Sources, krate: &str, names: &[&str]) -> Vec<String> {
    let mut found: Vec<String> = names
        .iter()
        .filter_map(|path| path.rsplit("::").next())
        .flat_map(|name| {
            let lines = trait_methods(sources, krate, name);
            lines.into_iter().map(move |l| format!("для `{name}`: {l}"))
        })
        .collect();
    found.truncate(4);
    found
}

/// Скільки аргументів (без `self`) має метод у рядку з сигнатурами.
fn arity(signatures: &str, method: &str) -> Option<usize> {
    let at = [format!("fn {method}("), format!("fn {method}<")]
        .iter()
        .find_map(|start| signatures.find(start.as_str()))?;
    let rest = &signatures[at..];
    let open = rest.find('(')?;
    let (mut depth, mut previous, mut param, mut count) = (0i32, ' ', String::new(), 0);
    let mut add = |param: &mut String| {
        let param = std::mem::take(param);
        let param = param.trim();
        if !param.is_empty() && !param.ends_with("self") {
            count += 1;
        }
    };
    for c in rest[open + 1..].chars() {
        match c {
            '(' | '[' | '<' => depth += 1,
            ')' if depth == 0 => break,
            // `->` не закриває дужку.
            '>' if previous == '-' => {}
            ')' | ']' | '>' => depth -= 1,
            _ => {}
        }
        if c == ',' && depth == 0 {
            add(&mut param);
        } else {
            param.push(c);
        }
        previous = c;
    }
    add(&mut param);
    Some(count)
}

/// Ознака в підказці, що виклик з такими аргументами дає інший трейт.
pub const OTHER_TRAIT: &str = "Аргумент не прибирай";

/// Метод викликано не з тією кількістю аргументів: чи є у типів із коду трейт,
/// де метод приймає саме стільки.
pub fn trait_with_arity(
    sources: &Sources,
    krate: &str,
    names: &[&str],
    method: &str,
    supplied: usize,
) -> Option<String> {
    names
        .iter()
        .filter_map(|path| path.rsplit("::").next())
        .find_map(|name| {
            let line = trait_methods(sources, krate, name)
                .into_iter()
                .find(|line| arity(line, method) == Some(supplied))?;
            let found = line.strip_prefix("трейт ")?.split([' ', ':']).next()?;
            Some(format!(
                "`{method}` з {supplied} аргументами є в трейті `{found}`, який реалізує `{name}`. {OTHER_TRAIT}: виклич `{found}::{method}(отримувач, аргументи)` і додай його `use`.\n{line}\n"
            ))
        })
}

/// Скільки полів і конструкторів показати, щоб лишилось місце для решти.
const MAX_FIELDS: usize = 3;
const MAX_CONSTRUCTORS: usize = 4;

/// Спершу поля, конструктори й читання; будівники (`mut self`) в кінці.
fn rank(signature: &str, name: &str) -> usize {
    let Some((_, rest)) = signature.split_once("fn ") else {
        return 0;
    };
    let output = rest.split_once("->").map_or("", |(_, output)| output);
    let builds = output
        .split(|c: char| !is_ident(c))
        .any(|word| word == "Self" || word == name);
    if !rest.contains("self") && builds {
        1
    } else if rest.contains("(&self") {
        2
    } else {
        3
    }
}

/// Відбір для картки: по кілька з кожної групи, у порядку `rank`.
fn select(mut members: Vec<String>, name: &str, limit: usize) -> Vec<String> {
    members.sort_by_key(|m| rank(m, name));
    members.dedup();
    let mut taken = [0; 4];
    members.retain(|m| {
        let group = rank(m, name);
        taken[group] += 1;
        match group {
            0 => taken[group] <= MAX_FIELDS,
            1 => taken[group] <= MAX_CONSTRUCTORS,
            _ => true,
        }
    });
    members.truncate(limit);
    members
}

/// Картка типу та оголошення, яке її дало.
fn card(
    sources: &Sources,
    krate: &str,
    path: &str,
    near: Option<&Path>,
    limit: usize,
) -> Option<(String, PathBuf, Vec<String>)> {
    let name = path.rsplit("::").next()?;
    let file = declaring(sources, path, near)?;
    // Спершу файл оголошення: поруч можуть лежати однойменні типи (`bytes`).
    let part = |same: fn(&Path, &Path) -> bool| -> Vec<(PathBuf, String)> {
        sources
            .iter()
            .filter(|(f, _)| same(f, file))
            .cloned()
            .collect()
    };
    let mut members = docs::members(&part(|f, file| f == file), name);
    if members.len() < 3 {
        members = docs::members(&part(|f, file| f.parent() == file.parent()), name);
    }
    if members.is_empty() {
        members = docs::members(sources, name);
    }
    let members = select(members, name, limit);
    let traits = trait_methods(sources, krate, name);

    let mut text = format!("## {name}\n");
    if let Some(line) = import_line(sources, krate, name, file) {
        text.push_str(&format!("{line}\n"));
    }
    // Без конструктора в переліку модель вигадує `new`.
    let built = members.iter().any(|m| rank(m, name) == 1);
    if !built && docs::has_default(sources, name) {
        text.push_str("pub fn default() -> Self\n");
    }
    for item in members.iter().chain(&traits) {
        let item = docs::with_field_doc(sources, name, item);
        text.push_str(&format!("{item}\n"));
    }
    if members.is_empty() && traits.is_empty() {
        return None;
    }
    // Типи з полів і параметрів конструкторів: без них тип не створити і не прочитати.
    let related = members
        .iter()
        .filter(|m| rank(m, name) < 2)
        .flat_map(|m| {
            let inputs = m.split_once(['(', ':']).map_or("", |(_, rest)| rest);
            inputs.split(|c: char| !is_ident(c))
        })
        .filter(|w| w.starts_with(|c: char| c.is_ascii_uppercase()) && w.len() > 1)
        .filter(|w| *w != name && !STD.contains(w))
        .map(str::to_owned)
        .collect();
    Some((text, file.to_owned(), related))
}

/// Методи, чиї сигнатури крок названо після «Використай з API:» (`pub fn set_string<T, S>(..)`),
/// мають бути в картках: відбір за рангом їх міг відсіяти, і модель тоді вигадує свої.
pub fn pin_signatures(cards: &mut String, sources: &Sources, task: &str) {
    let Some((_, wanted)) = task.split_once("Використай з API:") else {
        return;
    };
    let wanted = wanted.split(" Тест:").next().unwrap_or(wanted);
    for part in wanted.split("fn ").skip(1) {
        let method: String = part.chars().take_while(|c| is_ident(*c)).collect();
        if method.is_empty() {
            continue;
        }
        let (plain, generic) = (format!("fn {method}("), format!("fn {method}<"));
        let titles: Vec<String> = cards
            .lines()
            .filter_map(|l| l.strip_prefix("## ").map(|t| t.trim().to_owned()))
            .collect();
        for title in titles {
            let header = format!("## {title}\n");
            let Some(at) = cards.find(&header) else {
                continue;
            };
            let start = at + header.len();
            let end = cards[start..]
                .find("\n## ")
                .map_or(cards.len(), |i| start + i + 1);
            let block = &cards[start..end];
            if block.contains(&plain) || block.contains(&generic) {
                break;
            }
            let Some(line) = docs::members(sources, &title)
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
            break;
        }
    }
}

/// Картки для названих типів і тих, без яких ними не скористатись.
pub fn cards(sources: &Sources, krate: &str, names: &[&str]) -> Option<String> {
    let mut report = String::new();
    let mut done: Vec<String> = Vec::new();
    let mut queue: Vec<(String, PathBuf)> = Vec::new();
    let push = |report: &mut String, done: &mut Vec<String>, text: &str, name: &str| {
        if report.chars().count() + text.chars().count() <= MAX_CHARS {
            report.push_str(text);
            done.push(name.to_owned());
        }
    };
    for path in names {
        if done.len() == MAX_NAMED {
            break;
        }
        let name = path.rsplit("::").next().unwrap_or(path);
        if let Some((text, file, related)) = card(sources, krate, path, None, 9) {
            push(&mut report, &mut done, &text, name);
            queue.extend(related.into_iter().map(|r| (r, file.clone())));
        }
    }
    let named = done.len();
    for (name, near) in queue {
        if done.len() == named + MAX_RELATED {
            break;
        }
        if done.contains(&name) {
            continue;
        }
        if let Some((text, ..)) = card(sources, krate, &name, Some(&near), 7) {
            push(&mut report, &mut done, &text, &name);
        }
    }
    (!report.is_empty()).then_some(report)
}

/// Вихідники крейта проєкту та його частин.
pub fn sources(project: &Path, krate: &str) -> Result<Vec<(PathBuf, String)>> {
    docs::family(&docs::metadata(project)?, &krate.replace('-', "_"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIB: &str = "\
/// use demo::Canvas;
pub struct Canvas {
    pub cells: Vec<Dot>,
}
impl Canvas {
    pub fn set(mut self) -> Self {
        self
    }
    pub fn empty(size: Size) -> Self {
        todo!()
    }
}
pub struct Dot;
impl Dot {
    pub fn symbol(&self) -> &str {
        \"\"
    }
}
pub struct Size;
impl Size {
    pub fn new(width: u16) -> Self {
        Size
    }
}
pub struct Label;
impl Draw for Label {
    fn draw(self, on: &mut Canvas) {}
}
pub trait Draw {
    fn draw(self, on: &mut Canvas);
}
";

    fn lib() -> Vec<(PathBuf, String)> {
        vec![(PathBuf::from("src/lib.rs"), LIB.to_owned())]
    }

    #[test]
    fn follows_types_needed_to_build_and_read() {
        let text = cards(&lib(), "demo", &["Canvas", "Label", "Absent"]).unwrap();
        for part in [
            "use demo::Canvas;",
            "pub cells: Vec<Dot>",
            "pub fn empty(size: Size) -> Self",
            "pub fn symbol(&self) -> &str",
            "pub fn new(width: u16) -> Self",
            "трейт Draw: fn draw(self, on: &mut Canvas)",
        ] {
            assert!(text.contains(part), "{part}: {text}");
        }
    }

    #[test]
    fn signature_named_in_the_step_is_pinned_to_its_card() {
        let mut cards =
            "## Canvas\npub fn empty(size: Size) -> Self\n## Dot\npub fn symbol(&self) -> &str\n"
                .to_owned();
        let task = "fn draw(c: &mut Canvas): малює. Використай з API: pub fn set(mut self) -> Self. Тест: x == 1";
        pin_signatures(&mut cards, &lib(), task);
        assert_eq!(
            cards,
            "## Canvas\npub fn empty(size: Size) -> Self\npub fn set(mut self) -> Self\n## Dot\npub fn symbol(&self) -> &str\n"
        );
        let again = cards.clone();
        pin_signatures(&mut cards, &lib(), task);
        assert_eq!(cards, again);
    }

    #[test]
    fn keeps_constructors_and_getters_within_limit() {
        let members = [
            "pub a: u8",
            "pub b: u8",
            "pub c: u8",
            "pub d: u8",
            "pub fn set(mut self) -> Self",
            "pub fn parse(s: &str) -> Option<Date>",
            "pub fn year(&self) -> i32",
        ];
        let got = select(members.map(str::to_owned).to_vec(), "Date", 5);
        assert_eq!(got[3..], [members[5], members[6]]);
    }

    #[test]
    fn finds_the_trait_that_takes_these_arguments() {
        assert_eq!(arity("fn draw(self, on: &mut Canvas)", "draw"), Some(1));
        assert_eq!(
            arity(
                "fn map<F: Into<u8>>(&self, f: fn(u8, u8) -> u8, b: (u8, u8))",
                "map"
            ),
            Some(2)
        );
        let hint = trait_with_arity(&lib(), "demo", &["Label"], "draw", 1).unwrap();
        assert!(
            hint.contains("`Draw::draw(") && hint.contains(OTHER_TRAIT),
            "{hint}"
        );
        assert_eq!(
            trait_with_arity(&lib(), "demo", &["Label"], "draw", 2),
            None
        );
    }

    #[test]
    fn type_before_a_method_is_named() {
        let text = "use semver::Version::parse, потім Buffer::set_string і std::env::args.";
        assert_eq!(mentioned(text), ["semver::Version", "Buffer"]);
    }

    #[test]
    fn reads_names_from_a_plan() {
        let text = "Використати demo::buffer::Buffer та Paragraph, повернути String. Buffer.";
        assert_eq!(mentioned(text), ["demo::buffer::Buffer", "Paragraph"]);
        assert_eq!(
            type_names(&lib()),
            ["Canvas", "Dot", "Draw", "Label", "Size"]
        );
    }
}
