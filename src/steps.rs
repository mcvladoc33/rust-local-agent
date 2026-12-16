//! Кроки, які склала модель, бувають обірвані: `add(`, `&mut vec!`, `)},{`.
//! Такий текст нічого не перевіряє й ламає виконання кроку, тож його ловить код:
//! спершу повторний запит із підказкою, а якщо не допомогло, тест замінюється загальним.

use crate::console::say;

/// Скільки разів перегенерувати кроки з обірваним текстом.
pub const MAX_RETRIES: usize = 2;

/// Замість обірваного тесту: конкретику агент бере з назви й сигнатури функції.
pub const GENERIC_TEST: &str = "один тест, що перевіряє очікуваний результат цієї функції";

/// Текст обірваний: незакриті дужки чи лапки, зайва закрита дужка або кінець на `(`, `,`, `&`, `=`, `vec!`.
pub fn unfinished(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let mut open: Vec<char> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '"' => {
                i += 1;
                loop {
                    match chars.get(i) {
                        None => return true,
                        Some('\\') => i += 2,
                        Some('"') => break,
                        Some(_) => i += 1,
                    }
                }
            }
            // Символ `'{'`, а не час життя.
            '\'' if chars.get(i + 2) == Some(&'\'') => i += 2,
            c @ ('(' | '[' | '{') => open.push(c),
            c @ (')' | ']' | '}') => {
                let wanted = match c {
                    ')' => '(',
                    ']' => '[',
                    _ => '{',
                };
                if open.pop() != Some(wanted) {
                    return true;
                }
            }
            _ => {}
        }
        i += 1;
    }
    let end = text.trim_end();
    // `vec!` обірвано, а «Працює!» ні: назва макросу латиницею.
    let macro_name = end
        .strip_suffix('!')
        .is_some_and(|rest| rest.ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_'));
    !open.is_empty()
        || macro_name
        || end.ends_with(['(', '[', '{', ',', '&', '='])
        || end.ends_with("::")
}

/// Мала модель дописує зайву дужку від JSON (`a() == 1}`). Обрізати її дешевше, ніж
/// складати кроки знову (близько хвилини на CPU). Текст, який це не виправляє, не чіпається.
pub fn trim_stray(text: &mut String) {
    if !unfinished(text) {
        return;
    }
    let mut end = text.trim_end();
    while let Some(rest) = end.strip_suffix([')', ']', '}']) {
        end = rest.trim_end();
        if !unfinished(end) {
            let len = end.len();
            text.truncate(len);
            return;
        }
    }
}

/// Тест обрізано межею довжини рядка посеред останньої умови (`a == 1 && b(`): усе перед
/// нею ціле, тож відкидається лише обірвана умова. Так тест не втрачається разом із повтором
/// запиту (близько хвилини на CPU). `true`, коли тест після цього ціліший.
pub fn salvage(test: &mut String) -> bool {
    if !unfinished(test) {
        return false;
    }
    let mut end = test.len();
    while let Some(at) = test[..end].rfind(" && ") {
        end = at;
        if !unfinished(&test[..end]) {
            test.truncate(end);
            return true;
        }
    }
    false
}

/// Сигнатури, на яких мала модель плутається: кортежі й вкладені посилання замість власного типу.
pub fn awkward(goal: &str) -> bool {
    let nested = ["&[&", "&[ &", "Vec<&", "<(", "[(", "(&("]
        .iter()
        .any(|part| goal.contains(part));
    // Кортеж у результаті (`-> (usize, usize)`); `-> ()` це не кортеж.
    let tuple_result = goal
        .match_indices("-> (")
        .any(|(at, found)| !goal[at + found.len()..].starts_with(')'));
    // Кортеж у параметрі: лише до `->`, далі йде опис, у якому дужки можливі.
    let tuple_param = goal.split("->").next().unwrap_or_default().contains(": (");
    nested || tuple_result || tuple_param
}

/// Крок про саму `fn main`, а не допоміжна функція, що лише згадує `main`. Його тест
/// (`main() == 0`) виконати не можна, а `main` пишеться на останньому кроці.
pub fn about_main(goal: &str) -> bool {
    let text = goal.replace("main.rs", "");
    let words: Vec<&str> = text
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|word| !word.is_empty())
        .collect();
    match words.first() {
        Some(&"fn") => words.get(1) == Some(&"main"),
        _ => words.contains(&"main"),
    }
}

/// Назви функцій із сигнатур у тексті: `fn name(` чи `fn name<`.
pub fn function_names(text: &str) -> impl Iterator<Item = &str> {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    text.match_indices("fn ").filter_map(move |(at, found)| {
        if text[..at].chars().next_back().is_some_and(ident) {
            return None;
        }
        let rest = text[at + found.len()..].trim_start();
        let end = rest.find(|c: char| !ident(c))?;
        let (name, after) = rest.split_at(end);
        (!name.is_empty() && after.trim_start().starts_with(['(', '<'])).then_some(name)
    })
}

/// Де закінчується тип результату: пробіл між `&`, `mut`, `dyn` і самим типом не кінець,
/// а крапка, кома, двокрапка чи пробіл після типу так.
fn type_len(ty: &str) -> usize {
    let (mut depth, mut end, mut word_start) = (0usize, 0usize, 0usize);
    for (i, c) in ty.char_indices() {
        match c {
            '<' | '(' | '[' => depth += 1,
            '>' | ')' | ']' => {
                if depth == 0 {
                    break;
                }
                depth -= 1;
            }
            _ => {}
        }
        if depth == 0 {
            if matches!(c, '.' | ',' | ';') {
                break;
            }
            if c == ':' && !ty[i..].starts_with("::") && !ty[..i].ends_with(':') {
                break;
            }
            if c.is_whitespace() {
                let word = &ty[word_start..i];
                if word == "&"
                    || word == "&mut"
                    || word.starts_with("&'")
                    || matches!(word, "mut" | "dyn" | "impl")
                {
                    word_start = i + c.len_utf8();
                    continue;
                }
                break;
            }
        }
        end = i + c.len_utf8();
    }
    end
}

/// Сигнатура від `fn ` у `rest`: назва, дужки з параметрами й, якщо є, `-> Тип`.
fn signature_at(rest: &str) -> Option<String> {
    let open = rest.find('(')?;
    let name = rest.get(3..open)?;
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    let mut depth = 0usize;
    let mut close = None;
    for (i, c) in rest[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close = Some(open + i);
                    break;
                }
            }
            _ => {}
        }
        if i > 200 {
            return None;
        }
    }
    let close = close?;
    let mut end = close + 1;
    if let Some(ty) = rest[end..].trim_start().strip_prefix("->") {
        let ty = ty.trim_start();
        let len = type_len(ty);
        if len > 0 {
            end = rest.len() - ty.len() + len;
        }
    }
    Some(rest[..end].trim().to_owned())
}

/// Назва функції з сигнатури `fn name(...)`.
fn signature_name(signature: &str) -> &str {
    signature
        .strip_prefix("fn ")
        .unwrap_or(signature)
        .split(['(', '<'])
        .next()
        .unwrap_or_default()
        .trim()
}

/// Повні сигнатури `fn name(args) -> Type`, названі в тексті, крім `main`, у порядку появи.
/// Так вирішує код, а не модель: функція з завдання не зникне й не змінить сигнатуру.
pub fn signatures(text: &str) -> Vec<String> {
    let mut found: Vec<String> = Vec::new();
    for (at, _) in text.match_indices("fn ") {
        let glued = text[..at]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if glued {
            continue;
        }
        let Some(signature) = signature_at(&text[at..]) else {
            continue;
        };
        let name = signature_name(&signature);
        if name != "main" && !found.iter().any(|s| signature_name(s) == name) {
            found.push(signature);
        }
    }
    found
}

/// Де в цілі кроку закінчується сигнатура й починається опис.
fn signature_end(goal: &str) -> Option<usize> {
    function_names(goal).next()?;
    let close = goal.find(')')?;
    Some(goal[close..].find(": ").map_or(close + 1, |at| close + at))
}

fn signature(goal: &str) -> Option<String> {
    let end = signature_end(goal)?;
    Some(goal[..end].chars().filter(|c| !c.is_whitespace()).collect())
}

/// Завдання називає одну функцію (крім `main`), тож і крок має бути про неї: мала модель
/// вигадує зайві помічники (`round_down` на `keep_hydrated`) всупереч промпту.
/// Якщо жоден крок не про неї, нічого не змінюється.
pub fn only_named<T>(steps: &mut Vec<T>, task: &str, goal: fn(&T) -> &str) {
    let mut names = function_names(task).filter(|name| *name != "main");
    let Some(name) = names.next() else {
        return;
    };
    if names.any(|other| other != name) {
        return;
    }
    let wanted = |step: &T| function_names(goal(step)).next() == Some(name);
    if !steps.iter().any(&wanted) {
        return;
    }
    let before = steps.len();
    steps.retain(wanted);
    if steps.len() < before {
        say!(
            "завдання називає лише `{name}`: відкинуто зайвих кроків: {}",
            before - steps.len()
        );
    }
}

/// Кроки з тією самою сигнатурою зливаються в перший: модель пише всю функцію одразу,
/// а наступні кроки лише дублюють тести (`traffic_light`: три кроки `update_light`).
pub fn merge_repeats<T>(steps: &mut Vec<T>, goal: fn(&T) -> &str, absorb: fn(&mut T, T)) {
    let mut kept: Vec<T> = Vec::with_capacity(steps.len());
    for step in steps.drain(..) {
        let same = signature(goal(&step)).and_then(|key| {
            kept.iter()
                .position(|first| signature(goal(first)).as_ref() == Some(&key))
        });
        match same {
            Some(at) => absorb(&mut kept[at], step),
            None => kept.push(step),
        }
    }
    *steps = kept;
}

/// Дописує опис і тест повторного кроку до першого.
pub fn join(goal: &mut String, test: &mut String, more_goal: &str, more_test: &str) {
    let more =
        signature_end(more_goal).map_or("", |end| more_goal[end..].trim_start_matches(':').trim());
    if !more.is_empty() {
        let len = goal.trim_end().trim_end_matches('.').len();
        goal.truncate(len);
        goal.push_str(". Також: ");
        goal.push_str(more);
    }
    if *test == GENERIC_TEST {
        *test = more_test.to_owned();
    } else if more_test != GENERIC_TEST && *test != more_test {
        test.push_str(" && ");
        test.push_str(more_test);
    }
}

/// Кроки (ціль, тест), які треба скласти знову: номер від 1 і причина.
pub fn broken<'a>(steps: impl IntoIterator<Item = (&'a str, &'a str)>) -> Vec<(usize, String)> {
    steps
        .into_iter()
        .enumerate()
        .filter_map(|(i, (goal, test))| {
            if let Some(bad) = [goal, test].into_iter().find(|text| unfinished(text)) {
                let skip = bad.chars().count().saturating_sub(60);
                let tail: String = bad.chars().skip(skip).collect();
                return Some((i + 1, format!("ends with «{tail}»")));
            }
            awkward(goal).then(|| {
                (
                    i + 1,
                    "has a tuple or a nested reference in the signature".to_owned(),
                )
            })
        })
        .collect()
}

/// Дописується до запиту, коли кроки треба скласти знову. Англійською, як і решта промптів.
pub fn retry_note(broken: &[(usize, String)]) -> String {
    let list: Vec<String> = broken
        .iter()
        .map(|(number, reason)| format!("step {number} {reason}"))
        .collect();
    format!(
        "\n\nYOUR PREVIOUS ANSWER WAS REJECTED ({}). Write every goal and test again as ONE complete expression or sentence with all brackets and quotes closed, under 100 characters, e.g. parse_item(\"a,1,2\") == None. Never put JSON braces inside the text. Use a small struct with owned fields (String, u32) instead of tuples, and pass &[Item] or &mut Vec<Item>, never &[&Item].",
        list.join("; ")
    )
}

/// Обірваний тест після всіх спроб: краще загальний, ніж зіпсований.
pub fn mend(test: &mut String) -> bool {
    let bad = unfinished(test);
    if bad {
        *test = GENERIC_TEST.to_owned();
    }
    bad
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_full_signatures_from_the_task() {
        let task = "struct Menu. fn next(menu: &mut Menu) і fn previous(menu: &mut Menu) циклічно. fn render(menu: &Menu, area: Rect, buf: &mut Buffer) малює. fn parse(s: &str) -> Option<(u8, u8)>, fn sum(a: i32) -> i32. main: fn main() друкує. fn next(x: u8) ще раз. fn name(&self) -> &mut String that gives";
        assert_eq!(
            signatures(task),
            [
                "fn next(menu: &mut Menu)",
                "fn previous(menu: &mut Menu)",
                "fn render(menu: &Menu, area: Rect, buf: &mut Buffer)",
                "fn parse(s: &str) -> Option<(u8, u8)>",
                "fn sum(a: i32) -> i32",
                "fn name(&self) -> &mut String",
            ]
        );
        assert!(signatures("без функцій, a fn( або xfn a(b)").is_empty());
    }

    #[test]
    fn cut_condition_is_dropped_but_the_rest_stays() {
        let mut cut = String::from(
            "render(&m, a, &mut buf); buf.cell((0, 1)).unwrap().symbol() == \">\" && buf.cell((0,",
        );
        assert!(salvage(&mut cut));
        assert_eq!(
            cut,
            "render(&m, a, &mut buf); buf.cell((0, 1)).unwrap().symbol() == \">\""
        );
        let mut whole = String::from("f(1) == 2 && f(2) == 4");
        assert!(!salvage(&mut whole) && whole == "f(1) == 2 && f(2) == 4");
        // Нічого цілого перед обірваною умовою: текст не чіпається.
        let mut nothing = String::from("f(\"a");
        assert!(!salvage(&mut nothing) && nothing == "f(\"a");
    }

    #[test]
    fn finds_cut_off_text() {
        for bad in [
            "add(",
            "let a = vec![Item { name: \"a\".to_string() }]; clear_items(&mut vec!",
            "assert_eq!(items.len(), 1)},{",
            "f(\"abc",
            "x == vec![",
            "a &",
            "Item::",
        ] {
            assert!(unfinished(bad), "{bad}");
        }
        for good in [
            "parse_item(\"apple,3,20\") == Some(1)",
            "clear() повертає порожній список",
            "contains(\"}\")",
            "'{' рахується",
            "f(&mut vec![1]) == 2",
            "для двох товарів результат 25.",
            "Працює!",
        ] {
            assert!(!unfinished(good), "{good}");
        }
    }

    fn goal(step: &(String, String)) -> &str {
        &step.0
    }

    fn absorb(first: &mut (String, String), more: (String, String)) {
        join(&mut first.0, &mut first.1, &more.0, &more.1);
    }

    fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter()
            .map(|(g, t)| ((*g).to_owned(), (*t).to_owned()))
            .collect()
    }

    #[test]
    fn merges_steps_about_the_same_function() {
        // З прогону `traffic_light`.
        let mut steps = pairs(&[
            ("fn next(c: &str) -> String: визначає переходи.", "a == 1"),
            ("fn next(c: &str) -> String: жовтий -> червоний", "b == 2"),
            ("fn other(c: &str) -> String: інше", "c == 3"),
            ("fn next(c: &str) -> String: червоний -> зелений", "a == 1"),
        ]);
        merge_repeats(&mut steps, goal, absorb);
        assert_eq!(
            steps,
            pairs(&[
                (
                    "fn next(c: &str) -> String: визначає переходи. Також: жовтий -> червоний. Також: червоний -> зелений",
                    "a == 1 && b == 2 && a == 1"
                ),
                ("fn other(c: &str) -> String: інше", "c == 3"),
            ])
        );
    }

    #[test]
    fn keeps_only_the_function_the_task_names() {
        let list = [
            ("fn round_down(v: f64) -> i32: округлює", "a"),
            ("fn litres(t: f64) -> i32: літри", "b"),
        ];
        let mut steps = pairs(&list);
        only_named(
            &mut steps,
            "Start with fn litres(time: f64) -> i32 {0}",
            goal,
        );
        assert_eq!(steps, pairs(&list[1..]));
        for task in ["порахуй літри", "fn a() і fn litres()", "fn missing(x: u8)"] {
            let mut steps = pairs(&list);
            only_named(&mut steps, task, goal);
            assert_eq!(steps.len(), 2, "{task}");
        }
    }

    #[test]
    fn recognizes_main_steps() {
        assert!(about_main("fn main() -> !: запитує аргументи"));
        assert!(about_main("fn  main(): друкує"));
        assert!(about_main("У main надрукувати меню"));
        assert!(!about_main("fn a() у src/main.rs"));
        assert!(!about_main(
            "fn parse(args: &[String]) -> Vec<String>: аргументи для main"
        ));
        assert!(!about_main("fn domain() -> u8"));
    }

    #[test]
    fn trims_only_stray_closers() {
        let trimmed = |text: &str| {
            let mut text = text.to_owned();
            trim_stray(&mut text);
            text
        };
        // З прогону `menu7`.
        assert_eq!(
            trimmed("parse_line(\"a 5\") == (\"a\", 5)}"),
            "parse_line(\"a 5\") == (\"a\", 5)"
        );
        assert_eq!(trimmed("a() == 1)}"), "a() == 1");
        // Незакриту лапку чи обрив посередині обрізання не виправить.
        for same in ["f() == \"abc\n", "len(), 1)},{", "add(", "f(vec![1])"] {
            assert_eq!(trimmed(same), same);
        }
    }

    #[test]
    fn lists_broken_steps_and_mends_tests() {
        let steps = [("fn a() -> u8", "a() == 1"), ("fn b()", "b(&mut vec!")];
        let broken = super::broken(steps);
        assert_eq!(broken.len(), 1);
        assert_eq!(broken[0].0, 2);
        assert!(retry_note(&broken).contains("step 2 ends with «b(&mut vec!»"));
        let tuple = [("fn a() -> Option<(String, u32)>", "a() == None")];
        assert_eq!(super::broken(tuple).len(), 1);
        assert!(
            awkward("fn p(items: &[&Item]) -> String")
                && !awkward("fn p(items: &[Item]) -> String")
        );
        // З прогону `vowels`: кортеж у результаті пройшов повз перевірку.
        assert!(awkward(
            "fn analyze(text: &str) -> (usize, usize): голосні й приголосні"
        ));
        assert!(awkward("fn area(point: (u32, u32)) -> u32: площа"));
        assert!(!awkward("fn run() -> (): друкує"));
        assert!(!awkward(
            "fn count(text: &str) -> usize: рахує (a, b) окремо"
        ));
        let mut test = "b(&mut vec!".to_owned();
        assert!(mend(&mut test) && test == GENERIC_TEST);
        let mut fine = "b() == 1".to_owned();
        assert!(!mend(&mut fine) && fine == "b() == 1");
    }
}
