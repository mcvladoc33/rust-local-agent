//! Кроки, які склала модель, бувають обірвані: `add(`, `&mut vec!`, `)},{`.
//! Такий текст нічого не перевіряє й ламає виконання кроку, тож його ловить код:
//! спершу повторний запит із підказкою, а якщо не допомогло, тест замінюється загальним.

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
