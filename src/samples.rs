//! Приклади «вхід → вихід» від людини: `[приклад: Hello, World 123 => 3, 7]` у завданні.
//! Код переносить їх в останній крок (`design`) і після `done` звіряє з виводом `cargo run` (`task`).
//! Точного тексту виводу людина не знає, тож очікуються лише слова й числа, по порядку.

const MAX_SAMPLES: usize = 5;
const MAX_INPUT: usize = 200;
const MAX_EXPECTED: usize = 10;

#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// Один аргумент командного рядка.
    pub input: String,
    /// Слова й числа, що мають бути у виводі в цьому порядку (малими літерами).
    pub expected: Vec<String>,
}

/// Слова й числа без розділових знаків: `Голосні: 3` → `голосні`, `3`.
fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Розділ «## Завдання», якщо це `AGENT.md`; інакше весь текст. Приклади з інших розділів
/// (їх пише модель) не рахуються.
fn task_part(text: &str) -> &str {
    const HEADER: &str = "## Завдання";
    let Some(start) = text.find(HEADER) else {
        return text;
    };
    let rest = &text[start + HEADER.len()..];
    rest.find("\n## ").map_or(rest, |end| &rest[..end])
}

/// Приклади виду `[приклад: вхід => очікуване]`. Усередині не може бути `[` і `]`.
pub fn parse(text: &str) -> Vec<Sample> {
    task_part(text)
        .split('[')
        .skip(1)
        .filter_map(|part| {
            let (body, _) = part.split_once(']')?;
            let (label, rest) = body.split_once(':')?;
            if label.trim().to_lowercase() != "приклад" {
                return None;
            }
            let (input, expected) = rest.split_once("=>")?;
            let input = input.trim().trim_matches(['"', '«', '»']).trim();
            let expected = words(expected);
            let fits = !input.is_empty()
                && input.chars().count() <= MAX_INPUT
                && !expected.is_empty()
                && expected.len() <= MAX_EXPECTED;
            fits.then(|| Sample {
                input: input.to_owned(),
                expected,
            })
        })
        .take(MAX_SAMPLES)
        .collect()
}

/// Дописується в останній крок: модель бачить, що має друкувати програма.
pub fn note(samples: &[Sample]) -> String {
    samples
        .iter()
        .map(|s| {
            format!(
                " Приклад: з аргументом «{}» у виводі мають бути (по порядку): {}.",
                s.input,
                s.expected.join(", ")
            )
        })
        .collect()
}

/// Перше очікуване слово, якого у виводі немає (з урахуванням порядку); `None`, якщо все є.
pub fn missing(sample: &Sample, output: &str) -> Option<String> {
    let found = words(output);
    let mut at = 0;
    for want in &sample.expected {
        match found[at..].iter().position(|word| word == want) {
            Some(index) => at += index + 1,
            None => return Some(want.clone()),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(input: &str, expected: &[&str]) -> Sample {
        Sample {
            input: input.to_owned(),
            expected: expected.iter().map(|w| (*w).to_owned()).collect(),
        }
    }

    #[test]
    fn reads_examples_from_the_task() {
        let task = "Рахує літери. [Приклад: «Hello, World 123» => 3, 7] і ще [приклад: abc => 1 2]";
        assert_eq!(
            parse(task),
            [
                sample("Hello, World 123", &["3", "7"]),
                sample("abc", &["1", "2"])
            ]
        );
    }

    #[test]
    fn ignores_broken_and_foreign_examples() {
        for bad in [
            "[приклад: a => ]",
            "[приклад: => 1]",
            "[приклад: a 1]",
            "[інше: a => 1]",
            "[приклад: a => 1",
            "приклад: a => 1",
        ] {
            assert!(parse(bad).is_empty(), "{bad}");
        }
        let long = format!("[приклад: {} => 1]", "a".repeat(MAX_INPUT + 1));
        assert!(parse(&long).is_empty());
    }

    #[test]
    fn only_the_task_section_counts_in_agent_md() {
        let text = "# AGENT.md\n\n## Завдання\n[приклад: a => 1]\n\n## Кроки\n1. [ ] fn f() Тест: [приклад: b => 2]\n";
        assert_eq!(parse(text), [sample("a", &["1"])]);
    }

    #[test]
    fn output_must_contain_words_in_order() {
        let s = sample("x", &["3", "7"]);
        assert_eq!(missing(&s, "Голосні: 3\nПриголосні: 7\n"), None);
        assert_eq!(missing(&s, "3 і 7"), None);
        assert_eq!(missing(&s, "Голосні: 13\nПриголосні: 7"), Some("3".into()));
        assert_eq!(missing(&s, "7 і 3"), Some("7".into()));
        assert_eq!(missing(&s, ""), Some("3".into()));
        let word = sample("x", &["голосні"]);
        assert_eq!(missing(&word, "голосні: 2"), None);
    }

    #[test]
    fn note_names_input_and_expected_words() {
        let text = note(&[sample("Hello", &["2", "3"])]);
        assert!(text.contains("«Hello»") && text.contains("2, 3"), "{text}");
        assert!(note(&[]).is_empty());
    }
}
