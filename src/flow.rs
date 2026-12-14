//! Автомат станів завдання `task`: що вже зроблено і що дозволено далі.
//! Модель лише обирає виклик, а дозвіл на нього дає цей код.
use anyhow::{Result, bail};
use std::{
    collections::HashSet,
    path::{Component, Path},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Змін ще не було, `test` ще не проходив.
    Explore,
    /// Є зміни, яких не підтвердив чистий `test`.
    Verify,
    /// Остання збірка з помилками чи попередженнями.
    Fix,
    /// Чистий `test` після останньої зміни: можна `done`.
    Ready,
}

impl Phase {
    pub fn label(self) -> &'static str {
        match self {
            Self::Explore => "огляд",
            Self::Verify => "перевірка",
            Self::Fix => "виправлення",
            Self::Ready => "готово до done",
        }
    }
}

/// Ключ шляху: `./src/a.rs` і `src/a.rs` це один файл.
pub(crate) fn key(path: &str) -> String {
    Path::new(path)
        .components()
        .filter_map(|c| match c {
            Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Залежність проєкту: назва в коді (`serde_json`) і в `cargo` (`serde-json` чи `package = ...`).
#[derive(Debug, PartialEq)]
pub struct Dep {
    pub code: String,
    pub package: String,
}

/// Залежності з тексту `Cargo.toml`. Зіпсований маніфест дає порожній список:
/// помилку покаже сам `cargo`.
pub fn dependencies(manifest: &str) -> Vec<Dep> {
    let Ok(value) = manifest.parse::<toml::Table>() else {
        return Vec::new();
    };
    let mut deps = Vec::new();
    for section in ["dependencies", "dev-dependencies", "build-dependencies"] {
        let Some(table) = value.get(section).and_then(|v| v.as_table()) else {
            continue;
        };
        for (name, spec) in table {
            let package = spec.get("package").and_then(|p| p.as_str());
            deps.push(Dep {
                code: name.replace('-', "_"),
                package: package.unwrap_or(name).to_owned(),
            });
        }
    }
    deps
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Чи є в тексті шлях `name::...`, що починається саме з цього крейта
/// (`my_serde::x` і `crate::serde::x` не рахуються, `::serde::x` рахується).
pub fn mentions(text: &str, name: &str) -> bool {
    let pattern = format!("{name}::");
    text.match_indices(&pattern).any(|(at, _)| {
        let head = &text[..at];
        let head = head.strip_suffix("::").unwrap_or(head);
        !head.chars().next_back().is_some_and(is_ident)
    })
}

/// `serde-json` і `serde_json` це один крейт.
fn crate_key(name: &str) -> String {
    name.replace('-', "_")
}

#[derive(Debug)]
pub struct Flow {
    phase: Phase,
    /// Файли, вміст яких модель бачила або сама записала.
    known: HashSet<String>,
    /// Крейти, для яких модель викликала `docs`.
    consulted: HashSet<String>,
    /// Запити `docs`, що вже були: точний повтор нічого нового не дасть.
    asked: HashSet<(String, String)>,
    pub failed_builds: usize,
    /// Перші помилки, що вже траплялись: нова означає поступ.
    seen_errors: HashSet<String>,
    /// Модель повторює `docs`: прибрати його з вибору, доки не зміниться код.
    docs_blocked: bool,
    /// Скільки наступних кроків дозволено лише `replace_in_file`.
    edit_only: u8,
    /// `replace_in_file` нічого не змінив: прибрати його з вибору до наступного запису.
    replace_blocked: bool,
    /// Записи без змін після останнього справжнього запису.
    pub unchanged: usize,
    /// Обірвані відповіді поспіль (`max_tokens`).
    pub truncated: usize,
    /// Файли, прочитані після останнього запису: повторне читання нічого не дасть.
    fresh_reads: HashSet<String>,
    /// Модель повторила `read_file`: прибрати його з вибору до наступного запису.
    read_blocked: bool,
    /// Програма після `done` не запустилась: потрібен запис, а не повторний `done`.
    run_failed: bool,
    /// Скільки разів програма не запустилась за завдання.
    pub failed_runs: usize,
}

impl Default for Flow {
    fn default() -> Self {
        Self {
            phase: Phase::Explore,
            known: HashSet::new(),
            consulted: HashSet::new(),
            asked: HashSet::new(),
            failed_builds: 0,
            seen_errors: HashSet::new(),
            docs_blocked: false,
            edit_only: 0,
            replace_blocked: false,
            unchanged: 0,
            truncated: 0,
            fresh_reads: HashSet::new(),
            read_blocked: false,
            run_failed: false,
            failed_runs: 0,
        }
    }
}

impl Flow {
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Є зміни чи помилки, не закриті чистим `test`.
    pub fn dirty(&self) -> bool {
        matches!(self.phase, Phase::Verify | Phase::Fix)
    }

    /// Наявний файл можна змінювати, лише прочитавши його; новий файл можна завжди.
    pub fn allow_change(&self, path: &str, exists: bool) -> Result<()> {
        if exists && !self.known.contains(&key(path)) {
            bail!("файл {path} ще не прочитано: спершу read_file");
        }
        Ok(())
    }

    /// Новий код не може вперше звернутись до зовнішнього крейта, не заглянувши в його `docs`.
    /// Те, що вже було у файлі, не чіпаємо.
    pub fn allow_code(&self, old: &str, new: &str, deps: &[Dep]) -> Result<()> {
        for dep in deps {
            let fresh = mentions(new, &dep.code) && !mentions(old, &dep.code);
            if fresh && !self.consulted.contains(&crate_key(&dep.package)) {
                bail!(
                    "код використовує крейт {0} без docs: спершу docs з krate \"{0}\" і назвою методу чи типу",
                    dep.package
                );
            }
        }
        Ok(())
    }

    /// `done` лише після чистого `test`; причина відмови залежить від стану.
    pub fn allow_done(&self) -> Result<()> {
        if self.run_failed {
            bail!("програма не запустилась: виправ код (write_file або replace_in_file)");
        }
        match self.phase {
            Phase::Ready => Ok(()),
            Phase::Explore => bail!("test ще не проходив: спершу зміни (якщо треба) і test"),
            Phase::Verify => bail!("є неперевірені зміни: спершу test"),
            Phase::Fix => {
                bail!("остання збірка з помилками чи попередженнями: виправ і запусти test")
            }
        }
    }

    /// Рахується спроба: крейт із самими макросами нічого не знайде, але й не повинен блокувати.
    pub fn on_docs(&mut self, krate: &str) {
        self.consulted.insert(crate_key(krate));
    }

    /// Початок виклику `docs`: точний повтор запиту відхиляється, бо відповідь уже в історії.
    pub fn begin_docs(&mut self, krate: &str, query: &str) -> Result<()> {
        self.on_docs(krate);
        let asked = (crate_key(krate), query.trim().to_lowercase());
        if !self.asked.insert(asked) {
            self.docs_blocked = true;
            bail!(
                "такий самий запит docs уже був: див. результат вище. Спробуй інше слово (назву методу без шляху) або пиши код"
            );
        }
        Ok(())
    }

    pub fn docs_blocked(&self) -> bool {
        self.docs_blocked
    }

    /// Після впалого assert, невикористаної функції чи запису без змін модель переписує
    /// весь файл і копіює помилку, тож лише точкова правка.
    /// Дві спроби, щоб невдалий `old` не замкнув її назавжди.
    pub fn force_edit(&mut self) {
        self.edit_only = 2;
        self.replace_blocked = false;
    }

    /// Той самий інструмент дав би той самий результат, тож наступний крок має бути іншим.
    pub fn on_unchanged(&mut self, replaced: bool) {
        self.unchanged += 1;
        if replaced {
            self.edit_only = 0;
            self.replace_blocked = true;
        } else {
            self.force_edit();
        }
    }

    /// Відповідь не вмістилась у `max_tokens`. Та сама генерація обірветься знову,
    /// тож, якщо є що правити, далі лише коротка точкова правка.
    pub fn on_truncated(&mut self, can_edit: bool) {
        self.truncated += 1;
        if can_edit {
            self.force_edit();
        }
    }

    /// Повна відповідь перериває низку обірваних.
    pub fn on_complete(&mut self) {
        self.truncated = 0;
    }

    pub fn replace_blocked(&self) -> bool {
        self.replace_blocked
    }

    /// Чи обмежений цей крок; рахує використану спробу.
    pub fn take_edit_only(&mut self) -> bool {
        let limited = self.edit_only > 0;
        self.edit_only = self.edit_only.saturating_sub(1);
        limited
    }

    /// `true`, якщо файл уже читали й після того не записували.
    pub fn on_read(&mut self, path: &str) -> bool {
        let key = key(path);
        self.known.insert(key.clone());
        let repeat = !self.fresh_reads.insert(key);
        if repeat {
            self.read_blocked = true;
        }
        repeat
    }

    pub fn knows(&self, path: &str) -> bool {
        self.known.contains(&key(path))
    }

    /// Вміст файла вже в запиті. `block`: інших непрочитаних файлів немає,
    /// тож `read_file` нічого не дасть.
    pub fn on_shown(&mut self, path: &str, block: bool) {
        let key = key(path);
        self.known.insert(key.clone());
        self.fresh_reads.insert(key);
        self.read_blocked |= block;
    }

    /// Викликати після `on_build` з помилками. Виправлена помилка відкриває наступну,
    /// тож межа невдалих збірок рахує лише ті, що нічого нового не дали.
    pub fn on_error(&mut self, headline: &str) {
        if self.seen_errors.insert(headline.to_owned()) {
            self.failed_builds = 1;
        }
    }

    pub fn read_blocked(&self) -> bool {
        self.read_blocked
    }

    /// Запуск після `done` дав помилку: до наступного запису дозволені лише правки.
    pub fn on_run_failed(&mut self) {
        self.run_failed = true;
        self.failed_runs += 1;
    }

    pub fn must_write(&self) -> bool {
        self.run_failed
    }

    pub fn on_write(&mut self, path: &str) {
        self.known.insert(key(path));
        self.phase = Phase::Verify;
        self.docs_blocked = false;
        self.edit_only = 0;
        self.replace_blocked = false;
        self.unchanged = 0;
        self.fresh_reads.clear();
        self.read_blocked = false;
        self.run_failed = false;
    }

    /// `warned` має сенс лише для `test` (попередження з додаткового `cargo check`).
    pub fn on_build(&mut self, is_test: bool, success: bool, warned: bool) {
        if success {
            self.failed_builds = 0;
        } else {
            self.failed_builds += 1;
        }
        let clean = success && !warned;
        self.phase = match (is_test, clean) {
            (true, true) => Phase::Ready,
            (_, false) => Phase::Fix,
            // Чистий `check` нічого не каже про тести: стан лишається.
            (false, true) => self.phase,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_cycle() {
        let mut flow = Flow::default();
        assert_eq!(flow.phase(), Phase::Explore);
        assert!(!flow.dirty());
        flow.on_write("src/a.rs");
        assert_eq!((flow.phase(), flow.dirty()), (Phase::Verify, true));
        flow.on_build(false, true, false);
        assert_eq!(
            flow.phase(),
            Phase::Verify,
            "чистий check не закриває зміни"
        );
        flow.on_build(true, true, true);
        assert_eq!(flow.phase(), Phase::Fix, "попередження це не готово");
        flow.on_write("src/a.rs");
        assert_eq!(flow.phase(), Phase::Verify);
        flow.on_build(true, true, false);
        assert_eq!((flow.phase(), flow.dirty()), (Phase::Ready, false));
        flow.on_build(true, false, false);
        assert_eq!(flow.phase(), Phase::Fix);
        flow.on_write("src/a.rs");
        flow.on_build(true, true, false);
        flow.on_write("src/b.rs");
        assert_eq!(flow.phase(), Phase::Verify, "нова зміна скасовує Ready");
    }

    #[test]
    fn clean_test_without_changes_is_enough_for_done() {
        let mut flow = Flow::default();
        assert!(flow.allow_done().is_err());
        flow.on_build(true, true, false);
        assert!(flow.allow_done().is_ok());
    }

    #[test]
    fn done_explains_what_to_do() {
        let mut flow = Flow::default();
        let text = |f: &Flow| format!("{}", f.allow_done().unwrap_err());
        assert!(text(&flow).contains("test ще не проходив"));
        flow.on_write("a.rs");
        assert!(text(&flow).contains("неперевірені"));
        flow.on_build(false, false, false);
        assert!(text(&flow).contains("виправ"));
    }

    #[test]
    fn counts_failed_builds_in_a_row() {
        let mut flow = Flow::default();
        flow.on_build(false, false, false);
        flow.on_build(true, false, false);
        assert_eq!(flow.failed_builds, 2);
        flow.on_build(false, true, false);
        assert_eq!(flow.failed_builds, 0);
        // Попередження не є збоєм збірки: лічильник скидається.
        flow.on_build(true, false, false);
        flow.on_build(true, true, true);
        assert_eq!(flow.failed_builds, 0);
    }

    #[test]
    fn new_error_is_progress_and_repeats_are_not() {
        let mut flow = Flow::default();
        for headline in ["a", "a", "a", "b"] {
            flow.on_build(true, false, false);
            flow.on_error(headline);
        }
        assert_eq!(flow.failed_builds, 1);
        flow.on_build(true, false, false);
        flow.on_error("a");
        assert_eq!(flow.failed_builds, 2);
    }

    #[test]
    fn existing_file_must_be_read_first() {
        let mut flow = Flow::default();
        assert!(flow.allow_change("src/new.rs", false).is_ok());
        let error = flow.allow_change("src/a.rs", true).unwrap_err();
        assert!(format!("{error}").contains("read_file"));
        flow.on_read("./src/a.rs");
        assert!(flow.allow_change("src/a.rs", true).is_ok());
        assert!(flow.allow_change("src/b.rs", true).is_err());
        // Записаний самою моделлю файл вона знає.
        flow.on_write("src/b.rs");
        assert!(flow.allow_change("src/b.rs", true).is_ok());
    }

    #[test]
    fn reads_dependency_names() {
        let manifest = "[package]\nname = \"p\"\n[dependencies]\nserde_json = \"1\"\nwait-timeout = { version = \"0.2\" }\nold = { package = \"real-name\", version = \"1\" }\n[dev-dependencies]\nsimilar = \"3\"\n";
        let deps = dependencies(manifest);
        let pair = |d: &Dep| (d.code.clone(), d.package.clone());
        let got: Vec<_> = deps.iter().map(pair).collect();
        for want in [
            ("serde_json", "serde_json"),
            ("wait_timeout", "wait-timeout"),
            ("old", "real-name"),
            ("similar", "similar"),
        ] {
            assert!(
                got.contains(&(want.0.to_owned(), want.1.to_owned())),
                "{want:?} у {got:?}"
            );
        }
        assert!(dependencies("не toml {{").is_empty());
    }

    #[test]
    fn mentions_only_real_crate_paths() {
        assert!(mentions("use serde::Serialize;", "serde"));
        assert!(mentions("#[derive(serde::Serialize)]", "serde"));
        assert!(mentions("let x = ::serde::de::foo();", "serde"));
        assert!(!mentions("use serde_json::json;", "serde"));
        assert!(!mentions("use my_serde::x;", "serde"));
        assert!(!mentions("use crate::serde::x;", "serde"));
        assert!(!mentions("use std::fmt;", "serde"));
    }

    #[test]
    fn new_external_use_needs_docs_first() {
        let deps = dependencies("[dependencies]\nwait-timeout = \"0.2\"\n");
        let mut flow = Flow::default();
        let code = "use wait_timeout::ChildExt;\n";
        let error = flow.allow_code("", code, &deps).unwrap_err();
        let text = format!("{error}");
        assert!(
            text.contains("wait-timeout") && text.contains("docs"),
            "{text}"
        );
        // Код без зовнішніх крейтів і вже наявне використання не блокуються.
        assert!(flow.allow_code("", "use std::fmt;\n", &deps).is_ok());
        assert!(
            flow.allow_code(code, &format!("{code}fn a() {{}}\n"), &deps)
                .is_ok()
        );
        // Docs можна викликати і з дефісом, і з підкресленням.
        flow.on_docs("wait_timeout");
        assert!(flow.allow_code("", code, &deps).is_ok());
    }

    #[test]
    fn identical_docs_query_is_refused_once_repeated() {
        let mut flow = Flow::default();
        assert!(flow.begin_docs("similar", "from_lines").is_ok());
        assert!(flow.begin_docs("similar", "TextDiff").is_ok());
        let error = flow.begin_docs("similar", " FROM_LINES ").unwrap_err();
        assert!(format!("{error}").contains("уже був"), "{error}");
        assert!(flow.begin_docs("other", "from_lines").is_ok());
        assert!(flow.docs_blocked());
        flow.on_write("a.rs");
        assert!(!flow.docs_blocked());
    }

    #[test]
    fn failed_assert_limits_two_steps_or_until_write() {
        let mut flow = Flow::default();
        assert!(!flow.take_edit_only());
        flow.force_edit();
        assert!(flow.take_edit_only() && flow.take_edit_only());
        assert!(!flow.take_edit_only());
        flow.force_edit();
        flow.on_write("a.rs");
        assert!(!flow.take_edit_only());
    }

    #[test]
    fn truncated_answer_forces_a_short_edit() {
        let mut flow = Flow::default();
        flow.on_truncated(false);
        assert!(!flow.take_edit_only());
        flow.on_truncated(true);
        assert_eq!(flow.truncated, 2);
        assert!(flow.take_edit_only());
        flow.on_complete();
        assert_eq!(flow.truncated, 0);
    }

    #[test]
    fn repeated_read_is_flagged_until_write() {
        let mut flow = Flow::default();
        assert!(!flow.on_read("src/main.rs"));
        assert!(!flow.read_blocked());
        assert!(flow.on_read("./src/main.rs"));
        assert!(flow.read_blocked());
        flow.on_write("src/main.rs");
        assert!(!flow.read_blocked());
        assert!(!flow.on_read("src/main.rs"));
    }

    #[test]
    fn failed_run_blocks_done_until_write() {
        let mut flow = Flow::default();
        flow.on_build(true, true, false);
        assert!(flow.allow_done().is_ok() && !flow.must_write());
        flow.on_run_failed();
        assert!(flow.allow_done().is_err() && flow.must_write());
        flow.on_write("src/main.rs");
        assert!(!flow.must_write());
        flow.on_build(true, true, false);
        assert!(flow.allow_done().is_ok());
        assert_eq!(flow.failed_runs, 1);
    }

    #[test]
    fn reading_changes_nothing_else() {
        let mut flow = Flow::default();
        flow.on_read("src/a.rs");
        assert_eq!(flow.phase(), Phase::Explore);
    }
}
