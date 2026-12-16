//! Єдиний канал виводу агента: усе, що раніше йшло в `eprintln!`, іде сюди.
//!
//! Без підписника події друкуються в stderr, як і раніше. TUI (етап 7) ставить свого
//! (`set_sink` чи `channel`) і показує події у власних панелях.
//!
//! Підписник діє лише в потоці, що його поставив: тести не заважають одне одному, а потік
//! моделі в TUI ставить його сам. Підписник не повинен викликати `line` чи `chunk`
//! (повторний вхід).
use std::{
    cell::RefCell,
    fmt,
    io::{self, Write},
    rc::Rc,
    sync::mpsc,
};

/// Те, що агент показує людині.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// Повне повідомлення; перенос рядка в кінці додає той, хто показує.
    Line(String),
    /// Шматок відповіді моделі під час генерації, без переносу в кінці.
    Chunk(String),
}

/// Хто отримує події.
pub type Sink = Box<dyn FnMut(Event)>;

thread_local! {
    static SINK: RefCell<Option<Sink>> = const { RefCell::new(None) };
}

fn emit(event: Event) {
    SINK.with_borrow_mut(|slot| match slot {
        Some(sink) => sink(event),
        None => to_stderr(event),
    });
}

fn to_stderr(event: Event) {
    // Саме `eprintln!`/`eprint!`, а не `io::stderr()`: лише вони потрапляють під захоплення
    // виводу в `cargo test`, інакше тести засмічують термінал.
    match event {
        Event::Line(text) => eprintln!("{text}"),
        Event::Chunk(text) => eprint!("{text}"),
    }
}

/// Повідомлення; наприкінці рядка немає переносу, його додає той, хто показує.
pub fn line(args: fmt::Arguments<'_>) {
    emit(Event::Line(args.to_string()));
}

/// Шматок відповіді моделі.
pub fn chunk(text: &str) {
    emit(Event::Chunk(text.to_owned()));
}

/// `say!("крок {n}")` замість `eprintln!("крок {n}")`.
macro_rules! say {
    ($($arg:tt)*) => {
        $crate::console::line(format_args!($($arg)*))
    };
}
pub(crate) use say;

/// Ставить підписника для цього потоку й повертає попереднього.
pub fn set_sink(sink: impl FnMut(Event) + 'static) -> Option<Sink> {
    SINK.replace(Some(Box::new(sink)))
}

/// Повертає друк у stderr.
pub fn clear_sink() -> Option<Sink> {
    SINK.take()
}

/// Підписник, що кладе події в канал: приймач читає інший потік (UI).
pub fn channel() -> mpsc::Receiver<Event> {
    let (tx, rx) = mpsc::channel();
    set_sink(move |event| {
        // Приймач закрито: подія нікому не потрібна, агент не падає через це.
        let _ = tx.send(event);
    });
    rx
}

/// `Write` для `Chat::generate`: токени відповіді йдуть подіями `Chunk`. Недописаний
/// наприкінці символ UTF-8 чекає наступного шматка.
#[derive(Default)]
pub struct Writer {
    pending: Vec<u8>,
}

impl Write for Writer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.pending.extend_from_slice(bytes);
        let held = match std::str::from_utf8(&self.pending) {
            Err(error) if error.error_len().is_none() => self.pending.len() - error.valid_up_to(),
            _ => 0,
        };
        let ready = self.pending.len() - held;
        let text = String::from_utf8_lossy(&self.pending[..ready]).into_owned();
        self.pending.drain(..ready);
        if !text.is_empty() {
            chunk(&text);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for Writer {
    fn drop(&mut self) {
        if !self.pending.is_empty() {
            chunk(&String::from_utf8_lossy(&self.pending));
        }
    }
}

/// Повертає підписника, що був до `capture`.
struct Restore(Option<Sink>);

impl Drop for Restore {
    fn drop(&mut self) {
        SINK.set(self.0.take());
    }
}

/// Збирає події, поки йде `run`, і повертає попереднього підписника. Для тестів.
pub fn capture(run: impl FnOnce()) -> Vec<Event> {
    let events = Rc::new(RefCell::new(Vec::new()));
    let store = Rc::clone(&events);
    let _restore = Restore(set_sink(move |event| store.borrow_mut().push(event)));
    run();
    events.take()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_and_chunks_arrive_in_order() {
        let events = capture(|| {
            line(format_args!("a {}", 1));
            chunk("b");
            let n = 2;
            say!("c {n}");
        });
        assert_eq!(
            events,
            [
                Event::Line("a 1".into()),
                Event::Chunk("b".into()),
                Event::Line("c 2".into())
            ]
        );
    }

    #[test]
    fn writer_holds_back_half_a_character() {
        let events = capture(|| {
            let mut writer = Writer::default();
            writer.write_all(&[0xC3]).unwrap();
            writer.write_all(&[0xA9, b'!']).unwrap();
        });
        assert_eq!(events, [Event::Chunk("é!".into())]);
    }

    #[test]
    fn writer_replaces_broken_bytes() {
        let events = capture(|| {
            let mut writer = Writer::default();
            writer.write_all(&[b'a', 0xFF, b'b']).unwrap();
        });
        assert_eq!(events, [Event::Chunk("a\u{FFFD}b".into())]);
    }

    #[test]
    fn capture_restores_the_previous_sink() {
        let outer = capture(|| {
            let inner = capture(|| say!("in"));
            say!("out");
            assert_eq!(inner, [Event::Line("in".into())]);
        });
        assert_eq!(outer, [Event::Line("out".into())]);
    }

    /// Бібліотека не друкує повз канал: інакше рядок зіпсує екран TUI.
    #[test]
    fn library_prints_only_through_the_channel() {
        for (name, source) in [
            ("agent.rs", include_str!("agent.rs")),
            ("api.rs", include_str!("api.rs")),
            ("build.rs", include_str!("build.rs")),
            ("cancel.rs", include_str!("cancel.rs")),
            ("config.rs", include_str!("config.rs")),
            ("confirm.rs", include_str!("confirm.rs")),
            ("coverage.rs", include_str!("coverage.rs")),
            ("design.rs", include_str!("design.rs")),
            ("docs.rs", include_str!("docs.rs")),
            ("flow.rs", include_str!("flow.rs")),
            ("llm.rs", include_str!("llm.rs")),
            ("plan.rs", include_str!("plan.rs")),
            ("registry.rs", include_str!("registry.rs")),
            ("samples.rs", include_str!("samples.rs")),
            ("steps.rs", include_str!("steps.rs")),
            ("templates.rs", include_str!("templates.rs")),
            ("tools.rs", include_str!("tools.rs")),
            ("tui.rs", include_str!("tui.rs")),
        ] {
            for call in ["eprintln!(", "eprint!("] {
                assert!(!source.contains(call), "{name}: {call}");
            }
        }
    }

    #[test]
    fn channel_delivers_events() {
        // Лишає потік без підписника, навіть якщо перевірка впаде.
        let _restore = Restore(None);
        let rx = channel();
        say!("x");
        chunk("y");
        let got: Vec<Event> = rx.try_iter().collect();
        assert_eq!(got, [Event::Line("x".into()), Event::Chunk("y".into())]);
    }
}
