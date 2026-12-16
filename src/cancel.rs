//! Скасування поточної роботи (`Esc` у TUI, етап 7).
//!
//! UI тримає свою копію прапорця й ставить його, потік моделі підписується через `watch`.
//! Прапорець лишається піднятим, доки його не скине той, хто поставив: якщо помилку
//! десь проковтнули, наступна генерація чи `cargo` однаково зупиниться.
//! Без підписки нічого не скасовується. Підписка діє лише в потоці, що її зробив.
use std::{
    cell::RefCell,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

thread_local! {
    static FLAG: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Помилка скасування; відрізняється від інших через `downcast_ref`.
#[derive(Debug)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("скасовано")
    }
}

impl std::error::Error for Cancelled {}

/// Повертає попередню підписку, коли зникає.
pub struct Watch(Option<Arc<AtomicBool>>);

impl Drop for Watch {
    fn drop(&mut self) {
        FLAG.set(self.0.take());
    }
}

#[must_use = "підписка діє, доки живе результат"]
pub fn watch(flag: Arc<AtomicBool>) -> Watch {
    Watch(FLAG.replace(Some(flag)))
}

pub fn check() -> Result<(), Cancelled> {
    let raised = FLAG.with_borrow(|flag| {
        flag.as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    });
    if raised { Err(Cancelled) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_watched_raised_flag_cancels() {
        let flag = Arc::new(AtomicBool::new(true));
        assert!(check().is_ok());
        {
            let _watch = watch(Arc::clone(&flag));
            assert!(check().is_err());
            flag.store(false, Ordering::Relaxed);
            assert!(check().is_ok());
            flag.store(true, Ordering::Relaxed);
        }
        assert!(check().is_ok());
    }
}
