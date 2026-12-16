//! Підтвердження через канал: для UI в іншому потоці (TUI, етап 7).
//!
//! `channel` дає замикання того самого виду, що приймають `agent::run`, `plan::save` та інші,
//! тож їхні сигнатури не змінюються. Без явної відповіді «так» це «ні»: коли UI зник,
//! відкинув питання або роботу скасовано.
//!
//! Повідомлення `console`, надіслані до питання (наприклад, diff), уже лежать у своєму каналі,
//! коли питання прийшло: UI спершу вичитує їх, а тоді показує питання.
use crate::cancel;
use std::{
    sync::mpsc::{self, RecvTimeoutError},
    time::Duration,
};

/// Як часто під час очікування відповіді перевіряється скасування.
const POLL: Duration = Duration::from_millis(100);

/// Питання, на яке чекає потік агента.
pub struct Question {
    pub text: String,
    reply: mpsc::Sender<bool>,
}

impl Question {
    pub fn answer(self, yes: bool) {
        // Агент уже не чекає (скасовано): відповідь нікому не потрібна.
        let _ = self.reply.send(yes);
    }
}

pub fn channel() -> (impl FnMut(&str) -> bool + Send, mpsc::Receiver<Question>) {
    let (questions, receiver) = mpsc::channel();
    let ask = move |text: &str| {
        let (reply, answer) = mpsc::channel();
        let question = Question {
            text: text.to_owned(),
            reply,
        };
        if questions.send(question).is_err() {
            return false;
        }
        loop {
            if cancel::check().is_err() {
                return false;
            }
            match answer.recv_timeout(POLL) {
                Ok(yes) => return yes,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return false,
            }
        }
    };
    (ask, receiver)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        sync::{Arc, atomic::AtomicBool},
        thread,
    };

    #[test]
    fn answer_reaches_the_waiting_thread() {
        let (mut ask, questions) = channel();
        let agent = thread::spawn(move || [ask("a?"), ask("b?"), ask("c?")]);
        for (text, yes) in [("a?", true), ("b?", false)] {
            let question = questions.recv().unwrap();
            assert_eq!(question.text, text);
            question.answer(yes);
        }
        // Відкинуте без відповіді питання це «ні».
        drop(questions.recv().unwrap());
        assert_eq!(agent.join().unwrap(), [true, false, false]);
    }

    #[test]
    fn closed_ui_or_cancel_means_no() {
        let (mut ask, questions) = channel();
        {
            let _watch = cancel::watch(Arc::new(AtomicBool::new(true)));
            assert!(!ask("скасовано?"));
        }
        drop(questions);
        assert!(!ask("нікому?"));
    }
}
