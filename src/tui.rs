//! TUI (етап 7): чат, панель diff і рядок статусу. Модель ще не підключена (7.3):
//! екран лише показує події `console` і питання `confirm` зі своїх каналів.
use crate::{confirm::Question, console::Event};
use ratatui::{
    Frame,
    crossterm::event::{self, Event as TermEvent, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    layout::{Constraint, Layout},
    style::{Color, Style},
    text::Line,
    widgets::{Block, Paragraph},
};
use std::{
    io,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::Receiver,
    },
    time::Duration,
};

/// Скільки рядків чату лишається в пам'яті.
const MAX_LOG: usize = 1000;
/// Пауза між кадрами без вводу: не більше 20 кадрів/с.
const FRAME: Duration = Duration::from_millis(50);

pub struct App {
    model: String,
    mode: &'static str,
    step: String,
    log: Vec<String>,
    /// Останній рядок ще дописується шматками відповіді.
    partial: bool,
    diff: String,
    scroll: usize,
    question: Option<Question>,
    /// Піднімає `Esc`; потік моделі (7.3) підписується через `cancel::watch`
    /// і скидає прапорець перед новою роботою.
    cancel: Arc<AtomicBool>,
}

impl App {
    pub fn new(model: &str) -> Self {
        Self {
            model: model.to_owned(),
            mode: "PLAN",
            step: String::new(),
            log: Vec::new(),
            partial: false,
            diff: String::new(),
            scroll: 0,
            question: None,
            cancel: Arc::default(),
        }
    }

    pub fn on_event(&mut self, event: Event) {
        match event {
            Event::Line(text) => {
                for line in text.split('\n') {
                    if let Some(step) = line
                        .strip_prefix("--- ")
                        .and_then(|rest| rest.strip_suffix(" ---"))
                    {
                        self.step = step.to_owned();
                    }
                    self.log.push(line.to_owned());
                }
                self.partial = false;
            }
            Event::Chunk(text) => {
                for (i, part) in text.split('\n').enumerate() {
                    match self.log.last_mut() {
                        Some(last) if i == 0 && self.partial => last.push_str(part),
                        _ => self.log.push(part.to_owned()),
                    }
                }
                self.partial = true;
            }
        }
        let extra = self.log.len().saturating_sub(MAX_LOG);
        self.log.drain(..extra);
    }

    /// Останній рядок питання стає запитанням у статусі, решта (diff) іде в панель.
    pub fn ask(&mut self, question: Question) {
        let diff = question.text.rsplit_once('\n').map_or("", |(diff, _)| diff);
        self.diff = diff.to_owned();
        self.scroll = 0;
        self.question = Some(question);
    }

    fn answer(&mut self, yes: bool) {
        if let Some(question) = self.question.take() {
            question.answer(yes);
        }
    }

    /// `false`: вийти. Літери приймаються в обох розкладках.
    pub fn on_key(&mut self, key: KeyEvent) -> bool {
        // Windows надсилає і натискання, і відпускання клавіші.
        if key.kind != KeyEventKind::Press {
            return true;
        }
        match key.code {
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => return false,
            KeyCode::Up => self.scroll = self.scroll.saturating_sub(1),
            KeyCode::Down => {
                let last = self.diff.lines().count().saturating_sub(1);
                self.scroll = (self.scroll + 1).min(last);
            }
            KeyCode::Char('y' | 'Y' | 'н' | 'Н') => self.answer(true),
            KeyCode::Char('n' | 'N' | 'т' | 'Т') | KeyCode::Enter => self.answer(false),
            KeyCode::Esc => {
                self.cancel.store(true, Ordering::Relaxed);
                // Агент, що чекає на відповідь, теж має зупинитись.
                self.answer(false);
            }
            KeyCode::Tab => {
                self.mode = if self.mode == "PLAN" { "BUILD" } else { "PLAN" };
            }
            KeyCode::Char('q' | 'й') if self.question.is_none() => return false,
            _ => {}
        }
        true
    }
}

/// Переносить рядок за шириною панелі.
fn wrap(line: &str, width: usize) -> Vec<String> {
    let chars: Vec<char> = line
        .replace('\t', "    ")
        .replace('\r', "")
        .chars()
        .collect();
    if chars.is_empty() {
        return vec![String::new()];
    }
    chars
        .chunks(width.max(1))
        .map(|part| part.iter().collect())
        .collect()
}

pub fn render(frame: &mut Frame, app: &App) {
    let [body, status] =
        Layout::vertical([Constraint::Min(1), Constraint::Length(1)]).areas(frame.area());
    let [chat, diff] =
        Layout::horizontal([Constraint::Percentage(60), Constraint::Percentage(40)]).areas(body);

    // Чат завжди показує кінець.
    let width = usize::from(chat.width.saturating_sub(2));
    let height = usize::from(chat.height.saturating_sub(2));
    let mut lines: Vec<String> = app
        .log
        .iter()
        .rev()
        .flat_map(|line| wrap(line, width).into_iter().rev())
        .take(height)
        .collect();
    lines.reverse();
    let lines: Vec<Line> = lines.into_iter().map(Line::from).collect();
    frame.render_widget(
        Paragraph::new(lines).block(Block::bordered().title("Чат")),
        chat,
    );

    let width = usize::from(diff.width.saturating_sub(2));
    let patch: Vec<Line> = app
        .diff
        .lines()
        .skip(app.scroll)
        .flat_map(|line| {
            let color = match line.chars().next() {
                Some('+') => Color::Green,
                Some('-') => Color::Red,
                _ => Color::Reset,
            };
            wrap(line, width)
                .into_iter()
                .map(move |part| Line::styled(part, Style::new().fg(color)))
        })
        .take(usize::from(diff.height))
        .collect();
    frame.render_widget(
        Paragraph::new(patch).block(Block::bordered().title("Diff")),
        diff,
    );

    let text = match &app.question {
        Some(question) => format!("{} [y/N]", question.text.lines().last().unwrap_or_default()),
        None => {
            let mut parts = vec![app.mode, &app.model];
            if !app.step.is_empty() {
                parts.push(&app.step);
            }
            if app.cancel.load(Ordering::Relaxed) {
                parts.push("скасовано");
            }
            parts.push("Tab: режим, Esc: стоп, q: вихід");
            parts.join(" | ")
        }
    };
    frame.render_widget(Paragraph::new(text), status);
}

/// Показує екран, доки людина не вийде; термінал відновлюється й після помилки.
pub fn run(
    model: &str,
    events: &Receiver<Event>,
    questions: &Receiver<Question>,
) -> io::Result<()> {
    let mut app = App::new(model);
    app.on_event(Event::Line("Модель ще не підключена (7.3).".to_owned()));
    let mut terminal = ratatui::try_init()?;
    let result = (|| -> io::Result<()> {
        loop {
            // Спершу питання, потім події: усе надіслане до питання вже в каналі.
            let question = if app.question.is_none() {
                questions.try_recv().ok()
            } else {
                None
            };
            events.try_iter().for_each(|event| app.on_event(event));
            if let Some(question) = question {
                app.ask(question);
            }
            terminal.draw(|frame| render(frame, &app))?;
            if event::poll(FRAME)?
                && let TermEvent::Key(key) = event::read()?
                && !app.on_key(key)
            {
                return Ok(());
            }
        }
    })();
    ratatui::restore();
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::confirm;
    use ratatui::{Terminal, backend::TestBackend};
    use std::thread;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn screen(app: &App) -> String {
        let mut terminal = Terminal::new(TestBackend::new(80, 8)).unwrap();
        terminal.draw(|frame| render(frame, app)).unwrap();
        let cells = terminal.backend().buffer().content();
        cells.iter().map(|cell| cell.symbol()).collect()
    }

    #[test]
    fn chunks_join_and_chat_follows_the_end() {
        let mut app = App::new("qwen");
        app.on_event(Event::Line("перший".into()));
        app.on_event(Event::Line("\n--- крок 2/20: код ---".into()));
        app.on_event(Event::Chunk("при".into()));
        app.on_event(Event::Chunk("віт\nсвіт".into()));
        assert_eq!(app.log[app.log.len() - 2..], ["привіт", "світ"]);
        for i in 0..20 {
            app.on_event(Event::Line(format!("рядок {i};")));
        }
        let shown = screen(&app);
        assert!(shown.contains("рядок 19;") && !shown.contains("перший"));
        assert!(shown.contains("PLAN | qwen | крок 2/20: код"));
    }

    #[test]
    fn tab_switches_mode_and_esc_cancels() {
        let mut app = App::new("qwen");
        assert!(screen(&app).contains("PLAN | qwen | Tab"));
        assert!(app.on_key(key(KeyCode::Tab)));
        assert!(screen(&app).contains("BUILD | qwen"));
        assert!(app.on_key(key(KeyCode::Tab)));
        assert!(app.on_key(key(KeyCode::Esc)));
        assert!(app.cancel.load(Ordering::Relaxed));
        assert!(screen(&app).contains("PLAN | qwen | скасовано"));

        let (mut ask, questions) = confirm::channel();
        let agent = thread::spawn(move || ask("Запустити cargo test?"));
        app.ask(questions.recv().unwrap());
        assert!(app.on_key(key(KeyCode::Esc)));
        assert!(!agent.join().unwrap());
    }

    #[test]
    fn question_shows_diff_and_takes_the_answer() {
        let (mut ask, questions) = confirm::channel();
        let agent = thread::spawn(move || ask("-old\n+new\nЗастосувати зміну в f?"));
        let mut app = App::new("qwen");
        app.ask(questions.recv().unwrap());
        let shown = screen(&app);
        assert!(shown.contains("+new") && shown.contains("Застосувати зміну в f? [y/N]"));
        // Поки є питання, `q` не виходить.
        assert!(app.on_key(key(KeyCode::Char('q'))));
        assert!(app.on_key(key(KeyCode::Char('н'))));
        assert!(agent.join().unwrap());
        assert!(!app.on_key(key(KeyCode::Char('й'))));
    }
}
