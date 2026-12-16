use crate::console::say;
use crate::{cancel, config::Config, templates::Family};
use anyhow::{Context, Result, ensure};
use llama_cpp_2::{
    context::{
        LlamaContext,
        params::LlamaContextParams,
        session::{LlamaStateSeqFlags, SeqState},
    },
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{LlamaModel, params::LlamaModelParams},
    sampling::LlamaSampler,
    token::{LlamaToken, data::LlamaTokenData, data_array::LlamaTokenDataArray},
};
use std::{
    io::Write,
    num::NonZeroU32,
    time::{Duration, Instant},
};

pub const N_BATCH: usize = 512;

#[derive(Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    /// Скільки токенів запиту взято зі знімка.
    pub reused_tokens: usize,
    pub prompt_time: Duration,
    pub output_tokens: usize,
    pub output_time: Duration,
    /// Частина `output_time` на вибір токенів (граматика, температура).
    pub sample_time: Duration,
}

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "запит {} ток. ({} з кешу) за {:.1} с | відповідь {} ток., {:.1} ток./с (вибір токенів {:.1} з {:.1} с)",
            self.prompt_tokens,
            self.reused_tokens,
            self.prompt_time.as_secs_f64(),
            self.output_tokens,
            self.output_tokens as f64 / self.output_time.as_secs_f64().max(0.001),
            self.sample_time.as_secs_f64(),
            self.output_time.as_secs_f64(),
        )
    }
}

/// Пише лише завершені символи UTF-8: токен може розрізати літеру навпіл.
fn write_utf8(pending: &mut Vec<u8>, out: &mut impl Write) -> std::io::Result<()> {
    loop {
        let (valid, invalid) = match std::str::from_utf8(pending) {
            Ok(text) => (text.len(), None),
            Err(e) => (e.valid_up_to(), e.error_len()),
        };
        out.write_all(&pending[..valid])?;
        pending.drain(..valid);
        // `None` означає, що символ ще не дійшов повністю.
        let Some(bad) = invalid else { break };
        pending.drain(..bad);
        out.write_all("\u{FFFD}".as_bytes())?;
    }
    out.flush()
}

/// Скільки токенів перед межею не зберігати: на стику текстів токени можуть злитися.
const BOUNDARY_MARGIN: usize = 4;

/// Знімок стану контексту після обробки `tokens`.
struct Checkpoint {
    tokens: Vec<LlamaToken>,
    state: SeqState,
}

/// Найбільша довжина знімка стану в токенах; 0 вимикає кеш.
///
/// Gemma 4 має ковзне вікно уважання 512 токенів. Виміряно: відновлення знімка до вікна
/// точне (KL 0 на межах 1-512), після нього відхиляється (KL 0.008 на 513, 0.032 на 600,
/// 0.013 на 806) при підлозі шуму 0.008 від зміни розміру чанка. Причину не встановлено
/// (клітинки старші за вікно не зберігаються, `state_write` у llama.cpp; можливо порядок
/// підсумовування, можливо втрата інформації), далі не досліджується (3.11 закрито).
/// Тому для Gemma беремо лише префікси з запасом під вікно. У Qwen (гібрид з рекурентними
/// шарами) відновлення точне на будь-якій довжині.
pub fn cache_limit(family: Family) -> usize {
    match family {
        Family::Qwen => usize::MAX,
        Family::Gemma => 448,
    }
}

/// Чи кешує сімейство хоч щось.
pub fn uses_prefix_cache(family: Family) -> bool {
    cache_limit(family) > 0
}

/// Найдовший знімок, з якого починається новий запит.
fn best_prefix<T: PartialEq>(saved: &[&[T]], tokens: &[T]) -> Option<usize> {
    (0..saved.len())
        .filter(|&i| saved[i].len() < tokens.len() && tokens.starts_with(saved[i]))
        .max_by_key(|&i| saved[i].len())
}

fn common_len<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Чи закінчується вивід хвостом, що повторюється (від 1 до 48 токенів, щонайменше
/// 6 разів і 60 токенів). Так модель зациклюється: без зупинки вона лишень витрачає
/// решту `max_tokens` (у прогоні 1024 токени, 223 с) і дає непридатний JSON.
fn is_looping<T: PartialEq>(out: &[T]) -> bool {
    const MIN_SPAN: usize = 60;
    const MIN_REPEATS: usize = 6;
    (1..=48).any(|period| {
        let span = period * MIN_SPAN.div_ceil(period).max(MIN_REPEATS);
        out.len() >= span && {
            let tail = &out[out.len() - span..];
            tail.chunks(period).all(|chunk| chunk == &tail[..period])
        }
    })
}

/// Чи дозволяє граматика цей токен у поточному стані. Стан не змінюється.
pub fn token_allowed(grammar: &mut LlamaSampler, token: LlamaToken) -> bool {
    let mut one = LlamaTokenDataArray::new(vec![LlamaTokenData::new(token, 0.0, 0.0)], false);
    one.apply_sampler(grammar);
    one.data[0].logit() != f32::NEG_INFINITY
}

/// Спершу вибір без граматики (швидко), граматика перевіряє лише обраний токен.
/// Лише при відмові граматика накладається на весь словник (повільно, але рідко).
fn pick(
    ctx: &LlamaContext,
    idx: i32,
    free: &mut LlamaSampler,
    grammar: Option<&mut LlamaSampler>,
) -> LlamaToken {
    let token = free.sample(ctx, idx);
    let Some(grammar) = grammar else {
        return token;
    };
    if token_allowed(grammar, token) {
        return token;
    }
    let mut all = ctx.token_data_array_ith(idx);
    all.apply_sampler(grammar);
    free.apply(&mut all);
    all.selected_token().unwrap_or(token)
}

/// Модель у пам'яті.
pub struct Engine {
    // Порядок полів: модель звільняється раніше за backend.
    model: LlamaModel,
    backend: LlamaBackend,
    family: Family,
}

impl Engine {
    pub fn load(cfg: &Config) -> Result<Self> {
        let family =
            Family::detect(&cfg.model).context("невідома модель: потрібна Qwen або Gemma")?;
        ensure!(cfg.model.is_file(), "немає файлу {}", cfg.model.display());
        let mut backend = LlamaBackend::init()?;
        backend.void_logs();
        let params = LlamaModelParams::default().with_n_gpu_layers(0);
        let model = LlamaModel::load_from_file(&backend, &cfg.model, &params)?;
        Ok(Self {
            model,
            backend,
            family,
        })
    }

    fn tokenize(&self, text: &str) -> Vec<LlamaToken> {
        self.model.vocab().tokenize(text.as_bytes(), true, true)
    }

    /// Розмір повного промпту в токенах.
    pub fn count_tokens(&self, system: &str, user: &str) -> usize {
        self.tokenize(&self.family.prompt(system, user)).len()
    }

    /// Контекст, що перевикористовує вже оброблений початок запитів.
    pub fn session(&self, cfg: &Config) -> Result<Session<'_>> {
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(cfg.n_ctx))
            .with_n_batch(N_BATCH as u32)
            .with_n_threads(cfg.threads)
            .with_n_threads_batch(cfg.threads);
        Ok(Session {
            engine: self,
            ctx: self.model.new_context(&self.backend, ctx_params)?,
            system: None,
            latest: None,
            pinned: String::new(),
            task: None,
        })
    }
}

/// Те, що потрібно циклу `task` від моделі. Окремо від `Engine`, щоб тести
/// підставляли заздалегідь написані відповіді (`tests/scripted.rs`).
pub trait Model {
    /// Розмір повного промпту в токенах.
    fn count_tokens(&self, system: &str, user: &str) -> usize;
    fn chat(&self, cfg: &Config) -> Result<Box<dyn Chat + '_>>;
}

/// Один контекст генерації.
pub trait Chat {
    fn pin(&mut self, user_start: &str);
    fn generate(
        &mut self,
        cfg: &Config,
        system: &str,
        user: &str,
        grammar: Option<&str>,
        out: &mut dyn Write,
    ) -> Result<Stats>;
}

impl Model for Engine {
    fn count_tokens(&self, system: &str, user: &str) -> usize {
        Engine::count_tokens(self, system, user)
    }

    fn chat(&self, cfg: &Config) -> Result<Box<dyn Chat + '_>> {
        Ok(Box::new(self.session(cfg)?))
    }
}

impl Chat for Session<'_> {
    fn pin(&mut self, user_start: &str) {
        Session::pin(self, user_start);
    }

    fn generate(
        &mut self,
        cfg: &Config,
        system: &str,
        user: &str,
        grammar: Option<&str>,
        mut out: &mut dyn Write,
    ) -> Result<Stats> {
        Session::generate(self, cfg, system, user, grammar, &mut out)
    }
}

/// Спосіб обробки запиту в діагностиці кешу.
#[derive(Debug, Clone, Copy)]
pub enum Probe {
    /// Один суцільний прохід.
    Whole,
    /// Суцільний прохід чанками по стількох токенів: нешкідливе збурення для виміру шуму.
    WholeChunked(usize),
    /// Два проходи: `[0, cut)` і `[cut, len)`.
    Split(usize),
    /// Як `Split`, але між проходами стан зберігається й відновлюється.
    SplitRestored(usize),
}

pub struct Session<'a> {
    engine: &'a Engine,
    ctx: LlamaContext<'a>,
    /// Стан після системної інструкції: переживає обрізання історії.
    system: Option<Checkpoint>,
    /// Стан перед кінцем попереднього запиту.
    latest: Option<Checkpoint>,
    /// Незмінний початок `user` (завдання й картки API) і стан після нього:
    /// переживає заміну історії, після якої `latest` уже не префікс.
    pinned: String,
    task: Option<Checkpoint>,
}

// TUI (етап 7) тримає модель в окремому потоці. Якщо після оновлення `llama-cpp-2`
// ці типи перестануть передаватись між потоками, це покаже вже компіляція.
const _: () = {
    const fn send<T: Send>() {}
    const fn sync<T: Sync>() {}
    send::<Engine>();
    sync::<Engine>();
    send::<Session<'static>>();
};

impl Session<'_> {
    /// Запам'ятовує початок `user`, спільний для всіх наступних запитів.
    pub fn pin(&mut self, user_start: &str) {
        self.pinned = user_start.to_owned();
        self.task = None;
    }

    /// Повертає контекст до найдовшого відомого початку і дає його довжину.
    fn restore(&mut self, tokens: &[LlamaToken]) -> usize {
        self.ctx.clear_kv_cache();
        let saved: Vec<&Checkpoint> = self
            .system
            .iter()
            .chain(&self.task)
            .chain(&self.latest)
            .collect();
        let prefixes: Vec<&[LlamaToken]> = saved.iter().map(|c| c.tokens.as_slice()).collect();
        let Some(best) = best_prefix(&prefixes, tokens) else {
            return 0;
        };
        if self.ctx.state_seq_set(&saved[best].state, 0).is_ok() {
            saved[best].tokens.len()
        } else {
            // Невдале відновлення не повинно лишати половину стану.
            self.ctx.clear_kv_cache();
            0
        }
    }

    /// Обробляє `tokens[from..to]`; логіти потрібні лише для кінця запиту.
    fn decode(
        &mut self,
        batch: &mut LlamaBatch,
        tokens: &[LlamaToken],
        from: usize,
        to: usize,
    ) -> Result<()> {
        self.decode_chunked(batch, tokens, from, to, N_BATCH)
    }

    /// Те саме, але чанками по `chunk` токенів (`chunk` ≤ `N_BATCH`).
    fn decode_chunked(
        &mut self,
        batch: &mut LlamaBatch,
        tokens: &[LlamaToken],
        from: usize,
        to: usize,
        chunk_size: usize,
    ) -> Result<()> {
        ensure!(
            0 < chunk_size && chunk_size <= N_BATCH,
            "хибний чанк {chunk_size}"
        );
        for (i, chunk) in tokens[from..to].chunks(chunk_size).enumerate() {
            cancel::check()?;
            batch.clear();
            for (j, &token) in chunk.iter().enumerate() {
                let pos = from + i * chunk_size + j;
                batch.add(token, i32::try_from(pos)?, &[0], pos + 1 == tokens.len())?;
            }
            self.ctx.decode(batch)?;
        }
        Ok(())
    }

    fn checkpoint(&self, tokens: &[LlamaToken]) -> Result<Checkpoint> {
        Ok(Checkpoint {
            tokens: tokens.to_vec(),
            state: self.ctx.state_seq_get(0, LlamaStateSeqFlags::empty())?,
        })
    }

    /// Довжина незмінної частини запиту.
    fn boundary(&self, tokens: &[LlamaToken], system: &str, user: &str) -> usize {
        let open = self
            .engine
            .tokenize(&self.engine.family.open_prompt(system, user));
        common_len(tokens, &open)
            .saturating_sub(BOUNDARY_MARGIN)
            .min(tokens.len() - 1)
    }

    /// Обробляє весь запит; після виклику в контексті є логіти останнього токена.
    /// Дає токени запиту, скільки взято з кешу, і час обробки.
    fn prefill(
        &mut self,
        cfg: &Config,
        system: &str,
        user: &str,
        batch: &mut LlamaBatch,
    ) -> Result<(Vec<LlamaToken>, usize, Duration)> {
        let engine = self.engine;
        let tokens = engine.tokenize(&engine.family.prompt(system, user));
        ensure!(
            !tokens.is_empty() && tokens.len() + cfg.max_tokens <= cfg.n_ctx as usize,
            "запит ({} токенів) не вміщується в контекст",
            tokens.len()
        );

        let started = Instant::now();
        if cache_limit(engine.family) == 0 {
            self.ctx.clear_kv_cache();
            self.decode(batch, &tokens, 0, tokens.len())?;
            return Ok((tokens, 0, started.elapsed()));
        }

        let limit = cache_limit(engine.family);
        let reused = self.restore(&tokens);
        let mut done = reused;

        let system_end = self.boundary(&tokens, system, "");
        if done < system_end {
            self.decode(batch, &tokens, done, system_end)?;
            if system_end <= limit {
                self.system = Some(self.checkpoint(&tokens[..system_end])?);
            }
            done = system_end;
        }
        if !self.pinned.is_empty() && user.starts_with(&self.pinned) {
            let task_end = self.boundary(&tokens, system, &self.pinned);
            if done < task_end {
                self.decode(batch, &tokens, done, task_end)?;
                if task_end <= limit {
                    self.task = Some(self.checkpoint(&tokens[..task_end])?);
                }
                done = task_end;
            }
        }
        let stable_end = self.boundary(&tokens, system, user);
        if done < stable_end {
            self.decode(batch, &tokens, done, stable_end)?;
            if stable_end <= limit {
                self.latest = Some(self.checkpoint(&tokens[..stable_end])?);
            }
            done = stable_end;
        }
        self.decode(batch, &tokens, done, tokens.len())?;
        Ok((tokens, reused, started.elapsed()))
    }

    /// Діагностика: логіти останнього токена запиту за заданим способом обробки.
    /// Усі способи починають із порожнього контексту й не торкаються знімків сесії.
    pub fn probe_logits(
        &mut self,
        cfg: &Config,
        system: &str,
        user: &str,
        probe: Probe,
    ) -> Result<Vec<f32>> {
        let engine = self.engine;
        let tokens = engine.tokenize(&engine.family.prompt(system, user));
        ensure!(
            !tokens.is_empty() && tokens.len() + cfg.max_tokens <= cfg.n_ctx as usize,
            "запит ({} токенів) не вміщується в контекст",
            tokens.len()
        );
        let mut batch = LlamaBatch::new(N_BATCH, 1);
        self.ctx.clear_kv_cache();
        match probe {
            Probe::Whole => self.decode(&mut batch, &tokens, 0, tokens.len())?,
            Probe::WholeChunked(size) => {
                self.decode_chunked(&mut batch, &tokens, 0, tokens.len(), size)?
            }
            Probe::Split(cut) | Probe::SplitRestored(cut) => {
                ensure!(0 < cut && cut < tokens.len(), "cut {cut} поза запитом");
                self.decode(&mut batch, &tokens, 0, cut)?;
                if matches!(probe, Probe::SplitRestored(_)) {
                    // Те саме обчислення, але стан пройшов через знімок.
                    let saved = self.checkpoint(&tokens[..cut])?;
                    self.ctx.clear_kv_cache();
                    self.ctx.state_seq_set(&saved.state, 0)?;
                }
                self.decode(&mut batch, &tokens, cut, tokens.len())?;
            }
        }
        Ok(self.ctx.get_logits_ith(batch.n_tokens() - 1).to_vec())
    }

    /// Логіти першого токена відповіді: для перевірки кешу без шуму вибору.
    pub fn first_logits(&mut self, cfg: &Config, system: &str, user: &str) -> Result<Vec<f32>> {
        let mut batch = LlamaBatch::new(N_BATCH, 1);
        self.prefill(cfg, system, user, &mut batch)?;
        Ok(self.ctx.get_logits_ith(batch.n_tokens() - 1).to_vec())
    }

    /// `grammar` (GBNF з коренем `root`) обмежує форму відповіді.
    pub fn generate(
        &mut self,
        cfg: &Config,
        system: &str,
        user: &str,
        grammar: Option<&str>,
        out: &mut impl Write,
    ) -> Result<Stats> {
        cancel::check()?;
        let engine = self.engine;
        let vocab = engine.model.vocab();
        let mut batch = LlamaBatch::new(N_BATCH, 1);
        let (tokens, reused, prompt_time) = self.prefill(cfg, system, user, &mut batch)?;

        let mut grammar = grammar
            .map(|text| LlamaSampler::grammar(&engine.model, text, "root"))
            .transpose()?;
        let mut free = LlamaSampler::chain_simple(vec![
            LlamaSampler::temp(cfg.temperature),
            LlamaSampler::dist(42),
        ]);
        let started = Instant::now();
        let mut pending = Vec::new();
        let mut output_tokens = 0;
        let mut produced: Vec<LlamaToken> = Vec::new();
        let mut sample_time = Duration::ZERO;
        for pos in (i32::try_from(tokens.len())?..).take(cfg.max_tokens) {
            cancel::check()?;
            let sampling = Instant::now();
            let token = pick(&self.ctx, batch.n_tokens() - 1, &mut free, grammar.as_mut());
            sample_time += sampling.elapsed();
            if vocab.is_eog(token) {
                break;
            }
            // Токен уже пройшов перевірку граматикою.
            if let Some(grammar) = grammar.as_mut() {
                grammar.accept(token);
            }
            output_tokens += 1;
            produced.push(token);
            pending.extend(vocab.token_to_piece(token, false, None));
            write_utf8(&mut pending, out)?;
            if is_looping(&produced) {
                say!("\nувага: відповідь зациклилась, генерацію зупинено");
                break;
            }
            batch.clear();
            batch.add(token, pos, &[0], true)?;
            self.ctx.decode(&mut batch)?;
        }
        writeln!(out)?;
        // Для тестів без моделі: повні відповіді справжнього прогону.
        if let Some(path) = std::env::var_os("AGENT_RECORD") {
            let answer: Vec<u8> = produced
                .iter()
                .flat_map(|&token| vocab.token_to_piece(token, false, None))
                .collect();
            record(path.as_ref(), &String::from_utf8_lossy(&answer))?;
        }
        Ok(Stats {
            prompt_tokens: tokens.len(),
            reused_tokens: reused,
            prompt_time,
            output_tokens,
            output_time: started.elapsed(),
            sample_time,
        })
    }
}

/// Дописує відповідь рядком `{"answer": "..."}`.
fn record(path: &std::path::Path, answer: &str) -> Result<()> {
    let mut file = std::fs::File::options()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("не вдалося відкрити {}", path.display()))?;
    writeln!(file, "{}", serde_json::json!({ "answer": answer }))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_for_whole_character() {
        let bytes = "ї".as_bytes();
        let (mut pending, mut out) = (vec![bytes[0]], Vec::new());
        write_utf8(&mut pending, &mut out).unwrap();
        assert!(out.is_empty());
        pending.push(bytes[1]);
        write_utf8(&mut pending, &mut out).unwrap();
        assert_eq!(out, bytes);
        assert!(pending.is_empty());
    }

    #[test]
    fn replaces_broken_bytes() {
        let (mut pending, mut out) = (vec![b'a', 0xFF, b'b'], Vec::new());
        write_utf8(&mut pending, &mut out).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "a\u{FFFD}b");
    }

    #[test]
    fn detects_repeating_tail() {
        let mut out: Vec<u32> = (100..200).collect();
        assert!(!is_looping(&out));
        out.extend((1..=10).cycle().take(50));
        assert!(!is_looping(&out), "п'ять повторів по 10 токенів ще не цикл");
        out.extend((1..=10).cycle().take(10));
        assert!(is_looping(&out));
        assert!(is_looping(&[7; 60]));
        assert!(!is_looping(&[7; 59]));
        assert!(!is_looping::<u32>(&[]));
    }

    #[test]
    fn picks_longest_matching_checkpoint() {
        let saved: [&[u8]; 3] = [&[1], &[1, 2], &[9]];
        assert_eq!(best_prefix(&saved, &[1, 2, 3]), Some(1));
        assert_eq!(best_prefix(&saved, &[1, 5]), Some(0));
        // Увесь запит не можна взяти з кешу: потрібні логіти.
        assert_eq!(best_prefix(&saved, &[9]), None);
    }

    #[test]
    fn stats_show_sampling_share() {
        let stats = Stats {
            prompt_tokens: 10,
            reused_tokens: 4,
            prompt_time: Duration::from_secs(1),
            output_tokens: 8,
            output_time: Duration::from_secs(2),
            sample_time: Duration::from_millis(500),
        };
        let text = stats.to_string();
        assert!(text.ends_with("4.0 ток./с (вибір токенів 0.5 з 2.0 с)"));
    }

    #[test]
    fn missing_model_is_error() {
        let cfg = Config {
            model: "no-such-qwen.gguf".into(),
            ..Config::default()
        };
        assert!(Engine::load(&cfg).is_err());
    }
}
