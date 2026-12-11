//! Перевірки кешу початку запиту на справжній моделі.
//! Запуск: AGENT_TEST_MODEL=<...gguf> cargo test --release --test prefix_cache -- --ignored --nocapture
//!
//! Є два різні джерела розбіжностей, і їх не можна змішувати:
//! 1. Збереження/відновлення стану (`state_seq_get/set`) має бути ТОЧНИМ: це копія пам'яті.
//!    Перевіряється порівнянням `Split` і `SplitRestored` з однаковою межею: обчислення ті самі,
//!    тож будь-яка помітна різниця означає помилку знімка.
//! 2. Інше групування токенів у батчах (`Whole` проти `Split`) може трохи міняти логіти через
//!    порядок обчислень. Це шум, його міряємо розбіжністю розподілів (KL) і збігом top-1,
//!    а не максимумом по всьому словнику: максимум живе в хвості слабких токенів.
use rust_local_agent::{
    config::Config,
    llm::{Engine, Probe, cache_limit, uses_prefix_cache},
    templates::Family,
};
use std::sync::OnceLock;

const SYSTEM: &str = "You are a helpful Rust agent. Answer with one tool call at a time.";
const FIRST: &str = "TASK: add a function that sums two numbers\n\n";
const SECOND_TAIL: &str = "RESULT: file src/main.rs was read successfully";
const THIRD: &str = "TASK: something completely different from before";

/// Допуски: KL між розподілами та рівність top-1, коли лідер помітний.
const EXACT_KL: f64 = 1e-6;
/// Виміряно на Windows: Qwen 0.021, Gemma 0.049 (межа в 1 токен, найгірший випадок); запас ×2.
const NOISE_KL: f64 = 0.1;
/// Якщо два найкращі токени ближчі за це (у логітах), їх порядок може змінити шум.
const TIE_MARGIN: f32 = 0.5;
/// Мінімальний допуск для відновлення, коли виміряна підлога шуму випадково нульова.
const MIN_NOISE_FLOOR: f64 = 0.02;

fn test_cfg() -> Config {
    Config {
        model: std::env::var("AGENT_TEST_MODEL").unwrap().into(),
        n_ctx: 2048,
        max_tokens: 24,
        ..Config::default()
    }
}

fn shared_engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| Engine::load(&test_cfg()).unwrap())
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let max = x.iter().copied().fold(f32::MIN, f32::max) as f64;
    let lse = max + x.iter().map(|&v| (v as f64 - max).exp()).sum::<f64>().ln();
    x.iter().map(|&v| v as f64 - lse).collect()
}

/// KL(p ‖ q) між розподілами, заданими логітами.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let (lp, lq) = (log_softmax(p), log_softmax(q));
    lp.iter()
        .zip(&lq)
        .map(|(a, b)| a.exp() * (a - b))
        .sum::<f64>()
        .max(0.0)
}

/// Індекс найбільшого логіта та відрив від другого.
fn top1_and_margin(x: &[f32]) -> (usize, f32) {
    let (mut best, mut second) = (0, f32::MIN);
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            second = x[best];
            best = i;
        } else if i != best && v > second {
            second = v;
        }
    }
    (best, x[best] - second)
}

/// Розподіли однакові в межах `max_kl`, а top-1 збігається, якщо лідер не в «нічиїй».
/// Провали збираються, а не падають одразу: за один прогін видно всі межі.
fn check(label: &str, reference: &[f32], other: &[f32], max_kl: f64, failures: &mut Vec<String>) {
    let d = kl(reference, other);
    let ((r, margin), (o, _)) = (top1_and_margin(reference), top1_and_margin(other));
    println!("{label}: KL {d:.3e}, top-1 {r} / {o}, відрив {margin:.2}");
    if d > max_kl {
        failures.push(format!("{label}: KL {d} > {max_kl}"));
    }
    if r != o && margin >= TIE_MARGIN {
        failures.push(format!("{label}: top-1 {r} → {o} при відриві {margin}"));
    }
}

/// Перевіряє точність знімка й шум батчів для одного запиту на заданих межах.
fn exact_report(user: &str, cuts: impl Fn(usize) -> Vec<usize>) {
    let cfg = test_cfg();
    let engine = shared_engine();
    let len = engine.count_tokens(SYSTEM, user);
    println!("запит {len} токенів");
    assert!(len > 20, "запит закороткий для перевірки: {len}");
    let probe = |p: Probe| {
        engine
            .session(&cfg)
            .unwrap()
            .probe_logits(&cfg, SYSTEM, user, p)
            .unwrap()
    };
    let mut failures = Vec::new();

    // 0. Відтворюваність: без неї жоден допуск нижче нічого не означає.
    let whole = probe(Probe::Whole);
    check(
        "whole vs whole",
        &whole,
        &probe(Probe::Whole),
        EXACT_KL,
        &mut failures,
    );

    for cut in cuts(len) {
        let split = probe(Probe::Split(cut));
        let restored = probe(Probe::SplitRestored(cut));
        // 1. Знімок: ті самі обчислення, різниця може бути лише від помилки збереження.
        let label = format!("split({cut}) vs restored({cut})");
        check(&label, &split, &restored, EXACT_KL, &mut failures);
        // 2. Шум батчів: допуск м'якший, але це все ще розподіл, а не максимум по словнику.
        let label = format!("whole vs split({cut})");
        check(&label, &whole, &split, NOISE_KL, &mut failures);
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

/// Текст приблизно потрібної довжини в токенах (за підрахунком моделі).
fn long_user(min_tokens: usize) -> String {
    let engine = shared_engine();
    let mut user = String::from(FIRST);
    let mut n = 0;
    while engine.count_tokens(SYSTEM, &user) < min_tokens {
        n += 1;
        user.push_str(&format!(
            "RESULT {n}: file src/module_{n}.rs was read successfully and has {} lines\n",
            n * 7
        ));
    }
    user
}

#[test]
#[ignore = "потрібна модель GGUF"]
fn restore_is_exact() {
    let user = format!("{FIRST}{SECOND_TAIL}\n{SECOND_TAIL}\n{SECOND_TAIL}");
    exact_report(&user, |len| vec![1, len / 4, len / 2, len - 1]);
}

/// Запит довший за вікно SWA Gemma (512). Знімок після вікна не обов'язково ідентичний
/// (клітинки старші за вікно не зберігаються, пам'ять компактніша, порядок підсумовування
/// в уважності інший), тому вимога «KL = 0» тут хибна. Міряємо шум нешкідливими
/// збуреннями (інший розмір чанка, без знімків) і вимагаємо, щоб відновлення
/// відхилялося від суцільного проходу не більше за них.
#[test]
#[ignore = "потрібна модель GGUF; повільний (кілька хвилин)"]
fn restore_matches_noise_floor() {
    let cfg = test_cfg();
    let engine = shared_engine();
    let user = long_user(800);
    let len = engine.count_tokens(SYSTEM, &user);
    println!("запит {len} токенів");
    let probe = |p: Probe| {
        engine
            .session(&cfg)
            .unwrap()
            .probe_logits(&cfg, SYSTEM, &user, p)
            .unwrap()
    };
    let whole = probe(Probe::Whole);

    let mut floor = 0.0_f64;
    for size in [64, 128, 256] {
        let d = kl(&whole, &probe(Probe::WholeChunked(size)));
        println!("шум: суцільний прохід чанками по {size}: KL {d:.3e}");
        floor = floor.max(d);
    }
    let allowed = (2.0 * floor).max(MIN_NOISE_FLOOR);
    println!("шумова підлога {floor:.3e}, допуск для відновлення {allowed:.3e}");

    let limit = cache_limit(Family::detect(&cfg.model).unwrap());
    let mut failures = Vec::new();
    for cut in [300, 512, 513, 600, len - 1] {
        let restored = probe(Probe::SplitRestored(cut));
        let label = format!("whole vs restored({cut})");
        if cut <= limit {
            check(&label, &whole, &restored, allowed, &mut failures);
        } else {
            // Лише інформація: за межею `cache_limit` знімки не використовуються
            // (Gemma, 3.11 закрито без з'ясування причини).
            check(&label, &whole, &restored, f64::INFINITY, &mut Vec::new());
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
#[ignore = "потрібна модель GGUF"]
fn cached_logits_match_fresh_logits() {
    let cfg = test_cfg();
    let engine = shared_engine();
    if !uses_prefix_cache(Family::detect(&cfg.model).unwrap()) {
        eprintln!("кеш для цієї моделі вимкнено: порівнювати нічого (див. restore_is_exact)");
        return;
    }
    let second = format!("{FIRST}{SECOND_TAIL}");

    let mut failures = Vec::new();
    let mut cached = engine.session(&cfg).unwrap();
    for (i, user) in [FIRST, second.as_str(), THIRD].into_iter().enumerate() {
        let with_cache = cached.first_logits(&cfg, SYSTEM, user).unwrap();
        let fresh = engine
            .session(&cfg)
            .unwrap()
            .first_logits(&cfg, SYSTEM, user)
            .unwrap();
        let label = format!("запит {i}");
        check(&label, &fresh, &with_cache, NOISE_KL, &mut failures);
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
#[ignore = "потрібна модель GGUF"]
fn cache_reuses_tokens_and_keeps_output() {
    let cfg = test_cfg();
    let engine = shared_engine();
    let family = Family::detect(&cfg.model).unwrap();
    let second = format!("{FIRST}{SECOND_TAIL}");
    // Третій запит імітує обрізану історію: збігається лише системна частина.
    let mut cached = engine.session(&cfg).unwrap();
    for (i, user) in [FIRST, second.as_str(), THIRD].into_iter().enumerate() {
        let (mut with_cache, mut fresh) = (Vec::new(), Vec::new());
        let stats = cached
            .generate(&cfg, SYSTEM, user, None, &mut with_cache)
            .unwrap();
        engine
            .session(&cfg)
            .unwrap()
            .generate(&cfg, SYSTEM, user, None, &mut fresh)
            .unwrap();
        println!("запит {i}: {stats}");
        assert!(
            stats.reused_tokens <= cache_limit(family),
            "запит {i}: взято {} токенів з кешу, межа {}",
            stats.reused_tokens,
            cache_limit(family)
        );
        assert_eq!(
            stats.reused_tokens > 0,
            uses_prefix_cache(family) && i > 0,
            "запит {i}: {stats}"
        );
        assert!(!with_cache.is_empty(), "запит {i}: порожня відповідь");
        // Збіг тексту гарантований лише тоді, коли обчислення однакові: для вимкненого кешу
        // обидві гілки ідуть одним кодом, для увімкненого розбіжність можлива лише в «нічиїй»,
        // яку вже міряє cached_logits_match_fresh_logits.
        if !uses_prefix_cache(family) {
            assert_eq!(with_cache, fresh, "запит {i}");
        } else if with_cache != fresh {
            eprintln!("запит {i}: текст відрізняється (перевір логіти, це може бути «нічия»)");
        }
    }
}

/// Історія, що росте за межу 512 токенів, як у `task`: знімок `latest` береться вже
/// після вікна SWA. Для Gemma має сенс лише з увімкненим кешем.
#[test]
#[ignore = "потрібна модель GGUF; повільний (кілька хвилин)"]
fn cached_logits_match_long_history() {
    let cfg = test_cfg();
    let engine = shared_engine();
    if !uses_prefix_cache(Family::detect(&cfg.model).unwrap()) {
        eprintln!("кеш для цієї моделі вимкнено: порівнювати нічого");
        return;
    }
    let base = long_user(600);
    let second = format!("{base}RESULT: one more step finished\n");
    let mut failures = Vec::new();
    let mut cached = engine.session(&cfg).unwrap();
    for (i, user) in [base.as_str(), second.as_str()].into_iter().enumerate() {
        let with_cache = cached.first_logits(&cfg, SYSTEM, user).unwrap();
        let fresh = engine
            .session(&cfg)
            .unwrap()
            .first_logits(&cfg, SYSTEM, user)
            .unwrap();
        let label = format!("довга історія, запит {i}");
        check(&label, &fresh, &with_cache, NOISE_KL, &mut failures);
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));

    // Допуск шуму не відрізнить помилку знімка (KL ~0.03) від шуму, тому окремо
    // перевіряємо, що жоден знімок не довший за межу.
    let family = Family::detect(&cfg.model).unwrap();
    let mut session = engine.session(&cfg).unwrap();
    for (i, user) in [base.as_str(), second.as_str()].into_iter().enumerate() {
        let stats = session
            .generate(&cfg, SYSTEM, user, None, &mut Vec::new())
            .unwrap();
        println!("довга історія, запит {i}: {stats}");
        assert!(
            stats.reused_tokens <= cache_limit(family),
            "запит {i}: з кешу {} токенів, межа {}",
            stats.reused_tokens,
            cache_limit(family)
        );
    }
}
