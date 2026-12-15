//! Перевірка на словниках llama.cpp (без ваг моделі).
//! Запуск: AGENT_VOCAB_DIR=<llama.cpp/models> cargo test --test vocab -- --ignored
//! Словники, яких немає в теці, пропускаються; хоча б один має бути.
use llama_cpp_2::{
    llama_backend::LlamaBackend,
    model::{LlamaModel, params::LlamaModelParams},
    sampling::LlamaSampler,
};

use rust_local_agent::llm::token_allowed;

#[test]
#[ignore = "потрібні словникові GGUF з llama.cpp"]
fn grammar_and_turn_tokens() {
    let dir = std::path::PathBuf::from(std::env::var("AGENT_VOCAB_DIR").unwrap());
    let backend = LlamaBackend::init().unwrap();
    let params = LlamaModelParams::default().with_vocab_only(true);
    let cases = [
        ("ggml-vocab-qwen35.gguf", ["<|im_start|>", "<|im_end|>"]),
        ("ggml-vocab-gemma-4.gguf", ["<|turn>", "<turn|>"]),
    ];
    let mut checked = 0;
    for (file, markers) in cases {
        let path = dir.join(file);
        if !path.exists() {
            eprintln!("{file}: словника немає в {}, пропускаю", dir.display());
            continue;
        }
        checked += 1;
        let model = LlamaModel::load_from_file(&backend, path, &params).unwrap();
        let vocab = model.vocab();
        for marker in markers {
            let tokens = vocab.tokenize(marker.as_bytes(), false, true);
            assert_eq!(tokens.len(), 1, "{file}: {marker}");
        }
        let accepts = |text: &str| {
            let mut grammar =
                LlamaSampler::grammar(&model, rust_local_agent::agent::GRAMMAR, "root").unwrap();
            vocab
                .tokenize(text.as_bytes(), false, false)
                .into_iter()
                .all(|token| grammar.try_accept(token).is_ok())
        };
        assert!(accepts(r#"{"tool":"check","args":{}}"#), "{file}");
        assert!(
            accepts(r#"{"tool": "read_file", "args": {"path": "src/main.rs"}}"#),
            "{file}"
        );
        assert!(!accepts(r#"{"tool":"delete_all","args":{}}"#), "{file}");

        // Перевірка одного токена без зміни стану, як у `pick`.
        let walk = |text: &str| {
            let mut grammar =
                LlamaSampler::grammar(&model, rust_local_agent::agent::GRAMMAR, "root").unwrap();
            for token in vocab.tokenize(text.as_bytes(), false, false) {
                if !token_allowed(&mut grammar, token) {
                    return false;
                }
                // Повторна перевірка не повинна була зіпсувати стан.
                assert!(token_allowed(&mut grammar, token), "{file}");
                grammar.accept(token);
            }
            true
        };
        assert!(walk(r#"{"tool":"check","args":{}}"#), "{file}");
        assert!(
            walk(r#"{"tool": "read_file", "args": {"path": "src/main.rs"}}"#),
            "{file}"
        );
        assert!(!walk(r#"{"tool":"delete_all","args":{}}"#), "{file}");

        // Граматика плану: перевірка по токенах, як під час генерації.
        let plan = |text: &str| {
            let source = rust_local_agent::plan::grammar(&["clap"]);
            let mut grammar = LlamaSampler::grammar(&model, &source, "root").unwrap();
            vocab
                .tokenize(text.as_bytes(), false, false)
                .into_iter()
                .all(|token| {
                    let allowed = token_allowed(&mut grammar, token);
                    if allowed {
                        grammar.accept(token);
                    }
                    allowed
                })
        };
        let step = r#"{"goal":"fn f()","test":"f()"}"#;
        let good = format!(
            r#"{{"files":[{{"path":"src/main.rs","purpose":"вхід"}}],"steps":[{step}],"crates":[],"criteria":["тести проходять"]}}"#
        );
        assert!(plan(&good), "{file}");
        assert!(
            plan(&good.replace("[]", r#"[{"name":"clap","reason":"аргументи"}]"#)),
            "{file}"
        );
        // Порожній список кроків заборонений.
        assert!(!plan(&good.replace(&format!("[{step}]"), "[]")), "{file}");
        // `goal` без префікса `fn ` заборонений граматикою.
        assert!(!plan(&good.replace("fn f()", "крок")), "{file}");
        assert!(!plan(&good.replace("src/main.rs", "a b")), "{file}");
        // У `steps` дозволено від 1 до 5 елементів, тож 6 мають відхилятися.
        let six = [step; 6].join(",");
        assert!(!plan(&good.replace(step, &six)), "{file}");
        let other = r#"[{"name":"serde","reason":"a"}]"#;
        assert!(!plan(&good.replace("[]", other)), "{file}");

        // Без знайдених крейтів список лише порожній; пошуків не більше трьох.
        let check = |source: &str, text: &str| {
            let mut grammar = LlamaSampler::grammar(&model, source, "root").unwrap();
            vocab
                .tokenize(text.as_bytes(), false, false)
                .into_iter()
                .all(|token| {
                    let allowed = token_allowed(&mut grammar, token);
                    if allowed {
                        grammar.accept(token);
                    }
                    allowed
                })
        };
        let none = rust_local_agent::plan::grammar(&[]);
        assert!(check(&none, &good), "{file}");
        assert!(
            !check(
                &none,
                &good.replace("[]", r#"[{"name":"clap","reason":"a"}]"#)
            ),
            "{file}"
        );
        let queries = rust_local_agent::plan::QUERY_GRAMMAR;
        assert!(check(queries, r#"{"queries":[]}"#), "{file}");
        assert!(
            check(queries, r#"{"queries":["clap","word count"]}"#),
            "{file}"
        );
        assert!(
            !check(queries, r#"{"queries":["a","b","c","d"]}"#),
            "{file}"
        );
    }
    assert!(
        checked > 0,
        "жодного словника не знайдено в {}",
        dir.display()
    );
}
