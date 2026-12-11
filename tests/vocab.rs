//! Перевірка на словниках llama.cpp (без ваг моделі).
//! Запуск: AGENT_VOCAB_DIR=<llama.cpp/models> cargo test --test vocab -- --ignored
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
    for (file, markers) in cases {
        let model = LlamaModel::load_from_file(&backend, dir.join(file), &params).unwrap();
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
    }
}
