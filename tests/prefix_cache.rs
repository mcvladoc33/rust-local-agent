//! Відповідь із кешем має збігатися з відповіддю без нього.
//! Запуск: AGENT_TEST_MODEL=<...qwen....gguf> cargo test --release --test prefix_cache -- --ignored
use rust_local_agent::{config::Config, llm::Engine};

#[test]
#[ignore = "потрібна модель GGUF"]
fn cached_output_equals_fresh_output() {
    let cfg = Config {
        model: std::env::var("AGENT_TEST_MODEL").unwrap().into(),
        n_ctx: 2048,
        max_tokens: 24,
        ..Config::default()
    };
    let engine = Engine::load(&cfg).unwrap();
    let system = "You are a helpful Rust agent. Answer with one tool call at a time.";
    let first = "TASK: add a function that sums two numbers\n\n";
    let second = format!("{first}RESULT: file src/main.rs was read successfully");
    // Третій запит імітує обрізану історію: збігається лише системна частина.
    let third = "TASK: something completely different from before";

    let mut cached = engine.session(&cfg).unwrap();
    for (i, user) in [first, second.as_str(), third].into_iter().enumerate() {
        let (mut with_cache, mut without) = (Vec::new(), Vec::new());
        let stats = cached
            .generate(&cfg, system, user, None, &mut with_cache)
            .unwrap();
        engine
            .session(&cfg)
            .unwrap()
            .generate(&cfg, system, user, None, &mut without)
            .unwrap();
        assert_eq!(with_cache, without, "запит {i}");
        assert_eq!(stats.reused_tokens > 0, i > 0, "запит {i}: {stats}");
        println!("{stats}");
    }
}
