use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub model: PathBuf,
    pub threads: i32,
    pub n_ctx: u32,
    pub max_tokens: usize,
    pub temperature: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model: "models/Qwen3.5-4B-UD-Q4_K_XL.gguf".into(),
            threads: 4,
            n_ctx: 4096,
            max_tokens: 1024,
            temperature: 0.2,
        }
    }
}

impl Config {
    pub fn parse(text: &str) -> Result<Self> {
        let c: Self = toml::from_str(text).context("помилка в config.toml")?;
        ensure!(c.threads > 0, "threads має бути > 0");
        ensure!(
            c.max_tokens < c.n_ctx as usize,
            "max_tokens має бути < n_ctx"
        );
        Ok(c)
    }

    /// Відсутній файл означає налаштування за замовчуванням.
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        Self::parse(&std::fs::read_to_string(path)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_gives_defaults() {
        assert_eq!(Config::parse("").unwrap().threads, 4);
    }

    #[test]
    fn rejects_bad_values() {
        assert!(Config::parse("threads = 0").is_err());
        assert!(Config::parse("n_ctx = 100").is_err());
        assert!(Config::parse("typo = 1").is_err());
    }
}
