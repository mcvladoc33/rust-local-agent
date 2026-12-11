use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Family {
    Qwen,
    Gemma,
}

impl Family {
    pub fn detect(model: &Path) -> Option<Self> {
        let name = model.file_name()?.to_str()?.to_lowercase();
        if name.contains("qwen") {
            Some(Self::Qwen)
        } else if name.contains("gemma") {
            Some(Self::Gemma)
        } else {
            None
        }
    }

    /// Запит без хвоста, що закриває хід користувача. Ця частина не змінюється,
    /// коли до `user` дописують нову історію.
    pub fn open_prompt(self, system: &str, user: &str) -> String {
        let closing = match self {
            Self::Qwen => "<|im_end|>",
            Self::Gemma => "<turn|>",
        };
        let mut prompt = self.prompt(system, user);
        let after_user = prompt.rfind(closing);
        let end = after_user.unwrap_or(prompt.len());
        prompt.truncate(end);
        prompt
    }

    /// Один запит із системною інструкцією, без режиму міркувань.
    pub fn prompt(self, system: &str, user: &str) -> String {
        match self {
            Self::Qwen => format!(
                "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ),
            Self::Gemma => format!(
                "<|turn>system\n{system}<turn|>\n<|turn>user\n{user}<turn|>\n<|turn>model\n"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_both_target_models() {
        let q = Path::new("models/Qwen3.5-4B-UD-Q4_K_XL.gguf");
        let g = Path::new("models/gemma-4-E4B-it-UD-Q4_K_XL.gguf");
        assert_eq!(Family::detect(q), Some(Family::Qwen));
        assert_eq!(Family::detect(g), Some(Family::Gemma));
        assert_eq!(Family::detect(Path::new("x.gguf")), None);
    }

    #[test]
    fn open_prompt_stays_a_prefix_when_history_grows() {
        for family in [Family::Qwen, Family::Gemma] {
            let open = family.open_prompt("s", "task");
            assert!(open.ends_with("task"));
            assert!(family.prompt("s", "task\nmore").starts_with(&open));
        }
    }

    #[test]
    fn prompt_ends_at_assistant_turn() {
        assert!(Family::Qwen.prompt("s", "u").ends_with("</think>\n\n"));
        assert!(Family::Gemma.prompt("s", "u").ends_with("<|turn>model\n"));
    }
}
