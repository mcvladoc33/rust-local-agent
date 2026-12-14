# rust-local-agent

Локальний агент для Rust в одному бінарнику: llama.cpp усередині, лише CPU, Windows 11 і Linux.
Моделі: Qwen3.5-4B і Gemma 4 E4B (GGUF). Усе працює офлайн, окрім завантаження нових крейтів.

Стан розробки, карта коду та журнал змін: [`AGENT.md`](AGENT.md).

## Вимоги
**Windows 11** (PowerShell):

    winget install Rustlang.Rustup
    winget install Kitware.CMake
    winget install LLVM.LLVM
    winget install Microsoft.VisualStudio.2022.BuildTools

У Visual Studio Installer увімкни «Desktop development with C++».
Якщо bindgen не знаходить libclang:

    $env:LIBCLANG_PATH = "C:\Program Files\LLVM\bin"

**Ubuntu/Debian:**

    sudo apt install build-essential cmake clang libclang-dev
    # Rust: https://rustup.rs

## Моделі
Ваги в репозиторій не входять. Поклади GGUF у `models/` і вкажи файл у `config.toml`:

- `Qwen3.5-4B-UD-Q4_K_XL.gguf` (типова, рекомендована)
- `gemma-4-E4B-it-UD-Q4_K_XL.gguf` (працює, але більша за розміром, повільніше обробляє запит, кеш початку запиту обмежений 448 токенами; не розвивається)

Сімейство шаблону чату визначається за назвою файлу: у ній має бути `qwen` або `gemma`.

## Налаштування
`config.toml` (відсутній файл означає значення за замовчуванням, невідомі ключі дають помилку):

| Ключ | За замовчуванням | Опис |
|---|---|---|
| `model` | `models/Qwen3.5-4B-UD-Q4_K_XL.gguf` | шлях до GGUF |
| `threads` | `4` | потоки CPU (на 4-ядерному i5 шість було повільніше) |
| `n_ctx` | `4096` | розмір контексту в токенах |
| `max_tokens` | `1024` | межа довжини відповіді, має бути менша за `n_ctx` |
| `temperature` | `0.2` | температура вибору токенів |

## Команди
Усі команди запускають з кореня проєкту (там лежить `config.toml`).

    cargo run --release -- plan testing_agent\wc "CLI для підрахунку слів"
    cargo run --release -- build testing_agent\wc
    cargo run --release -- design testing_agent\wc
    cargo run --release -- chat
    cargo run --release -- task testing_agent\demo "додай функцію суми з тестом"
    cargo run --release -- task testing_agent\wc
    cargo run --release -- task --run words.txt testing_agent\wc
    cargo run --release -- check шлях/до/проєкту
    cargo run --release -- docs . llama-cpp-2 tokenize

| Команда | Що робить |
|---|---|
| `plan <тека> <задача>` | структурований план: файли, кроки з тестами, крейти, критерії готовності; крейти лише з `cargo search` (пошукові запити йдуть на crates.io), версії з `cargo info`; після `y` зберігає `<тека>/AGENT.md`, інших файлів не змінює |
| `build <тека>` | за затвердженим `AGENT.md` виконує `cargo init` і `cargo add` (кожна команда після `y`); код ще не пише |
| `design <тека>` | після `build`: переписує `## Кроки` як функції з сигнатурами справжнього API залежностей (після `y`) |
| `chat` | розмова в терміналі, кожне питання незалежне; `/exit` виходить |
| `task [--yes] [--run <аргумент>]... <тека> [завдання]` (або `--file <шлях>`; без обох читається `<тека>/AGENT.md`) | агент читає, змінює файли, запускає `cargo check/test` у проєкті (до 20 кроків на кожен крок плану) |
| `check <тека>` | `cargo check --all-targets` з відфільтрованим логом |
| `docs <тека> <крейт> <назва>` | приклад коду (якщо є) і публічні сигнатури з вихідників тієї версії крейта, що в `Cargo.lock` |

`plan` ділить завдання на розділ `## Кроки` у `<тека>/AGENT.md` (його можна правити): `1. ...` по одному
на крок, кожен з очікуваним результатом тесту. Кроки виконуються по черзі; готовий можна
позначити `[x]`, щоб наступний запуск його пропустив.

Проміжний крок не бачить розділів «Завдання» і «Файли» та може лишити функцію, яку викличе лише
наступний крок.

### Відомі обмеження
- `plan` не бачить API крейтів, тому його кроки загальні. `design` бачить, але Qwen 3.5 4B поки
  складає непридатні кроки: перевір їх перед `y` або напиши вручну.
- `done` означає, що `test` пройшов без попереджень, а не що завдання виконано повністю:
  слабкий тест пропускає помилки. Перевіряй вивід програми.

Тестові проєкти для `task` створюй у `testing_agent/<назва>`:

    cargo new testing_agent\demo

### Безпека `task`
- Кожен запис файлу показується як diff і потребує `y`. Кожен запуск `cargo check/test` теж.
- Шляхи поза проєктом (`..`, абсолютні, символічні посилання назовні) заборонені.
- `#[allow(...)]` у новому коді відхиляється; `done` заборонений, доки `test` не пройшов без попереджень і кожну нову чи змінену функцію (крім `main`) не викликає тест.
- Наявний файл можна змінювати лише після `read_file`; код, що вперше звертається до зовнішнього крейта, приймається лише після `docs` для нього.
- `--yes` схвалює без питань зміни в `.rs` (крім `build.rs`) і `cargo check/test`; diff однаково друкується. Модель тоді запускає власний код на твоїй машині без перегляду: вмикай лише для тестових проєктів. `Cargo.toml` та інші файли питаються завжди.
- Після `done` агент пропонує `cargo run` (аргументи з `--run`, шляхи відносно теки проєкту) і друкує звіт: кроки, змінені файли, кількість тестів, вивід програми. `--yes` запуск не схвалює.
- Пісочниці немає: `cargo check/test` виконують код проєкту та залежностей. Дивись diff перед `y`.

## Тести

    cargo test
    cargo clippy --all-targets

Дві перевірки потребують файлів моделей і за замовчуванням пропускаються (`#[ignore]`).
У PowerShell змінні середовища задають окремим рядком.

Відповідь із кешем початку запиту має збігатися з відповіддю без нього:

    $env:AGENT_TEST_MODEL = "models\Qwen3.5-4B-UD-Q4_K_XL.gguf"
    cargo test --release --test prefix_cache -- --ignored

Граматика викликів і службові токени на словниках Qwen і Gemma. Потрібні файли
`ggml-vocab-qwen35.gguf` та `ggml-vocab-gemma-4.gguf`. Тест читає лише словник,
тому підійдуть і справжні моделі під цими іменами (жорсткі посилання не копіюють файли):

    mkdir vocab_test
    New-Item -ItemType HardLink -Path vocab_test\ggml-vocab-qwen35.gguf -Target models\Qwen3.5-4B-UD-Q4_K_XL.gguf
    New-Item -ItemType HardLink -Path vocab_test\ggml-vocab-gemma-4.gguf -Target models\gemma-4-E4B-it-UD-Q4_K_XL.gguf
    $env:AGENT_VOCAB_DIR = "vocab_test"
    cargo test --test vocab -- --ignored

На Linux: `AGENT_VOCAB_DIR=<тека> cargo test --test vocab -- --ignored`.

### Тести без моделі
`tests/scripted.rs` підставляє замість моделі готові відповіді; файли, `cargo` і правила агента
справжні. Входять у звичайний `cargo test`, крім відтворення записаного прогону:

    cargo test --test scripted -- --include-ignored

Ці тести перевіряють код агента, а не якість моделі: промпти на результат не впливають.
Після зміни промптів чи моделі потрібен справжній прогін.

**Свій сценарій** це список відповідей: `Script::new(&[write(код), replace(було, стало), done()])`.
Заглушка відхиляє інструмент, заборонений граматикою на цьому кроці.

**Запис справжнього прогону.** `AGENT_RECORD=<файл>` дописує повну відповідь моделі рядком JSON,
по окремому файлу на етап (PowerShell):

    mkdir tests\fixtures\my
    $task = "... Лише стандартна бібліотека, з тестами"
    $env:AGENT_RECORD = "tests\fixtures\my\plan.jsonl"
    cargo run --release -- plan testing_agent\my $task
    cargo run --release -- build testing_agent\my
    $env:AGENT_RECORD = "tests\fixtures\my\design.jsonl"
    cargo run --release -- design testing_agent\my
    $env:AGENT_RECORD = "tests\fixtures\my\task.jsonl"
    cargo run --release -- task --yes --run hello testing_agent\my
    Remove-Item Env:AGENT_RECORD

Далі додай тест за зразком `replays_recorded_run`: завдання, аргументи `--run` і тека фікстур
(зараз `vowels` у функції `recorded`) мають збігатися із записом.

- Тека тестового проєкту й `.jsonl` перед записом мають бути порожні: відповіді дописуються в кінець.
- `<тека>/AGENT.md` між етапами не правити, інакше відтворення розійдеться із записом.
- Бери задачу без зовнішніх крейтів («Лише стандартна бібліотека»): тоді відтворення не ходить у мережу.
