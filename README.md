# Local AI Agent

A local, privacy-first AI agent powered by [Ollama](https://ollama.com).
All inference runs on your machine — no data leaves your computer.

---

## Requirements

| Tool | Version | Install |
|------|---------|---------|
| Python | 3.10+ | [python.org](https://python.org) |
| Ollama | latest | [ollama.com](https://ollama.com) |
| A model | any | `ollama pull llama3.2` |

No third-party Python packages are required — only the standard library.

---

## Quick start

```bash
# 1. Start Ollama (in a separate terminal, keep it running)
ollama serve

# 2. Install a model
ollama pull llama3.2

# 3. Run the agent
python main.py
```

You will see:
```
╔══════════════════════════════════════════════════════════╗
║   Local AI Agent  v1.0  —  Ollama backend (local only)  ║
╚══════════════════════════════════════════════════════════╝
  Ollama: online   Model: llama3.2:latest

agent>
```

---

## Commands

| Command | What it does |
|---------|-------------|
| `ask <question>` | Send any question to the active AI model |
| `status` | Show current mode, active model, Ollama status |
| `brain status` | Detailed Ollama info: models, GPU status, host |
| `brain test` | Ping the model to confirm it responds |
| `history` | Show conversation history for this session |
| `history clear` | Erase the session history |
| `help` | Show all commands |
| `exit` / `quit` | Exit the agent |

### Examples

```
agent> ask why is my Python code throwing a TypeError?
agent> ask explain list comprehensions with an example
agent> ask write a function to flatten a nested list
agent> ask what does the error "list index out of range" mean?
agent> brain status
agent> history
```

---

## CLI options

```bash
python main.py --mode auto          # low-risk actions run silently (default)
python main.py --mode confirm       # prompt before every action
python main.py --model mistral      # override the active model
python main.py --config path/to/settings.json

# Single-shot: ask one question and exit
python main.py ask "explain async/await in Python"
```

---

## GPU acceleration

Ollama manages GPU usage **automatically**. No Python configuration is needed.

- **NVIDIA GPU**: Ollama uses CUDA if your drivers and CUDA toolkit are installed.
- **AMD GPU**: Ollama uses ROCm on supported hardware.
- **CPU fallback**: If no GPU is found, inference runs on CPU (slower but works).

To check if your GPU is being used during inference:
```bash
# In a separate terminal while ask is running:
ollama ps
```
You will see something like:
```
NAME               ID          SIZE   PROCESSOR    UNTIL
llama3.2:latest    abc123def   4 GB   100% GPU     4 minutes from now
```

---

## Configuration

Edit `config/settings.json` to customise the agent:

```json
{
  "active_model": "llama3.2",
  "ollama_host": "http://localhost:11434",
  "ollama_timeout": 30,
  "agent_mode": "auto",
  "log_level": "INFO",
  "system_prompt": "You are a helpful local AI assistant..."
}
```

| Key | Default | Description |
|-----|---------|-------------|
| `active_model` | `null` | Model to use. `null` = auto-select best installed |
| `ollama_host` | `http://localhost:11434` | Ollama server URL |
| `ollama_timeout` | `30` | HTTP timeout in seconds |
| `agent_mode` | `auto` | Execution mode: `auto`, `confirm`, `plan`, `dry` |
| `log_level` | `INFO` | Logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `system_prompt` | (see file) | System instruction prepended to every request |

---

## Project structure

```
D:\AI-Agent\
├── main.py                  ← CLI entry point
│
├── brain/
│   └── ollama_client.py     ← Ollama API wrapper (OllamaClient, GenerateResult)
│
├── agent/
│   ├── controller.py        ← REPL loop and command routing (AgentController)
│   ├── policy.py            ← Input safety checks (InputPolicy)
│   └── history.py           ← Session conversation history (History)
│
├── config/
│   ├── __init__.py          ← load_settings() / save_settings()
│   └── settings.json        ← Active configuration
│
├── tests/
│   ├── test_model_detection.py    ← Tests: is_available(), list_models()
│   ├── test_active_model.py       ← Tests: select_model()
│   ├── test_response_parsing.py   ← Tests: generate() parsing + InputPolicy
│   └── test_ask_integration.py    ← Tests: ask command end-to-end (mocked)
│
├── agent-core/              ← Existing full automation system (untouched)
├── tools/                   ← File, shell, git, browser, app tools
└── logs/                    ← Session logs (auto-created)
```

---

## Running the tests

No extra packages needed — uses Python's built-in `unittest`:

```bash
# Run all 55 tests
python -m unittest discover -s tests -v

# Run a specific test file
python -m unittest tests.test_model_detection -v
python -m unittest tests.test_ask_integration -v

# With pytest (if installed)
pip install pytest
pytest tests/ -v
```

All tests use mocked HTTP calls — **no real Ollama server is required** for the tests to pass.

---

## Logs

All agent activity is logged to `logs/agent.log`:

```bash
# View recent log entries
type logs\agent.log
```

Log level is configurable via `config/settings.json` (`"log_level": "DEBUG"` for verbose output).

---

## Extending the agent

To add a new command:

1. Add a handler method `_cmd_<name>()` in `agent/controller.py`
2. Add a routing line in `AgentController.handle()`:
   ```python
   if lower.startswith("mycommand"):
       return True, self._cmd_mycommand(cmd[len("mycommand"):].strip())
   ```
3. Add the command to `HELP_TEXT`
4. Write a test in `tests/test_ask_integration.py`

To add a new tool (file ops, web, shell), see `agent-core/` and `tools/` — the existing
policy engine and executor can be wired into `controller.py` when needed.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Ollama is not running` | Run `ollama serve` in a terminal |
| `No models installed` | Run `ollama pull llama3.2` |
| `Connection timed out` | Increase `ollama_timeout` in `config/settings.json` |
| Slow responses | Normal for CPU inference. GPU needed for speed. |
| Wrong model used | Set `"active_model": "your-model"` in `config/settings.json` |
