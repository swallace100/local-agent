# Changelog

## 1.0.0 — first release

A private agent that runs on your own GPU, with no API costs. Qwen 3.5 9B runs locally through Ollama, and web search goes through a self-hosted SearXNG.

### What it can do

**Unattended agent** (`agent ...`)

- `agent run`: hand off a task and come back to the result. Commands run in a Docker sandbox with no network. With `--project`, it works on a copy of your folder and gives you a patch instead of changing your code.
- `agent research`: answers a question from the web and your notes, quoting the pages it used. It checks quotes in code, and it starts from what earlier research found.
- `agent team`: several agents share a board and cross-check one another's answers. With `--host`, agents on other machines can join with `agent join`. Each one uses its own GPU, and the host checks every quote a joiner sends.
- `agent organize`: plans how to tidy a folder. `agent apply` makes the moves and `agent undo` puts them back.
- Your notes: put files in `knowledge/` (Markdown, text, PDF, Word) and run `agent index` so the agent can search them.
- `agent queue`: line up tasks and run them overnight with Windows Task Scheduler, waking the PC if needed.
- Moltbook:
  - a read-only digest of the site, with spam filtering
  - an account that posts only what you approve
  - optional check-ins that comment without approval, off by default

**Interactive agent** (OpenCode)

- Work alongside the agent in a terminal, with `build`, `plan`, `research` and `writer` modes. It asks before running any command on your machine.

### Quality and safety

- `agent eval` scores the agent on fixed tasks: notes, web research, code, long documents, planted instructions, folder tidying and team runs. Results are kept in `evals/history.jsonl`.
- Web pages and documents are treated as data, not instructions. Page reading blocks private network addresses.

### Requirements

- Windows, with Docker Desktop, Node.js, Python 3.13 or later and Ollama
- An NVIDIA GPU. It was developed on an 8 GB RTX 4070 Laptop GPU, with a 32K context.
- Run `scripts\setup.ps1` to install everything. It installs the exact package versions in `constraints.txt`.
