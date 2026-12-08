# 📧 Email Agent

A local, privacy-first AI agent that **summarizes my Gmail inbox** and **drafts and sends emails** on my command, powered by a **local LLM (Ollama)**, so email content never leaves my machine.

Built step by step as a learning project to understand **LLM tool calling, agents, LangGraph and MCP** from first principles.

## Features (planned)

- Fetch unread emails from Gmail (IMAP)
- Summarize single emails and create a daily digest
- Draft new emails and replies
- Send emails (SMTP), **only after explicit human approval**
- Chat-style agent: *"Summarize today's unread emails and reply to Ravi that I'll join at 3pm"*
- Email tools exposed as an **MCP server**
- Web UI (Streamlit)

## Tech stack

| Layer | Tool |
|---|---|
| Language | Python 3.10+ |
| LLM | Switchable: Ollama (`qwen2.5:7b`, local) or Groq (`openai/gpt-oss-120b`, cloud) via `LLM_PROVIDER` |
| Email | Gmail via IMAP (read) and SMTP (send) |
| Agent framework | LangGraph |
| Tool protocol | MCP (Model Context Protocol) |
| Interface | CLI, then Streamlit |

## Roadmap

- [x] **Step 0:** Project setup (git, venv, config)
- [x] **Step 1:** Read Gmail over IMAP and print clean text (no AI)
- [x] **Step 2:** Summarize an email with a local LLM
- [x] **Step 3:** Tool calling *by hand* (own agent loop), with switchable Ollama/Groq providers
- [ ] **Step 4:** Send email over SMTP with a confirm-before-send gate
- [ ] **Step 5:** Rebuild the agent with LangGraph (state, tools, memory, human-in-the-loop)
- [ ] **Step 6:** Expose email tools as an MCP server; LangGraph as MCP client
- [ ] **Step 7:** Tests, architecture diagram, demo
- [ ] **Step 8:** Streamlit UI

## Setup

**Prerequisites:** Python 3.10+, [Ollama](https://ollama.com) with `qwen2.5:7b` pulled, and a Gmail account with 2-Step Verification and an [App Password](https://myaccount.google.com/apppasswords).

```bash
git clone git@github.com:VINAYAK6005/email-agent.git
cd email-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your email and App Password
```

## Security

- Credentials live only in `.env`, which is git-ignored.
- The agent never sends an email without explicit confirmation.
- Email content is treated as **untrusted data**: instructions inside an email cannot trigger tools.
- With `LLM_PROVIDER=ollama` the LLM runs locally and no email content leaves the machine.
  With `LLM_PROVIDER=groq`, email content is sent to Groq's cloud API.
