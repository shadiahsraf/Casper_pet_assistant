# Casper — Bilingual AI Desktop Pet Assistant

Casper is a lightweight, 100% free-tier desktop pet AI assistant built with **Python** and **PyQt6**. Casper lives on your Windows taskbar as a friendly, slightly chubby apricot pixel cat who walks, sleeps, eats dry food, chats in **Arabic** (Egyptian & MSA) and **English** with automatic **RTL/LTR** layout, speaks on demand, manages reminders and sticky notes, and runs safe desktop tools with user confirmation.

---

## Features

- **Transparent Taskbar Pet & Animations**
  - Frameless, translucent, always-on-top PyQt6 window (`96px` nearest-neighbor pixel art) centered above the OS taskbar.
  - 7 avatar states (`IDLE`, `WALKING`, `LISTENING`, `THINKING`, `SPEAKING`, `SLEEPING`, `EATING`) with 4-frame directional walking (`walk_1..4` left, `walk_5..8` right), gentle breathing animation, energy tracking (`0–100`) with **Dry Food** feeding, and a 20-second idle-to-sleep timeout.
  - Instant `"wake up"`, `"wakeup"`, or `"اصحى"` command wakes Casper and focuses the chat input immediately.

- **Bilingual Chat & Adaptive AI Brain**
  - Powered by **Groq** (`qwen/qwen3.8-27b` primary with automatic fallback to `openai/gpt-oss-120b` and `openai/gpt-oss-20b`) and optional **Google Gemini** fallback for translation and summarization.
  - Non-blocking `QThread` workers keep the UI responsive.
  - Token-efficient adaptive prompting mirrors Egyptian Arabic, Modern Standard Arabic, and English, and adapts to time of day, pet state, energy, and text-only vs. voice mode.

- **Voice (Push-to-Talk STT & Neural TTS)**
  - **Speech-to-Text**: Push-to-talk 16kHz mono WAV microphone recording (`sounddevice` + `wave`) transcribed via Groq `whisper-large-v3-turbo` with optional local `faster-whisper` fallback.
  - **Text-to-Speech**: Free neural voices via `edge-tts` (`ar-EG-SalmaNeural` / `en-US-AriaNeural`) with markdown/emoji cleanup and `QMediaPlayer` playback. Text-only by default (`CASPER_TTS_ENABLED=false`); toggle with the speaker button (`🔊` / `🔇`).

- **Safe Tools & Guardrails**
  - Strict guardrails: no arbitrary shell execution, no file deletion, and no writes to system or `.env` paths.
  - Sensitive actions display an inline **Confirm / Cancel** prompt before executing:
    - **Direct tools**: `get_pet_status`, `open_url` (`http://`/`https://` only), `list_notes`, `lookup_contact`, `set_volume`, `set_brightness`, `add_reminder`, `list_reminders`, `snooze_reminder`, `cancel_reminder`, `translate_text`, `create_sticky_note`, `list_sticky_notes`, `toggle_sticky_notes`, `dismiss_sticky_note`.
    - **Confirmation-required tools**: `open_app` (allowlisted apps: `whatsapp`, `notepad`, `calc`, `explorer`, `code`), `add_note`, `save_contact`, `send_whatsapp_message` (resolves aliases from `data/contacts.json`), `send_email` (via SMTP), `set_autostart` (Windows Startup `.vbs` launcher), and `summarize_and_save` (confirms when saving outside `data/summaries` or overwriting an existing file).

- **Smart Reminders & Desktop Sticky Notes**
  - **Reminders**: JSON-persisted reminders supporting relative English/Arabic times (e.g., `"in 30 minutes"`, `"بعد ساعة"`) and a 15-second watcher that shows a floating `ReminderPopup` (`Done` / `Snooze 10m` / `Dismiss`) without opening chat or interrupting sleeping/walking.
  - **Sticky Notes**: Draggable, pinnable (`📌`), inline-editable (`✎`), color-themed desktop cards (`220×150px`) persisted in `data/sticky_notes.json`.

---

## Setup & Installation

1. **Clone / open the project**:
   ```powershell
   cd E:\Casper_pet_assistant
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
   *(Optional: install `pycaw` for Windows volume control, `screen-brightness-control` for monitor brightness, or `faster-whisper` for offline STT fallback.)*

3. **Configure `.env`**:
   Copy `.env.example` to `.env` and add your free API key from [GroqCloud](https://console.groq.com/keys):
   ```env
   GROQ_API_KEY=gsk_your_key_here
   GROQ_MODEL=qwen/qwen3.8-27b
   GROQ_FALLBACK_MODELS=openai/gpt-oss-120b,openai/gpt-oss-20b
   ```
   Optional settings in `.env`:
   - `CASPER_LANGUAGE=en` (`en` or `ar`)
   - `CASPER_PET_SIZE=96`
   - `CASPER_IDLE_SECONDS=20`
   - `CASPER_TTS_ENABLED=false`
   - `CASPER_ALLOWED_APPS=whatsapp,notepad,calc,explorer,code`
   - `CASPER_SUMMARIES_DIR=data/summaries`
   - `CASPER_SMTP_HOST`, `CASPER_SMTP_PORT`, `CASPER_SMTP_USER`, `CASPER_SMTP_PASSWORD`, `CASPER_SMTP_FROM` (for `send_email`)

---

## How to Run & Use Casper

Launch Casper from the project root:
```powershell
python -m app.main
```

### Controls
- **Click Casper**: Toggle the floating chat popup above him.
- **Drag Casper**: Move him along the taskbar/screen.
- **Right-Click Casper**: Quick menu (`Show/Hide Chat`, `Feed Dry Food`, `Wake Up`, `Quit Casper`).
- **Dry Food button**: Feeds Casper (+25 energy, up to 100) and plays the `EATING` animation.
- **Mic button**: Click once to record (`LISTENING`), click again (`Stop`) to transcribe and send.
- **Speaker (`🔊` / `🔇`) & Language (`EN` / `AR`) buttons**: Toggle voice replies and UI direction.

### Example Prompts
- `"Wake up"` / `"اصحى"`
- `"Remind me in 30 minutes to drink water"` / `"فكرني بعد ساعة أشرب مية"`
- `"Create a sticky note: Review lecture 3"`
- `"Translate to Arabic (technical): Run pytest to verify all unit tests"`
- `"Summarize this and save it to lecture1.txt: ..."`
- `"Save contact brother Omar +201001234567"` → `"Send WhatsApp to brother saying On my way!"`
- `"Set brightness to 60"` / `"Enable Windows autostart"`

---

## Project Structure

```text
Casper_pet_assistant/
├── app/
│   ├── main.py                  # Application entry point
│   ├── config.py                # .env loader, validation & RTL/LTR helpers
│   ├── brain/
│   │   ├── groq_client.py       # Groq client with multi-model fallback & tool calling
│   │   ├── gemini_client.py     # Optional Gemini fallback client
│   │   └── prompts.py           # Token-efficient adaptive system prompt
│   ├── tools/
│   │   ├── registry.py          # Tool schemas & dynamic confirmation policy
│   │   ├── guardrails.py        # URL, app allowlist & text validators
│   │   ├── builtin_tools.py     # Status, open_url, open_app, notes
│   │   ├── device_controls.py   # Volume & brightness controls
│   │   ├── messaging_tools.py   # Contacts, WhatsApp URI & SMTP email
│   │   ├── reminders_store.py   # JSON reminders persistence
│   │   ├── reminders_tool.py    # Natural English/Arabic time parsing & tools
│   │   ├── sticky_notes_store.py# JSON sticky notes persistence
│   │   ├── sticky_notes_tool.py # Sticky notes tools
│   │   ├── summarizer_tool.py   # Safe .txt/.md summarizer & file writer
│   │   ├── translation_tool.py  # Free-tier translator
│   │   └── startup_tool.py      # Windows Startup .vbs helper
│   ├── ui/
│   │   ├── pet_window.py        # Transparent taskbar pet, walking, sleep & timers
│   │   ├── chat_widget.py       # Floating chat panel, confirmation bar & ReminderPopup
│   │   ├── sticky_note_window.py# Draggable desktop sticky note cards
│   │   └── sprites.py           # Pillow magenta background removal & trimming
│   └── voice/
│       ├── stt.py               # Push-to-talk recorder & Whisper transcription
│       └── tts.py               # edge-tts synthesis & QMediaPlayer playback
├── assets/avatar/               # 14 transparent pixel-art sprites (+ raw/ backups)
├── data/                        # Local JSON data (contacts, notes, reminders, stickies, summaries)
├── tests/                       # Pytest unit test suite
├── .env.example
├── .gitignore
└── requirements.txt
```

---

## Running Tests

Run the full unit test suite (uses mocked APIs/hardware and headless PyQt6):
```powershell
python -m pytest -v
```
