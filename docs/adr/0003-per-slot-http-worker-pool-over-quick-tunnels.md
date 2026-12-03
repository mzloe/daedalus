# Per-slot HTTP worker pool over Cloudflare Quick Tunnels

Live SDXL generation and CLIP scoring run on a remote GPU server (`daedalus worker`, launched inside Colab or Kaggle) exposed via a free Cloudflare Quick Tunnel (`cloudflared`), while the user stays inside their local laptop UI. Because Cloudflare Quick Tunnels do not support Server-Sent Events (SSE) and enforce a 125-second proxy read timeout (`Error 524`), the local client sends one short HTTP `POST` per **Slot** (or per **Benchmark** prompt) rather than one long streaming request, and supports a configurable pool of `(url, token)` **Worker** endpoints with automatic failover if a free GPU session disconnects or hits quota.

## Considered Options

- **Gradio `share=True` inside Colab**: Zero custom transport code, but forces the user out of their local UI, loses local disk persistence of **Runs**, and breaks cleanly decoupling `ui/` from GPU execution.
- **Single SSE streaming request per Comparison**: Cleaner single-request feel, but explicitly unsupported by Cloudflare Quick Tunnels and vulnerable to Error 524 on multi-slot runs or multi-prompt **Benchmarks**.

## Consequences

- Each **Slot** finishes in ~8–20 seconds per request (well below the 125s proxy limit) and appears live in the local UI as soon as its response arrives.
- Partial progress is preserved on **Worker** disconnect: completed **Slots** stay visible and saved while remaining **Slots** fail over to the next healthy **Worker**.
- Every new Colab start generates a fresh ephemeral `*.trycloudflare.com` URL and bearer token that must be pasted into the local UI's Worker Pool bar.
