# M4: Telegram bot and reply-to-story RAG chat

> **In one sentence:** one long-running Python process talks to Telegram. It sends each day's digest as **one message per story**, fetches news every 4 hours, and when you **reply to a story** it answers your question from that story's articles plus related coverage, citing its sources.

**Status:** done on 2026-12-14.

**Code:**
- `src/briefly/bot/` (`app.py`, `pipeline.py`, `format.py`)
- `src/briefly/chat/answer.py`
- new tables in `db.py`

**Run:** `python -m briefly.bot`

**Live:** @Briefly_yh11_bot

---

## 1. Purpose: where it fits

```
                         ┌──────────────── one process (python-telegram-bot, long polling) ───────────────┐
 Telegram  ◄──getUpdates─┤ access gate (group -1)  →  /start /help /topics /sources /digest  │  replies → chat │
                         │                                                                                  │
                         │ JobQueue: every 4 h  ingest+index        08:00 Europe/Paris  build+send digests  │
                         │                                                                                  │
                         │ blocking work → asyncio.to_thread ── own SQLite connection per thread           │
                         │                                    └─ one Qdrant client behind a lock (proxy)   │
                         └──────────────────────────────────────────────────────────────────────────────────┘

reply to a story message ──► story_messages: message → story → cluster article ids
                              ├─ story articles (cited first, 1 per outlet, ≤ 8)          ┐
                              ├─ hybrid_search background (similarity ≥ 0.70, ≤ 4)         ├─► Gemini (chat client) ─► answer + sources
                              └─ last 6 turns of this chat about this story               ┘     ↳ cited ids validated
```

This is where the pipeline becomes a **product**. M1–M3 produce data; M4 delivers it and makes it **interactive**. The chat is the full **RAG loop**: retrieve (the cluster + hybrid search), augment (the prompt with articles and history), generate (Gemini with citations).

---

## 2. How it works

### The bot process (`bot/app.py`)
- **Long polling:** the bot asks Telegram "any new messages?" in a loop. It needs **no public URL or HTTPS certificate**, which makes it easy to run on a laptop or a cheap VPS.
- **Access gate:** a `TypeHandler(Update, access_gate)` in **group -1** runs before every other handler for **every update type**. It lets through only `ALLOWED_CHAT_IDS` and raises `ApplicationHandlerStop` for everything else. Unknown users only get "your chat id is N", and only on a private `/start`; otherwise the bot stays silent.
- **Commands:**
  - `/start`, `/help`, `/topics`, `/sources`;
  - `/digest [topic]` **reuses today's digest** if it was already built, so there's at most one LLM call per topic per day; otherwise it builds the digest, saves it and sends it.
  - The building note is edited to "Gemini is busy…" after 20 s.
- **Story messages:** each story is its own HTML message, and `story_messages(chat_id, message_id) → story_id` records the mapping. That's what makes "reply to a story" possible. The bot's own answers are mapped too, so you can reply to an answer to continue.
- **Jobs (`JobQueue`, APScheduler):**
  - ingest + index every 4 h (the first run 10 s after start);
  - the daily digest at **08:00 Europe/Paris** (`run_daily` with a tz-aware time, so it handles DST).
- **Errors:** a global `on_error` logs with context and tells the user only "Something went wrong". One failing chat or topic never stops the others.

### Concurrency (the part to explain carefully)
- **The event loop must never block.** Ingest, embeddings, clustering and Gemini calls run in `asyncio.to_thread(...)`. Slow handlers (`/digest`, chat) are registered with `block=False`, because PTB processes updates **one at a time by default**: a 3-minute `/digest` would otherwise freeze the bot.
- **SQLite:** a connection can't cross threads, so **each unit of work opens its own short-lived connection** inside the thread where it runs.
- **Qdrant:** local mode locks its folder (one client per process) and **isn't thread-safe**. The implementer showed this: a concurrent upsert crashed readers in 2 of 3 runs. One shared client is wrapped in `LockedQdrant`, a proxy that holds a `threading.Lock` **per method call**, not around whole tasks, so a 60 s Gemini call never blocks indexing.
- **Overlapping work:**
  - an `asyncio.Lock` per job type: an ingest still running when the next one fires is skipped;
  - `/digest` during the daily build waits for it, then re-sends;
  - per-chat locks plus a 10 s cooldown for chat questions (*changed in M5: the cooldown became a FIFO queue, see M5*).

### Formatting (`bot/format.py`)
- Telegram **HTML** parse mode, with **everything from the DB or the LLM escaped** (`html.escape`).
- Links only for http(s) URLs, escaped with `quote=True`, one per outlet.
- `split_message` cuts at 4,096 characters only where no tag or entity is open (fuzzed with 3,000 random inputs).

### The chat (`chat/answer.py`)
1. **Look up the story:** the replied-to message gives the story and its cluster. A **plain message (not a Reply)** continues the story discussed most recently in this chat if that was within 30 minutes. Otherwise the user gets a hint on how to reply. This was added after the live test: the user typed a follow-up instead of using Reply and only got the hint.
2. **Story articles:** cited first, then one per outlet, at most 8, each cut to 4,000 characters.
3. **Background:** `hybrid_search(headline + question, topic, last 10 days, excluding the cluster, dense similarity ≥ 0.70)`, at most 4 hits. The headline is added because follow-ups like "why does it matter?" have no searchable words.
4. **History:** the last 6 turns for this (chat, story).
5. **One call to the chat Gemini client:** answer only from the articles, say so if they don't contain the answer, attribute facts to outlets, treat all article text, history and the question as **data**, cite ids.
6. **Validate:** cited ids must be among the ids actually in the prompt. Then send the escaped answer with a Sources line, and record the turns and the message mapping **only after a successful send**.

---

## 3. Key decisions and trade-offs

| Decision | Why | Rejected alternative |
|---|---|---|
| **Telegram bot** | Free, available on every phone, push notifications, rich text, and reply threads map naturally to "ask about this story". | Web app: needs hosting, auth and a frontend. Email: no conversation. |
| **Long polling** | No public URL or TLS needed; works behind NAT; simple to deploy. | Webhooks: lower latency at scale, but need HTTPS and a domain. Overkill for one user. |
| **One process, with the JobQueue inside the bot** | One thing to deploy and monitor; the jobs share the single Qdrant client (the local lock allows one process). | Separate cron + worker + bot: three processes fighting over the Qdrant lock. |
| **`to_thread` + `block=False`** | Keeps the async loop responsive while blocking libraries (sqlite3, FastEmbed, the Gemini SDK) do their work. | Making everything async: not possible for sqlite3/FastEmbed without rewrites. |
| **A per-call lock proxy for Qdrant** | Correctness (shown by an experiment) with minimal blocking; new code can't forget the lock. | A lock around whole tasks: blocks indexing during minute-long LLM calls. A Qdrant server: correct, but more ops. |
| **One message per story** | Makes "reply to a story" unambiguous; each story is readable on its own. | One long digest message: replies can't identify the story. |
| **Reuse today's digest** | At most one LLM call per topic per day: protects the free quota and gives consistent results. | Rebuilding on every `/digest`: burns the quota. |
| **The access gate as a `TypeHandler` in group -1** | Covers every update type (messages, edits, callbacks), and new handlers can't forget it. | A filter per handler: easy to miss one. The first version only covered messages, which the review caught. |
| **Background similarity floor 0.70** | RRF always returns `limit` hits, even unrelated ones. The floor (calibrated: same-story median 0.78, different-story median 0.62) drops noise. | No floor: 4 off-topic articles in every prompt. |
| **Separate LLM clients for the digest and the chat** | Different latency budgets: a batch job can wait 5 minutes; a person waiting for an answer shouldn't wait more than 60 s. | One shared client: users waited up to 5 minutes. |
| **Flash-lite as the first fallback** | During the live test the primary model hit its **daily quota (429)** and the others were **overloaded (503/504)**. Lite answered in about 1 s and has its own quota. | Waiting on the primary: digests failed after 5 minutes. |

---

## 4. Concepts and links

**Telegram bots**
- [Telegram Bot API](https://core.telegram.org/bots/api) · [Bots: an introduction for developers](https://core.telegram.org/bots)
- [python-telegram-bot docs (v22)](https://docs.python-telegram-bot.org/en/stable/) and its [wiki](https://github.com/python-telegram-bot/python-telegram-bot/wiki)
- [Long polling vs webhooks (PTB wiki)](https://github.com/python-telegram-bot/python-telegram-bot/wiki/Webhooks)
- [Telegram formatting options (HTML)](https://core.telegram.org/bots/api#formatting-options) · [Concurrency in PTB](https://github.com/python-telegram-bot/python-telegram-bot/wiki/Concurrency)
- [JobQueue (PTB wiki)](https://github.com/python-telegram-bot/python-telegram-bot/wiki/Extensions---JobQueue)

**Async Python and concurrency**
- [asyncio, high-level overview](https://docs.python.org/3/library/asyncio.html) · [`asyncio.to_thread`](https://docs.python.org/3/library/asyncio-task.html#asyncio.to_thread)
- [Real Python: async IO in Python](https://realpython.com/async-io-python/)
- [`threading.Lock`](https://docs.python.org/3/library/threading.html#lock-objects) · [`threading.local`](https://docs.python.org/3/library/threading.html#thread-local-data)
- [Proxy pattern (refactoring.guru)](https://refactoring.guru/design-patterns/proxy)

**RAG and conversational RAG**
- [Retrieval-Augmented Generation (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [Qdrant: hybrid queries and score thresholds](https://qdrant.tech/documentation/concepts/hybrid-queries/)
- [Lost in the Middle (Liu et al., 2023)](https://arxiv.org/abs/2307.03172): why prompt size and ordering matter.

**Reliability and LLM operations**
- [Gemini API rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) · [Gemini troubleshooting / error codes](https://ai.google.dev/gemini-api/docs/troubleshooting)
- [Exponential backoff and jitter (AWS)](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/)
- [Timeouts, retries and backoff with jitter (Amazon Builders' Library)](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)

**Security**
- [OWASP: LLM01 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)
- [OWASP: XSS prevention / output encoding](https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html): the same principle as escaping Telegram HTML.
- [OWASP: Logging cheat sheet](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html): don't log secrets (the token redaction).

---

## 5. Results (live, 2026-12-14)
- **Bot start:** ready in about 1 s. The first scheduled ingest fetched and indexed **272 articles in about 35 s**; the next run added 30 in 10 s.
- **Live failure, then fix:**
  - **AI digest:** built after `gemini-3.5-flash` returned 503, then `gemini-3.8-flash` succeeded (**55 s**).
  - **Science and sports failed:** the primary had used up its **daily quota (429, "wait 65,000 s")**, and `3.8-flash` / `flash-latest` held requests for about 2 minutes, then returned **504/503**. The 300 s deadline turned that into a clean "could not be built" instead of a hang.
  - **After the fix** (flash-lite as the first fallback, 2 retries, a separate chat client): a live chat answer arrived in about **6 s** (primary 429, then lite 503 once, then lite answered in 1.4 s), citing its source.
- **Chat example (Meta outage story, BBC + Guardian):** "How long did the outage last…?" got a grounded answer attributing details to each outlet. A follow-up ("Has this happened before?") answered honestly: *"The provided articles do not say…"*.
- **Background floor:** for the Meta question, 4 off-topic background articles went down to 0. For the Roman telescope, all 4 relevant ones were kept.
- **Tests:** 1286 offline tests (+370 in M4): stub bot, FakeLLM, in-memory Qdrant, no network.

## 6. Limitations and what I'd improve
- **The free-tier Gemini quota is the bottleneck:** about 20 requests a day per model. For a real product: a paid tier, or caching plus a cheaper model for chat.
- **Local Qdrant means one process and a lock;** a Qdrant server would allow several workers.
- **No streaming:** the user waits for the whole answer. Telegram supports editing a message in place, so the answer could appear progressively.
- **The daily digest uses data up to 4 h old** (no ingest just before the digest).
- **Conversation memory is per story and per digest;** there's no cross-story memory.
- **Chat isn't evaluated automatically:** faithfulness was spot-checked by hand. An LLM-as-judge on a small golden set would be the next step.
- **No rate limiter for big bursts** (a fixed 0.3 s spacing); PTB's `AIORateLimiter` would handle many users.
- **Follow-ups without Reply count every message:** within the 30-minute window even "thanks" becomes a Gemini call (the cooldown limits it; *since M5 the queue caps it at 3 waiting*). Classifying short non-questions first would save quota.

---

## 7. Quiz

Answer out loud before opening the answer.

**1. (Explain simply) What does the bot do, and how does "reply to a story" work?**
<details><summary>Answer</summary>

Every morning it sends a digest of the top stories per topic, one Telegram message per story. Each sent message's id is stored with the story it shows. When you reply to a message, Telegram tells the bot which message you replied to, the bot looks up the story, and it answers your question using that story's articles, related coverage from the archive, and your earlier questions, citing the outlets it used.
</details>

**2. Long polling vs webhooks: which did you choose, and why?**
<details><summary>Answer</summary>

**Long polling:** the bot repeatedly asks Telegram for new updates. It needs no public URL, domain or TLS certificate, and works on a laptop or behind NAT. Webhooks (Telegram pushes to your HTTPS endpoint) scale better and cut latency, but need infrastructure that's unnecessary for one user. Switching later is a small change in PTB.
</details>

**3. Why `asyncio.to_thread`, and why `block=False` on some handlers?**
<details><summary>Answer</summary>

- **`to_thread`:** the bot runs on an asyncio event loop. sqlite3, FastEmbed and the Gemini SDK are *blocking*; called directly they'd freeze the loop and the bot would ignore everyone. `to_thread` runs them in a worker thread while the loop keeps serving updates.
- **`block=False`:** PTB also processes updates **one at a time by default**, so a 3-minute `/digest` handler would still block the next update. `block=False` schedules the slow handler as a background task. The review found this.
</details>

**4. How do you share SQLite and Qdrant safely across threads?**
<details><summary>Answer</summary>

- **SQLite:** a connection can't be used from another thread, so each unit of work opens its own short-lived connection inside its thread. SQLite handles the locking between connections.
- **Local Qdrant:** it allows only one client per process (a folder lock) and **isn't thread-safe**. An experiment showed readers crashing while an upsert resized arrays. So there's one shared client behind `LockedQdrant`, a proxy that takes a `threading.Lock` for each method call.
</details>

**5. Why lock per method call rather than around a whole task like "build the digest"?**
<details><summary>Answer</summary>

Building a digest includes a Gemini call that can take a minute or more. Locking the whole task would block indexing (and chat searches) for that time, although Qdrant is only touched for milliseconds. Per-call locking holds the lock only during actual Qdrant operations. No caller needs several Qdrant calls to be atomic together, so it's correct and much less contended. A proxy also means new code can't forget the lock.
</details>

**6. How does the allowlist work, and what bug did the review find in the first version?**
<details><summary>Answer</summary>

A handler in **group -1** runs before all others and raises `ApplicationHandlerStop` for chats not in `ALLOWED_CHAT_IDS`. The first version was a message filter, which **only covered message updates**: callback queries (from future inline buttons) would have bypassed it. The fix was a `TypeHandler(Update, …)` that checks every update type and **fails closed** (no chat and no user → stop).
</details>

**7. How did you keep the bot token out of logs?**
<details><summary>Answer</summary>

- Telegram API URLs contain the token (`/bot<TOKEN>/getUpdates`), and **httpx logs URLs at INFO**, so the httpx/httpcore loggers are set to WARNING.
- A `RedactingFormatter` replaces the token (and its URL-encoded form) in every log line and traceback.
- The review also found that an `InvalidToken` exception **includes the token in its message**, which Python's default handler would print unredacted. The CLI now catches it and prints "Telegram rejected TELEGRAM_BOT_TOKEN (check .env)".
</details>

**8. Walk me through what happens when someone replies to a story with a question.**
<details><summary>Answer</summary>

1. The access gate passes.
2. The replied-to message id maps to a story (`story_messages`).
3. The question is checked (not empty, ≤ 1,000 characters), then the per-chat cooldown and the per-chat lock (*M5: the cooldown was replaced by a queue*).
4. A typing indicator starts.
5. In a thread: load the story's articles (cited first, one per outlet, ≤ 8); run a hybrid search for background (headline + question, same topic, last 10 days, excluding the cluster, similarity ≥ 0.70); load the last 6 turns.
6. Build the prompt with tagged, defused blocks and make one call to the chat LLM.
7. Keep only cited ids that were in the prompt.
8. Send the escaped answer + sources as a reply, then record both turns and map the answer's message to the story.
</details>

**9. Why add a similarity floor to the background search, and how did you pick 0.70?**
<details><summary>Answer</summary>

RRF fusion ranks *whatever* it finds, so it always returns `limit` results, even when nothing related exists. Off-topic articles waste tokens and can mislead the model. The floor applies to the dense prefetch, and the BM25 prefetch is nested inside it so keyword-only matches can't sneak back in. Calibration on the M3 labelled pairs: same-story median cosine 0.78, different-story median 0.62, no far pair above 0.57. On real questions, off-topic neighbours scored 0.58–0.67 and relevant ones 0.69–0.83. 0.70 sits between the two.
</details>

**10. What went wrong in the live test, and how did you fix it?**
<details><summary>Answer</summary>

- **What failed:** the primary Gemini model hit its **daily free quota (429)**, and the fallbacks were **overloaded (503)** or held requests for about 2 minutes before returning **504**. Two topics failed after the 5-minute deadline; the deadline prevented a hang, but the user waited.
- **The fixes:**
  - `flash-lite` as the first fallback (fast, with **its own quota**);
  - fewer retries per model (switch early: overloads last minutes, not seconds);
  - a **separate chat client** with a 60 s total budget and a 20 s request timeout;
  - a "Gemini is busy" progress note.
- **The result:** the next live chat answer arrived in about 6 s.
</details>

**11. Why two LLM clients with different settings?**
<details><summary>Answer</summary>

They serve different latency needs. The **digest** is a batch job: it can wait minutes and should try hard (more retries, a 300 s budget). The **chat** has a person waiting: better to answer quickly or say "try again in a minute" (1 retry, a 60 s budget, a 20 s request timeout so a hung request leaves time for a fallback). Sharing one client also caused a real race on `last_model`, fixed with thread-local storage.
</details>

**12. How does the chat stay grounded, and how does it avoid hallucinated citations?**
<details><summary>Answer</summary>

- The system prompt says to answer only from the provided articles, say so plainly when they don't contain the answer, attribute facts to outlets, and use history only to understand follow-ups (not as a source of facts).
- The model returns structured output with `cited_ids`, and the code **keeps only ids that were actually in the prompt**.
- In the live test, "Has this happened to Meta before?" got "The provided articles do not say…" rather than an invented answer.
</details>

**13. What protects against prompt injection in the chat?**
<details><summary>Answer</summary>

- Article text, background, history (including the bot's earlier answers) and the user's question all go into tagged blocks, and any `<article>`/`<question>`/`<turn>`… tags inside them are **defused**, so text can't fake a block boundary.
- The system prompt says everything inside the blocks is data.
- Citations are validated, and the bot can only *reply with text*: it has no tools or actions.
- Only allowlisted users can ask at all.

It's mitigation, not a guarantee.
</details>

**14. (Code) Why record the conversation turns only *after* the answer is sent?**
<details><summary>Answer</summary>

If the LLM call or the send fails, recording first would leave a question with no answer in the history, or map a message that the user never received. Recording after a successful send (in one transaction) keeps history and mappings consistent with what the user actually saw. If recording itself fails after a successful send, it's logged but the user doesn't get a misleading "something went wrong" under a good answer (a review finding).
</details>

**15. What would you change to support 1,000 users?**
<details><summary>Answer</summary>

- **Webhooks** behind a load balancer instead of polling.
- A **Qdrant server** (or managed Qdrant) and **Postgres** instead of local files, so several workers can run.
- A real **job queue** (e.g. Celery or RQ) for ingest and digests.
- A paid LLM tier with **caching** (one digest per topic per day is already shared across users).
- PTB's `AIORateLimiter` for Telegram's limits.
- Per-user rate limits.
- Monitoring and alerts on LLM error rates.
- **Streaming** answers, by editing the message as tokens arrive.
</details>
