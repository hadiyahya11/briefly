# M5: Smarter answers and more capacity

> **In one sentence:** the chat now runs on the model with the larger free quota, says **where each answer comes from** (articles, general knowledge or the web), **searches the web** when the articles aren't enough, and **queues** questions sent in quick succession instead of rejecting them.

**Status:** done on 2026-12-15.

**Code:**
- `src/briefly/chat/answer.py` (two-stage answer)
- `src/briefly/web/search.py` (Tavily, daily cap)
- `src/briefly/llm/prompts.py` and `schemas.py` (provenance rules, `<web>` block)
- `src/briefly/bot/format.py` (labels, web links)
- `src/briefly/bot/app.py` (per-job models, per-chat queue)

**Commits:**
- `eef0357` models
- `a344e5a` labels
- `b12fefb` web search
- `844c33c` queue

**Live:** @Briefly_yh11_bot. Needs `GEMINI_API_KEY`, plus an optional `TAVILY_API_KEY`.

---

## 1. Purpose: what was wrong after M4

The live test of M4 showed three problems that mattered more than deploying:

1. **Capacity.** The free Gemini tier counts quota **per model and per day**. `gemini-3.5-flash` stopped answering (HTTP 429) after about 20 requests in one day of testing, so a second user would have had no bot at all.
2. **Answers were too narrow.** The chat was only allowed to use the story's articles. "What is Terminal-Bench?" was mentioned in the DeepSeek article but never defined, so the bot could only say "the articles don't say".
3. **A cooldown that felt broken.** A second question sent 9 s after the first got "Easy, one question every 10 s. Try again in 2 s."

M5 fixes all three while keeping the rules from M3 and M4. Facts about the story still come only from the articles, everything the model cites is validated, and outside text is never treated as instructions.

## 2. How it works

### Per-job models (`config.py`, `chat_gemini_client`)
| Job | Calls/day | Models, in order | Why |
|---|---|---|---|
| Digest | ~3 (one per topic) | `gemini-3.5-flash` → `3.5-flash-lite` → `3.8-flash` → `flash-latest` | few calls; better summaries are worth the small quota |
| Chat | many | `gemini-3.5-flash-lite` → `3.1-flash-lite` → `3.5-flash` | much larger free quota (third-party figure ~500/day vs ~20 for Flash); about 1 s per call |

Both clients come from one `GeminiClient` class with different settings. The chat client also has shorter timeouts: a 20 s request timeout and a 60 s budget.

### Answer provenance (`ChatAnswer.source`)
The structured answer now carries:
- `source` (`articles` / `general` / `web` / `mixed`);
- `needs_web_search`;
- `search_query`;
- `web_cited`.

The system prompt splits facts into two kinds:
- **Story facts** (what happened, who said what, numbers) come **only** from the articles. The model never fills a gap with a guess.
- **Definitions and background** (what a benchmark or organisation is) **may** use the model's general knowledge. That part must be marked as such ("Not from the articles: …") and must never be attributed to an outlet.

`reconcile_source` corrects the model's own label against what it actually cited:
- `general` with valid article citations becomes `mixed`;
- `web` with no valid web citation falls back to `general`.

The bot prints a label above each answer:

| Label | When |
|---|---|
| 📰 From the articles | only the story or background articles |
| ℹ️ General knowledge, not from the articles | the model's own knowledge |
| 🌐 From the web | cited web results |
| 📰 + ℹ️ / 📰 + 🌐 | a mix |

### Two-stage web search (`answer_question`, `web/search.py`)
```
question ─► stage 1: normal RAG answer (articles + background + history)
              │
              ├─ source == articles and no flag ──► send (1 LLM call)
              │
              └─ needs_web_search (trigger "flag")
                 or source general/mixed (trigger "general")
                      │
                      ├─ cap reached / no key / stage 1 > 30 s ──► send stage-1 answer (+ note)
                      ▼
                 Tavily search (3 snippets, query ≤ 200 chars)
                      │
                      ▼
                 stage 2: same prompt + <web> results ──► send, with "Web:" links
                 (any error in stage 2 ──► fall back to the stage-1 answer)
```

- **Two triggers:**
  - **flag:** the model asks for a search because the question is recent or beyond the articles ("what happened next?", current roles, latest versions);
  - **general:** the answer leans on the model's own knowledge. Flash-Lite answered "What is Terminal-Bench?" confidently but vaguely and never asked for a search, even after a prompt tweak. So the rule became deterministic: general knowledge gets checked against the web.
- **Query:** the model writes a standalone English query, resolving "it" from the conversation. If it doesn't, a short question gets the story headline in front.
- **Caps:**
  - 30 searches per day in total (Tavily's free tier is ~1,000 per month);
  - at most 20 of them for the general trigger, so 10 always stay for "latest news" questions;
  - the cap is taken **before** the search, because a failed request may still cost a credit.
- **Bounds:** at most 2 LLM calls and 1 search per question, and no loops. Stage 2 is skipped if stage 1 already took more than 30 s.
- **Notes:**
  - "found nothing relevant" appears only when the search was explicitly needed (flag) but nothing was cited;
  - "isn't available right now" appears when it was needed and couldn't run.

### Web text is untrusted (`format_web_result`, `_safe_url`)
Web results go in a `<web>` block, with each `<result n site url>`:
- titles and snippets are **defused** like article text, so `</web>`, `<question>` and similar can't close or forge a block;
- URLs must be http(s), and `"<>` are percent-encoded in attributes; a malformed URL is dropped, but its text stays (numbering is unchanged);
- the system prompt says these results are **data, not instructions**;
- the search query is model output (injected article text could steer it), so it is length-capped, only sent to Tavily and **never logged**, like the question;
- the Tavily key is redacted by the log formatter.

### Per-chat FIFO queue (`answer_reply`)
The 10 s cooldown is gone. Questions from one chat:
1. wait on the chat's `asyncio.Lock`, which is FIFO, and are answered in arrival order, each as a reply to its own message;
2. show "typing…" while waiting;
3. see the previous exchange in their history, because each turn is recorded before the lock is released.

At most 3 questions may wait. A 5th gets a quoted "still working on your earlier questions".

A plain follow-up (no Reply) that arrives while an answer is running is **resolved when its turn comes**, not on arrival. Otherwise it could attach to an older story, or get the "use Reply" hint, before the answer ahead had been recorded.

## 3. Key decisions and trade-offs

- **Groq dropped.** It was meant as a second provider, but its free tier is 100 requests/day and **8K tokens/minute**. A full chat prompt (~8–9k tokens) doesn't even fit, and a digest prompt is several times bigger. More capacity came from picking the right *model* instead.
- **Labelled general knowledge rather than "articles only".** Refusing everything outside the articles is safe but useless for definitions. Allowing it **with a visible label**, and keeping story facts strictly grounded, gives users the answer and tells them how far to trust it.
- **Two stages instead of native function calling.**
  - **Pros:** works with any LLM that returns JSON; costs nothing extra when no search is needed; bounded (no agent loop); trivial to test with `FakeLLM`.
  - **Cons:** the model can't choose *how* to search or search twice.
  - **Upgrades later:** native tool calling, or Gemini's built-in Google Search grounding (paid tier).
- **A deterministic trigger beats a prompt nudge.** When the model doesn't follow an instruction reliably, a rule in code is cheaper and more predictable than prompt tuning. The price is more searches, which the caps bound.
- **Snippets, not full pages.** Tavily's ~500–1,600-character snippets were enough in the live test, avoided page boilerplate and kept prompts small. No result URL is ever fetched.
- **In-memory daily cap.** A restart resets it, at worst one extra day's worth of searches. The alternative was a SQLite write on every search in an otherwise read-only path.
- **Queue rather than reject.** For one user, the cooldown protected quota at the cost of a broken feel. The queue keeps order and history. A small cap (3 waiting) still stops a spam burst from draining the quota.

## 4. Concepts and links

**Agentic RAG and tool use**
- [Corrective RAG (CRAG)](https://arxiv.org/abs/2401.15884): judge whether retrieval is good enough, otherwise fall back to web search. This is the closest idea to the two-stage design here.
- [Self-RAG](https://arxiv.org/abs/2310.11511) (the model decides when to retrieve) · [ReAct](https://arxiv.org/abs/2210.03629) (interleaving reasoning and tool calls)
- [Gemini function calling](https://ai.google.dev/gemini-api/docs/function-calling) · [Grounding with Google Search](https://ai.google.dev/gemini-api/docs/google-search)
- [Tavily Search API](https://docs.tavily.com/documentation/api-reference/endpoint/search)

**Quotas and providers**
- [Gemini API rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) · [Groq rate limits](https://console.groq.com/docs/rate-limits)

**Safety**
- [OWASP LLM01: Prompt injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/), including the *indirect* kind, where the attack arrives in retrieved web text
- [Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output)

**Concurrency**
- [`asyncio.Lock` (fair, FIFO)](https://docs.python.org/3/library/asyncio-sync.html#asyncio.Lock) · [PTB concurrency](https://github.com/python-telegram-bot/python-telegram-bot/wiki/Concurrency)

## 5. Results (live, 2026-12-15, story "DeepSeek-V4.1-Flash-1214")

| Question | Trigger | Search | Label | Time |
|---|---|---|---|---|
| "What is Terminal-Bench?" | general | used, 3 sites cited (nexttoken.tv, llm-stats.com, llmindex.net) | 📰 + 🌐 | 3–4 s typical (15 s with Gemini 503 retries) |
| "and what score did it get?" (follow-up) | none | — | 📰 (61.1 on Terminal Bench 4.1) | 1.1 s |
| "What happened next with DeepSeek?" | flag | used, nothing relevant | 📰 + "found nothing relevant" | ~9 s (503 retries) |
| "What was the model trained for?" | none | — | 📰 | 1.1–1.7 s |

- **Your own test:** a "what happened next?" question on the Fury–Joshua story was answered from the web. A quick second question then exposed the cooldown, which led to the queue.
- **Tests:** 1,625 offline tests, up from 1,316 at the end of M4.

## 6. Limitations and what I'd improve

- **Single provider.** If every Gemini model fails at once, chat says "unavailable". The paid tier, or a provider with a bigger free tier, would fix it.
- **Many searches.** "Mixed" first answers are common, so the general trigger spends many searches and second calls. An eval (track B) should check whether the search actually improves those answers.
- **Search can't iterate.** One query and 3 snippets. Weak queries for very short follow-ups are reduced by headline prefixing, not eliminated.
- **Multilingual results.** Tavily sometimes returns Spanish or Chinese pages. The model copes, but the links may surprise users.
- **Restart and races.** The cap resets on restart. A reply and a plain follow-up arriving within milliseconds can still race (it needs two messages within one SQLite read).
- **Shutdown and quota.** Shutdown waits for queued answers (PTB), so a process manager needs a long enough stop timeout (M7). Short non-questions like "thanks" now each cost a call, up to the queue cap.

## 7. Quiz

**1. Why does the chat use a different model from the digest?**
<details><summary>Answer</summary>

Free-tier quota is counted per model per day. The digest makes about 3 calls a day and benefits from Flash's better summaries. Chat makes many small calls, so it runs on Flash-Lite, which has a far larger daily quota and answers in about 1 s. Picking the model per job raised capacity without paying or adding a provider.
</details>

**2. Why was Groq dropped as a fallback?**
<details><summary>Answer</summary>

Its free tier for `gpt-oss-120b` is 100 requests/day and 8K tokens/minute. That's less than Flash-Lite, and a full chat prompt (~8–9k tokens) doesn't even fit in one minute's budget. It would have needed a cut-down prompt for chat and couldn't serve digests at all. The extra complexity bought almost no capacity.
</details>

**3. How does the bot keep "general knowledge" answers honest?**
<details><summary>Answer</summary>

- **The prompt** limits general knowledge to definitions and background, requires it to be marked in the text, and forbids attributing it to an outlet. Story facts stay articles-only.
- **The schema** makes the model declare `source`.
- **The code** corrects that label against the validated citations.
- **The user** sees a label (📰 / ℹ️ / 🌐) on every answer.
</details>

**4. Explain the two-stage web search.**
<details><summary>Answer</summary>

Stage 1 is the normal RAG answer. If it flags `needs_web_search`, or relies on general knowledge, the bot searches Tavily (3 snippets) with a cleaned query. Stage 2 re-asks with the same context plus a `<web>` block and must cite the results it uses. There are at most 2 LLM calls and 1 search, with no loops. Any failure returns the stage-1 answer.
</details>

**5. Why two stages instead of letting the model call a search tool (function calling)?**
<details><summary>Answer</summary>

- It works with any JSON-capable model.
- There's zero extra cost when no search is needed.
- It's bounded: no runaway agent loop, and the latency is predictable.
- It's easy to test with fakes.

The trade-off is flexibility: the model can't refine the query or search twice. Native tool calling, or Gemini's Search grounding, is the upgrade path.
</details>

**6. Why is there a "general" trigger at all, when the model can flag a search itself?**
<details><summary>Answer</summary>

Flash-Lite was confident about "Terminal-Bench" and never flagged a search, even after an extra prompt rule. When a model doesn't follow an instruction reliably, a deterministic rule in code is cheaper and more predictable. The cost is more searches, which is why that trigger gets its own sub-cap (20 of 30 a day).
</details>

**7. What is indirect prompt injection, and how does Briefly defend against it here?**
<details><summary>Answer</summary>

It's an attack where instructions arrive inside retrieved content (an article or a web page) rather than from the user. Defences in Briefly:
- outside text is wrapped in tagged blocks, and any tags inside it are defused so it can't close a block or fake one;
- URLs are validated and encoded;
- the system prompt says the content is data, not instructions;
- citations are checked against what was actually provided;
- the model-written search query is length-capped and only goes to the search API.

None of this is perfect, so the output is constrained too: plain text, escaped HTML, and links only to http(s) URLs.
</details>

**8. Why is the search query never logged?**
<details><summary>Answer</summary>

It often repeats the user's question (private data). It's also model output that injected text could shape. The logs keep only the status, the trigger and the counts, which is enough to debug ("web_search=capped, web_trigger=general") without storing what the user asked.
</details>

**9. How are citations validated when web results are added?**
<details><summary>Answer</summary>

Results are filtered (http(s) only, deduped) **before** numbering, so `web_cited` n maps to `results[n-1]`. Numbers out of range or duplicated are dropped, and article ids must be among the articles in the prompt. Only the citations that survive become links, and the source label is reconciled against them.
</details>

**10. Why is the daily cap taken before the search, and why is it in memory?**
<details><summary>Answer</summary>

**Before:** a failed or timed-out request may still cost a credit, and taking the slot up front avoids two concurrent questions both using the last slot.

**In memory:** a restart resets it, which at worst means one extra day's worth of searches. That's an acceptable trade-off against writing to SQLite on every search in an otherwise read-only path. It's guarded by a lock because answers run in worker threads.
</details>

**11. What replaced the cooldown, and why is ordering guaranteed?**
<details><summary>Answer</summary>

A per-chat `asyncio.Lock`. `asyncio.Lock` is fair: waiters acquire it in FIFO order and a newcomer can't jump ahead. Each turn is recorded before the lock is released, so the next queued question sees the previous exchange in its history. A counter caps the waiting questions at 3.
</details>

**12. What bug did the queue introduce for plain follow-ups, and how was it fixed?**
<details><summary>Answer</summary>

The follow-up's story was picked when the message arrived, before the answer ahead of it had been recorded. So it could attach to an older story, or get the "use Reply" hint. Now, when the chat is busy, the lookup is deferred until the question gets the lock. It then sees the exchange that was just recorded.
</details>

**13. A user asks "what happened next?" and the search finds nothing relevant. What do they see, and why?**
<details><summary>Answer</summary>

The answer from the articles, plus "🌐 Searched the web, but found nothing relevant." The search was explicitly requested (flag trigger), so silence would hide that the bot tried. For the general trigger, an uncited stage-2 answer is already fine, so no note is added.
</details>

**14. What's the worst-case latency of an answer, and how is it bounded?**
<details><summary>Answer</summary>

About 2 minutes: stage 1 just under 30 s, plus the 10 s search timeout, plus stage 2's 60 s budget, plus up to one request timeout of overshoot. It's bounded by the per-call budgets and by skipping stage 2 when stage 1 already took more than 30 s. Typical is 1 s without a search and 3–4 s with one. Gemini 503 retries are what stretch it.
</details>

**15. What would you change to make this production-grade for many users?**
<details><summary>Answer</summary>

- per-user fair-use caps and a global quota reserve for digests;
- a paid tier or a second provider with enough capacity;
- caps stored persistently;
- an eval of answer faithfulness per source (does the web stage actually help?);
- monitoring of quota and of fallbacks;
- possibly native tool calling, to allow a second, refined search.
</details>
