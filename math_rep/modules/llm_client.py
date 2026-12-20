"""
Thin wrapper around LM Studio's local OpenAI-compatible server.

LM Studio (Developer tab -> "Start Server") exposes:
    POST http://localhost:1234/v1/chat/completions
which is schema-identical to OpenAI's chat completions endpoint, so we
reuse the official `openai` python SDK and just repoint base_url.
"""
import base64
import json
import re
import os
import socket
from typing import Any
from urllib.parse import urlparse

from openai import APIConnectionError, BadRequestError, OpenAI, UnprocessableEntityError

from math_rep.config import settings
from math_rep.modules.app_logging import logger
from math_rep.modules.llm_thinking import GENERIC_JSON_SCHEMA, Collected, collect_stream, recover_json

# The connection check runs from the sidebar on page load, and everything
# drawn after the sidebar (i.e. the whole main panel) waits on it -- so it
# has to fail FAST when LM Studio isn't running. Two things made it slow:
#   * the OpenAI SDK's defaults (max_retries=2 with exponential backoff, and
#     a much longer connect timeout) are right for a real completion request
#     but wrong for a "is anything listening?" ping, and
#   * some OSes (Windows, notably) take ~2 s to report a refused localhost
#     connection, per address -- so a plain HTTP attempt could burn several
#     seconds per try before the SDK even started backing off.
# So the ping first does a raw TCP connect with a short, hard timeout (a
# closed port fails within this window no matter how slowly the OS would
# have reported the refusal), and only then makes the HTTP call, on a
# separate no-retry client. Chat/extraction calls keep using the normal
# client below, with its normal generous timeouts and retries.
_TCP_PROBE_TIMEOUT_S = 0.5
# A flat float (not an httpx.Timeout) -- OpenAI's own client accepts either, but its `timeout`
# parameter's type hint expects openai's own internally-vendored Timeout type, not httpx's directly;
# a plain float sidesteps that mismatch entirely and is all a bare status probe needs anyway.
_HTTP_PROBE_TIMEOUT_S = 5.0


def _server_reachable(base_url: str, timeout: float = _TCP_PROBE_TIMEOUT_S) -> bool:
    """True if something accepts a TCP connection at base_url's host:port
    within `timeout` seconds (per resolved address)."""
    parsed = urlparse(base_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


# Model-name fragments that mark an embedding model (as opposed to a chat model) among what LM Studio has loaded.
_EMBEDDING_HINTS = ("embed", "nomic", "bge-", "gte-", "e5-", "minilm", "mxbai", "arctic-embed")


def pick_embedding_model(loaded: list[str], configured: str | None = None) -> str | None:
    """The embedding model to use among the loaded models: the one named by LM_EMBEDDING_MODEL (or `configured`) if it is
    loaded, else the first loaded model whose name looks like an embedding model, else None (semantic search is then
    skipped and only the lexical and structural parts run). A configured name that is NOT loaded is not silently
    swapped for another model: the person asked for a specific one."""
    want = os.getenv("LM_EMBEDDING_MODEL", "").strip() if configured is None else configured.strip()
    if want:
        return want if want in loaded else None
    return next((m for m in loaded if any(h in m.lower() for h in _EMBEDDING_HINTS)), None)


class LLMText(str):
    """The model's reply, as an ordinary string that also carries how the call went (`.meta`: model, finish_reason, token counts, whether the model
    put text in a separate reasoning field). Everything that treats the reply as a str keeps working; the extraction path reads `.meta` so that a failure
    can say WHY the reply was unusable (the token budget ran out while the model was still thinking, the server cut it off, ...)."""
    meta: dict

    def __new__(cls, text: str, meta: dict | None = None):
        obj = super().__new__(cls, text)
        obj.meta = dict(meta or {})
        return obj


def _call_meta(resp, requested_model: str, content: str | None) -> dict:
    """What the server said about a completion, tolerant of servers that omit any of it."""
    choice = resp.choices[0] if getattr(resp, "choices", None) else None
    msg = getattr(choice, "message", None)
    usage = getattr(resp, "usage", None)
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
    return {
        "model": getattr(resp, "model", None) or requested_model,
        "finish_reason": getattr(choice, "finish_reason", None),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "max_tokens": settings.max_tokens,
        "reasoning_chars": len(reasoning) if isinstance(reasoning, str) else 0,
        "content_chars": len(content or ""),
    }


class LMStudioClient:
    def __init__(self):
        self._client = OpenAI(
            base_url=settings.lm_studio_base_url,
            api_key=settings.lm_studio_api_key,
        )
        # Separate client for status pings only -- see the note above.
        self._probe = OpenAI(
            base_url=settings.lm_studio_base_url,
            api_key=settings.lm_studio_api_key,
            max_retries=0,
            timeout=_HTTP_PROBE_TIMEOUT_S,
        )

    def _unreachable_message(self) -> str:
        return (
            "Could not reach LM Studio at "
            f"{settings.lm_studio_base_url}. Open LM Studio, load a model, "
            "and click 'Start Server' on the Developer tab."
        )

    def is_available(self) -> tuple[bool, str]:
        """Ping the server so the UI can show a clear connection status."""
        if not _server_reachable(settings.lm_studio_base_url):
            return False, self._unreachable_message()
        try:
            self._probe.models.list()
            return True, "Connected to LM Studio."
        except APIConnectionError:
            return False, self._unreachable_message()
        except Exception as e:  # noqa: BLE001
            return False, f"LM Studio responded with an error: {e}"

    def list_models(self) -> list[str]:
        """Models LM Studio currently has loaded/served -- ground truth for
        what's actually runnable, as opposed to config.py's defaults."""
        if not _server_reachable(settings.lm_studio_base_url):
            return []
        try:
            return sorted(m.id for m in self._probe.models.list().data)
        except Exception:  # noqa: BLE001
            return []

    def embed(self, texts: list[str], model: str, batch_size: int = 32) -> list[list[float]]:
        """Embedding vectors for `texts` from LM Studio's OpenAI-compatible /embeddings endpoint (needs an embedding model
        loaded). Raises on failure: callers treat embeddings as an optional extra and fall back."""
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            resp = self._client.embeddings.create(model=model, input=texts[i:i + batch_size])
            out.extend(list(d.embedding) for d in sorted(resp.data, key=lambda d: d.index))
        return out

    def validate_model(self, model_name: str) -> tuple[bool, str]:
        """Checks model_name against what's actually loaded, distinguishing
        the two genuinely different failure modes that would otherwise both
        just surface as a similar-looking raw API error the moment a chat()
        call is attempted: the server isn't reachable at all, versus the
        server IS reachable but this particular model isn't one of the ones
        it has loaded (e.g. a typo, or a model that was unloaded since
        config.py/an env var was set). Used by paranoid.py's secondary-model
        check before attempting a real (more expensive, more confusing to
        fail) extraction call against it."""
        ok, msg = self.is_available()
        if not ok:
            return False, msg
        loaded = self.list_models()
        if not loaded:
            return False, "Connected to LM Studio, but no models are loaded at all."
        if model_name not in loaded:
            return False, (
                f"'{model_name}' isn't currently loaded in LM Studio. "
                f"Loaded models: {', '.join(loaded)}."
            )
        return True, f"'{model_name}' is loaded and ready."

    def chat(self, system: str, user: str, temperature: float,
              json_mode: bool = False, model: str | None = None) -> str:
        """One chat completion, returned as text that also carries how the call went (`.meta`).

        With `settings.thinking_mode == "auto"` (the default) a "thinking" model that would otherwise return an EMPTY reply is handled by a short ladder, because raising the token
        limit does not help it (it just thinks for longer; some loop): (1) the call asks for no thinking and is streamed, and stopped once the reasoning alone has used
        `settings.reasoning_budget_tokens` with no answer started; (2) if there is still no answer and the caller wants JSON (`json_mode`), the call is repeated under a JSON schema, which
        makes the output start as JSON; (3) a finished JSON object found in the reasoning text is used when the answer field is empty. What was tried is in `.meta["attempts"]`.
        NOTE: LM Studio rejects response_format={"type": "json_object"} with a 400 ("must be 'json_schema' or 'text'"), so the schema form is the only one used, and only on the retry.
        Anything it rejects (the no-thinking hints, the schema) is dropped and the call repeated once without it.
        """
        model_name = model or settings.reasoning_model
        mode = getattr(settings, "thinking_mode", "auto")
        plan: list[tuple[str, bool]] = [("plain", False)]
        if mode == "auto" and json_mode:
            plan.append(("json schema", True))
        attempts: list[dict] = []
        try:
            last: Collected | None = None
            for label, use_schema in plan:
                res = self._one_call(system, user, temperature, model_name, use_schema=use_schema, stream=(mode == "auto"))
                last = res
                text = res.content
                recovered = False
                if not text.strip() and res.reasoning and (use_schema or res.finish_reason == "stop"):
                    found = recover_json(res.reasoning)
                    if found:
                        text, recovered = found, True
                attempts.append({"step": label, "finish_reason": res.finish_reason, "content_chars": len(res.content), "reasoning_chars": len(res.reasoning),
                                 "stopped_early": res.aborted, "recovered_from_reasoning": recovered})
                if text.strip():
                    meta = self._meta_from(res, model_name, attempts)
                    meta["recovered_from_reasoning"] = recovered
                    if recovered:
                        logger.warning("chat(): the answer field was empty; used the JSON found in the reasoning text (%d chars)", len(text))
                    return LLMText(text, meta)
            meta = self._meta_from(last or Collected(), model_name, attempts)
            raise LLMOutputError("The model returned an empty response (no text content) -- "
                                  "try again or check LM Studio's loaded model.", raw_output="",
                                  kind="empty", diagnostics=meta)
        except Exception as e:  # noqa: BLE001
            # Logged HERE, at the one gateway every LLM call in the app
            # goes through, rather than in each of the many try/except
            # blocks scattered across scenarios.py/solver.py/worksheet.py/
            # paranoid.py/followup.py/batch_solver.py that already catch
            # and gracefully recover from this -- recovering gracefully in
            # the UI is good, but it also means a recurring failure would
            # otherwise leave no trace once the page reruns. Re-raised
            # unchanged; this only adds a log line, not new behavior.
            logger.warning("LM Studio chat() call failed (model=%s): %s", model_name, e)
            raise

    # What the server refused once (the no-thinking hints, the JSON schema) is not sent again for the life of this client.
    _hints_rejected = False
    _schema_rejected = False

    def _one_call(self, system: str, user: str, temperature: float, model_name: str, *, use_schema: bool, stream: bool) -> Collected:
        mode = getattr(settings, "thinking_mode", "auto")
        budget = int(getattr(settings, "reasoning_budget_tokens", 0) or 0)
        base: dict[str, Any] = dict(model=model_name, temperature=temperature, max_tokens=settings.max_tokens,
                          messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        optional: dict[str, Any] = {}
        if mode != "leave" and not self._hints_rejected:
            optional["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        if use_schema and not self._schema_rejected:
            optional["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": GENERIC_JSON_SCHEMA}}
        streaming = stream and budget > 0 and not use_schema           # a schema-bound reply is short and starts as JSON: no need to cut it off
        try:
            resp = self._client.chat.completions.create(**base, **optional, **({"stream": True} if streaming else {}))  # type: ignore[call-overload]
        except (BadRequestError, UnprocessableEntityError) as exc:
            if not optional:
                raise
            logger.warning("LM Studio rejected the optional request fields %s (%s); repeating the call without them", sorted(optional), exc)
            self._hints_rejected = self._hints_rejected or "extra_body" in optional
            self._schema_rejected = self._schema_rejected or "response_format" in optional
            resp = self._client.chat.completions.create(**base, **({"stream": True} if streaming else {}))  # type: ignore[call-overload]
        if hasattr(resp, "choices"):                                   # an ordinary (non-streamed) completion
            choice = resp.choices[0] if resp.choices else None
            msg = getattr(choice, "message", None)
            reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
            out = Collected(content=getattr(msg, "content", None) or "", reasoning=reasoning if isinstance(reasoning, str) else "",
                            finish_reason=getattr(choice, "finish_reason", None))
            usage = getattr(resp, "usage", None)
            out.extra = {"model": getattr(resp, "model", None), "prompt_tokens": getattr(usage, "prompt_tokens", None),
                         "completion_tokens": getattr(usage, "completion_tokens", None)}
            return out
        return collect_stream(resp, budget)

    @staticmethod
    def _meta_from(res: Collected, requested_model: str, attempts: list[dict]) -> dict:
        extra = res.extra or {}
        return {
            "model": extra.get("model") or requested_model,
            "finish_reason": res.finish_reason if not res.aborted else "length",
            "prompt_tokens": extra.get("prompt_tokens"),
            "completion_tokens": extra.get("completion_tokens") if extra.get("completion_tokens") is not None else (res.chunks or None),
            "max_tokens": settings.max_tokens,
            "reasoning_chars": len(res.reasoning),
            "content_chars": len(res.content),
            "thinking_mode": getattr(settings, "thinking_mode", "auto"),
            "reasoning_budget_tokens": getattr(settings, "reasoning_budget_tokens", 0),
            "attempts": list(attempts),
        }

    def vision_extract(self, image_bytes: bytes, mime_type: str = "image/png",
                         model: str | None = None) -> str:
        """Ask a multimodal model to transcribe + lightly describe an image's
        problem statement (handles handwritten/photographed word problems)."""
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        resp = self._client.chat.completions.create(
            model=model or settings.vision_model,
            temperature=0.0,
            max_tokens=1024,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You transcribe math/science problem statements from images "
                        "exactly as written, including any diagrams described in words. "
                        "Do not solve the problem. Output plain text only."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Transcribe the problem in this image."},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                        },
                    ],
                },
            ],
        )
        content = resp.choices[0].message.content
        if content is None:
            raise LLMOutputError("The model returned an empty response (no text content) -- "
                                  "try again or check LM Studio's loaded model.")
        return content

    def vision_extract_work(self, image_bytes: bytes, mime_type: str = "image/png",
                              model: str | None = None) -> str:
        """Sibling of vision_extract() above, for a DIFFERENT kind of
        photo: a student's own handwritten scratch work being graded
        (see grading.py / the "Grade my work" panel), not a problem
        statement. Reuses the exact same underlying multimodal API call
        -- a base64 image sent to a vision-capable model -- but with a
        prompt tailored to transcribing WORKED STEPS rather than a
        problem, and critically asking for one line per step: grade_work()
        expects to split the returned text on newlines and check each
        line as its own algebraic step, the same shape it already expects
        from someone typing their work in by hand. Removes the single
        biggest piece of friction in actually using that feature day to
        day -- retyping work that already exists on paper."""
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        resp = self._client.chat.completions.create(
            model=model or settings.vision_model,
            temperature=0.0,
            max_tokens=1024,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You transcribe a student's own handwritten (or typed-then-photographed) "
                        "worked math steps from an image, exactly as written, one step per line. "
                        "Preserve the original line breaks/step boundaries as best you can infer "
                        "them -- if a single logical step spans multiple handwritten lines, join "
                        "it into one output line. Do not solve, correct, grade, or complete the "
                        "work -- transcribe only what is actually written, including any mistakes. "
                        "Output plain text only, no commentary, no markdown formatting."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Transcribe the handwritten work in this image, "
                                                   "one step per line."},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                        },
                    ],
                },
            ],
        )
        content = resp.choices[0].message.content
        if content is None:
            raise LLMOutputError("The model returned an empty response (no text content) -- "
                                  "try again or check LM Studio's loaded model.")
        return content


class LLMOutputError(Exception):
    """Raised when the model's response couldn't be parsed as expected.
    Carries the raw output so the UI can show it for debugging instead of
    just crashing with a bare traceback."""
    def __init__(self, message: str, raw_output: str = "", *, kind: str = "unknown", diagnostics: dict | None = None):
        super().__init__(message)
        self.raw_output = raw_output
        # what KIND of failure (empty | no_json | truncated | unclosed_thinking | bad_json | schema | unknown) and the facts around it
        # (finish_reason, token counts, the fields that failed validation, ...); modules/llm_diagnosis.py turns these into an explanation
        self.kind = kind
        self.diagnostics = dict(diagnostics or {})


_THINK_BLOCK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.S | re.I)
_THINK_OPEN = re.compile(r"<think(?:ing)?>", re.I)


def extract_json(raw: str) -> dict | list:
    """Best-effort JSON extraction for models that wrap JSON in prose/fences.
    Handles both object ({...}) and array ([...]) roots, since different
    call sites in this app expect different shapes (extraction wants an
    object, scenarios/narration want an array).

    A reasoning model's <think>...</think> block is removed first: it often contains braces of its own (a sketch of the answer, a formula), which would
    otherwise be mistaken for the JSON. A <think> that is never closed means the model ran out of room while still thinking: reported as such."""
    text = _THINK_BLOCK.sub("", raw).strip()
    if _THINK_OPEN.search(text):
        logger.warning("extract_json(): the model's reply ends inside an unclosed <think> block (%d chars)", len(raw))
        raise LLMOutputError("The model was still thinking when its reply ended (a <think> block was never closed), so it never got to the JSON answer.",
                              raw_output=raw, kind="unclosed_thinking")
    if text.startswith("```"):
        text = text.lstrip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.rstrip("`")
    text = text.strip()

    first_curly = text.find("{")
    first_square = text.find("[")
    candidates = [i for i in (first_curly, first_square) if i != -1]
    if not candidates:
        logger.warning("extract_json(): model returned no JSON at all (%d chars of raw output)", len(raw))
        raise LLMOutputError(
            "The model didn't return any JSON -- it may have replied with a "
            "clarifying question or plain prose instead of the structured "
            "format the app requires.",
            raw_output=raw, kind="no_json",
        )
    start = min(candidates)
    closing = "}" if text[start] == "{" else "]"
    end = text.rfind(closing)
    if end == -1 or end < start:
        logger.warning("extract_json(): model's JSON output looks truncated (%d chars of raw output)", len(raw))
        raise LLMOutputError("The model's JSON output looks truncated (no closing bracket found).",
                              raw_output=raw, kind="truncated")
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        logger.warning("extract_json(): JSON decode failed: %s", e)
        raise LLMOutputError(f"The model's JSON didn't parse ({e}).", raw_output=raw, kind="bad_json",
                              diagnostics={"error": str(e), "line": e.lineno, "column": e.colno}) from e
