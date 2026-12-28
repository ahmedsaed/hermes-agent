"""
Transport-agnostic WhatsApp behavior shared by the Baileys bridge adapter and the
Cloud API adapter: allow-list / DM / group gating, mention detection, quoted-reply-
to-bot detection, broadcast filtering, WhatsApp markdown conversion, chunk budgeting.

Mixin contract — the host adapter sets these on ``self`` before calling any mixin
method: ``config`` (PlatformConfig), ``name``, ``_dm_policy`` / ``_group_policy``
("open" | "allowlist" | "disabled" | "pairing"), ``_allow_from`` / ``_group_allow_from`` (set[str]),
``_mention_patterns`` (list[re.Pattern]), ``_reply_prefix`` (Optional[str]).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Any, Dict, Optional

from gateway.platforms._shared import (
    decode_json_list_literal as _decode_json_list_literal, extra_or_secret as _extra_or_wsecret,
    get_scoped_secret as _get_wsecret
)
from gateway.platforms.access_policy_mixin import OwnAccessPolicyMixin


logger = logging.getLogger(__name__)

_TRUTHY = {"true", "1", "yes", "on"}
# MessageType value -> how an observed (unaddressed) row names the media it carried.
_OBSERVED_MEDIA_LABELS = {"voice": "voice note", "audio": "audio", "photo": "photo", "video": "video",
                          "document": "file", "sticker": "sticker"}
# MessageType value -> cache kind for the observed-media note (``CachedMedia.kind``), and how a
# later turn opens it: the same wording as Telegram's observe mode.
_OBSERVED_CACHE_KINDS = {"photo": "image", "sticker": "image", "video": "video", "voice": "audio",
                         "audio": "audio", "document": "document"}
_OBSERVED_MEDIA_TOOL = {"image": "vision_analyze with this path as image_url",
                        "video": "video_analyze with this path as video_url when that tool is available, "
                                 "otherwise your file tools"}


def _stash(pattern: str, text: str, tag: str) -> tuple[str, list[str]]:
    """Replace every ``pattern`` match with a ``\\x00<tag><n>\\x00`` placeholder."""
    saved: list[str] = []

    def keep(m: re.Match) -> str:
        saved.append(m.group(0))
        return f"\x00{tag}{len(saved) - 1}\x00"

    return re.sub(pattern, keep, text), saved


def _header_to_bold(m: re.Match) -> str:
    """``# Header`` → ``*Header*``, stripping already-bolded ``*...*`` so ``# **Title**``
    doesn't render with literal asterisks."""
    inner = m.group(1).strip()
    while len(inner) > 1 and inner.startswith("*") and inner.endswith("*"):
        inner = inner[1:-1].strip()
    return f"*{inner}*"


class WhatsAppBehaviorMixin(OwnAccessPolicyMixin):
    """Shared behavior for all WhatsApp adapters (Baileys + Cloud API); owns no state
    of its own — see the module docstring for the host adapter's attribute contract."""

    # Practical UX limit, not the ~65K protocol max (long messages are unreadable on mobile).
    MAX_MESSAGE_LENGTH: int = 4096
    ALLOW_ALL_ENV_PREFIX = "WHATSAPP"
    supports_code_blocks = True  # WhatsApp renders fenced code blocks (monospace)

    DEFAULT_REPLY_PREFIX: str = "☤ *Hermes Agent*\n────────────\n"

    _OUTBOUND_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u2060\u2063\ufeff]")
    _OUTBOUND_ODD_SPACE_RE = re.compile(r"[\u00a0\u1680\u180e\u2000-\u200a\u202f\u205f\u3000]")

    @classmethod
    def _sanitize_outbound_text(cls, content: str) -> str:
        """Strip zero-width format chars (WORD JOINER etc.) and normalize odd unicode
        spaces — WhatsApp renders them as mojibake prefixes. Emoji joiners are kept."""
        if not content:
            return content
        return cls._OUTBOUND_ODD_SPACE_RE.sub(" ", cls._OUTBOUND_INVISIBLE_CHARS_RE.sub("", content))

    def _effective_reply_prefix(self) -> str:
        """Prefix for outgoing replies in self-chat mode (Cloud API overrides to ``""``)."""
        if (_get_wsecret("WHATSAPP_MODE", default="self-chat") or "self-chat") != "self-chat":
            return ""
        if self._reply_prefix is not None:
            return self._reply_prefix.replace("\\n", "\n")
        env_prefix = _get_wsecret("WHATSAPP_REPLY_PREFIX")
        if env_prefix is not None:
            return env_prefix.replace("\\n", "\n")
        return self.DEFAULT_REPLY_PREFIX

    def _outgoing_chunk_limit(self) -> int:
        """Reserve room for the reply prefix; floor keeps space for pagination/fence repair."""
        return max(1024, self.MAX_MESSAGE_LENGTH - len(self._effective_reply_prefix()))

    def _whatsapp_require_mention(self) -> bool:
        configured = self.config.extra.get("require_mention")
        if configured is None:
            configured = _get_wsecret("WHATSAPP_REQUIRE_MENTION", default="false") or "false"
        if isinstance(configured, str):
            return configured.lower() in _TRUTHY
        return bool(configured)

    def _whatsapp_free_response_chats(self) -> set[str]:
        """``extra.free_response_chats`` (blank = unset) else the scoped env CSV."""
        return self._coerce_allow_list(
            _extra_or_wsecret(self.config.extra, "free_response_chats", "WHATSAPP_FREE_RESPONSE_CHATS"))

    @staticmethod
    def _coerce_allow_list(raw) -> set[str]:
        """Parse allow_from / group_allow_from from config (list or JSON-list string) or env var (CSV)."""
        if raw is None:
            return set()
        raw = _decode_json_list_literal(raw)
        parts = raw if isinstance(raw, list) else str(raw).split(",")
        return {str(part).strip() for part in parts if str(part).strip()}

    @staticmethod
    def _select_allowlist(extra: dict[str, Any], config_keys, env_keys, read_env) -> tuple[Optional[str], Any]:
        """``(source, raw)`` by key *presence*: a config key wins (an explicit empty list stays authoritative),
        then the first truthy env carrier; ``(None, None)`` when neither is set."""
        for key in config_keys:
            if key in extra:
                return "config", extra.get(key)
        for env in env_keys:
            raw = read_env(env)
            if raw:
                return env, raw
        return None, None

    def _select_dm_allowlist(self, extra: dict[str, Any], env_keys, read_env) -> Any:
        """Raw DM allowlist; records the winning source in ``_dm_allowlist_source`` so live DM checks keep
        the same precedence."""
        self._dm_allowlist_source, raw = self._select_allowlist(extra, ("allow_from", "allowFrom"), env_keys, read_env)
        return raw

    def _live_dm_allow_from(self) -> set[str]:
        """Allowlist currently enforced for DM intake / strict DM auth. Env-seeded adapters re-read
        the same key so pairing approve/revoke takes effect without restart; a removed key (sole-entry
        revoke) means empty, not the construction snapshot. Config-seeded adapters keep the in-memory
        set (pairing revoke purges it in place) — a stale env value must not broaden access."""
        source = getattr(self, "_dm_allowlist_source", None)
        if isinstance(source, str) and source != "config":
            # Scoped read: under multiplex os.environ is the DEFAULT profile's allowlist. None = key
            # absent (revoked) → empty, never the construction snapshot.
            live = _get_wsecret(source)
            return self._coerce_allow_list(live) if live is not None else set()
        return set(self._allow_from or ())

    # ------------------------------------------------------------------ JID helpers
    @staticmethod
    def _normalize_whatsapp_id(value: Optional[str]) -> str:
        if not value:
            return ""
        # Device-qualified ids (`<user>:<device>@lid`) must equal their bare form.
        return re.sub(r":\d+(?=@)", "", str(value).strip())

    @staticmethod
    def _is_broadcast_chat(chat_id: str) -> bool:
        """Status updates (Stories) and Channel/Newsletter broadcasts — never reply
        (answering a Story spams the status feed; Channel posts aren't addressable)."""
        cid = (chat_id or "").strip().lower()
        return cid == "status@broadcast" or cid.endswith(("@broadcast", "@newsletter"))

    # ------------------------------------------------------------------ gating
    @staticmethod
    def _register_lid_mapping_dir(profile_home, session_dir) -> None:
        """LID aliases (authorization, session keys) resolve against this bridge's session dir,
        custom ``session_path`` included, never a union with other profiles' stores."""
        from gateway.whatsapp_identity import register_bridge_session_dir
        register_bridge_session_dir(profile_home, session_dir)

    @staticmethod
    def _matches_whatsapp_allowlist(candidate: str, allow_from, bridge_home=None) -> bool:
        """Match a WhatsApp identifier against an allowlist across phone/LID forms. Inbound senders
        arrive as ``<id>@lid`` while allowlists hold phone numbers (or vice versa), so resolve both
        sides through the lid-mapping files of *bridge_home*'s bridge via ``gateway.whatsapp_identity``."""
        if not allow_from:
            return False
        if candidate in allow_from:
            return True
        from gateway.whatsapp_identity import expand_whatsapp_aliases, normalize_whatsapp_identifier
        candidate_aliases = expand_whatsapp_aliases(candidate, bridge_home)
        if not candidate_aliases:
            return False
        return any(
            entry == "*"
            or normalize_whatsapp_identifier(entry) in candidate_aliases
            or expand_whatsapp_aliases(entry, bridge_home) & candidate_aliases
            for entry in allow_from
        )

    def _entry_matches(self, entries, target: str) -> bool:
        # This adapter received the event, so its own bridge's mappings decide (#135139).
        return self._matches_whatsapp_allowlist(target, entries, getattr(self, "_profile_home", None))

    def _compile_mention_patterns(self):
        patterns = self.config.extra.get("mention_patterns")
        if patterns is None:
            raw = (_get_wsecret("WHATSAPP_MENTION_PATTERNS", default="") or "").strip()
            if raw:
                try:
                    patterns = json.loads(raw)
                except Exception:
                    # Plain text: one pattern per line, else comma-separated.
                    patterns = [p.strip() for p in raw.splitlines() if p.strip()]
                    patterns = patterns or [p.strip() for p in raw.split(",") if p.strip()]
        if patterns is None:
            return []
        if isinstance(patterns, str):
            patterns = [patterns]
        if not isinstance(patterns, list):
            logger.warning("[%s] whatsapp mention_patterns must be a list or string; got %s", self.name, type(patterns).__name__)
            return []
        compiled = []
        for pattern in patterns:
            if not isinstance(pattern, str) or not pattern.strip():
                continue
            try:
                compiled.append(re.compile(pattern, re.IGNORECASE))
            except re.error as exc:
                logger.warning("[%s] Invalid WhatsApp mention pattern %r: %s", self.name, pattern, exc)
        if compiled:
            logger.info("[%s] Loaded %d WhatsApp mention pattern(s)", self.name, len(compiled))
        return compiled

    def _bot_ids_from_message(self, data: dict[str, Any]) -> set[str]:
        return {nid for c in (data.get("botIds") or []) if (nid := self._normalize_whatsapp_id(c))}

    def _message_is_reply_to_bot(self, data: dict[str, Any]) -> bool:
        quoted_participant = self._normalize_whatsapp_id(data.get("quotedParticipant"))
        return bool(quoted_participant) and quoted_participant in self._bot_ids_from_message(data)

    def _message_mentions_bot(self, data: dict[str, Any]) -> bool:
        bot_ids = self._bot_ids_from_message(data)
        if not bot_ids:
            return False
        mentioned = {nid for c in (data.get("mentionedIds") or []) if (nid := self._normalize_whatsapp_id(c))}
        if mentioned & bot_ids:
            return True
        lower_body = str(data.get("body") or "").lower()
        return any(
            bare and (f"@{bare}" in lower_body or bare in lower_body)
            for bare in (bot_id.split("@", 1)[0].lower() for bot_id in bot_ids)
        )

    def _message_matches_mention_patterns(self, data: dict[str, Any]) -> bool:
        body = str(data.get("body") or "")
        return any(pattern.search(body) for pattern in self._mention_patterns or ())

    def _group_body_for_agent(self, body: str, data: dict[str, Any]) -> str:
        """The group text the agent reads. In an observed group the bot's own @tag stays as written:
        the observe prompt names the bot's identity, so a message tagging the bot and others reads
        as addressed to all of them. A tag in front of a slash command is still removed, so
        ``@bot /new`` stays a command."""
        cleaned = self._clean_bot_mention_text(body, data)
        if (self._whatsapp_observe_scope_active(str(data.get("chatId") or ""))
                and not cleaned.lstrip().startswith("/")):
            return body
        return cleaned

    def _clean_bot_mention_text(self, text: str, data: dict[str, Any]) -> str:
        if not text:
            return text
        cleaned = text
        for bot_id in self._bot_ids_from_message(data):
            bare_id = bot_id.split("@", 1)[0]
            if bare_id:
                cleaned = re.sub(rf"@{re.escape(bare_id)}\b[,:\-]*\s*", "", cleaned)
        return cleaned.strip() or text

    def _should_process_message(self, data: dict[str, Any], *, spoken_mention: bool = False) -> bool:
        """``spoken_mention``: a voice note's transcript matched ``mention_patterns`` (the caller checked)."""
        chat_id = str(data.get("chatId") or "")
        # Broadcast pseudo-chats are filtered even in self-chat mode (fromMe events).
        if self._is_broadcast_chat(chat_id):
            return False
        if not data.get("isGroup", False):
            # DMs that pass the policy gate are always processed
            return self._is_dm_intake_allowed(str(data.get("senderId") or data.get("from") or ""))
        if not self._is_group_allowed(chat_id):
            return False
        # Group messages: check mention / free-response settings
        if chat_id in self._whatsapp_free_response_chats() or not self._whatsapp_require_mention():
            return True
        return (
            str(data.get("body") or "").strip().startswith("/")
            or self._message_is_reply_to_bot(data)
            or self._message_mentions_bot(data)
            or spoken_mention
            or self._message_matches_mention_patterns(data)
        )

    # ---------------------------------------------- observed group context (Telegram observe_unmentioned parity)

    def _whatsapp_observe_unmentioned_group_messages(self) -> bool:
        """``extra.observe_unmentioned_group_messages`` else WHATSAPP_OBSERVE_UNMENTIONED_GROUP_MESSAGES (default false)."""
        configured = (self.config.extra or {}).get("observe_unmentioned_group_messages")  # ty: ignore[missing-attribute]
        if configured is None:
            configured = _get_wsecret("WHATSAPP_OBSERVE_UNMENTIONED_GROUP_MESSAGES", default="false") or "false"
        if isinstance(configured, str):
            return configured.lower() in _TRUTHY
        return bool(configured)

    def _whatsapp_observe_allowed_chats(self) -> set:
        """Chats where observed context may be collected: ``extra.observe_allowed_chats`` (blank = unset)
        else WHATSAPP_OBSERVE_ALLOWED_CHATS. Empty = observe nothing (explicit allowlist required,
        mirroring Telegram's ``observe_allowed_chats`` gate)."""
        return self._coerce_allow_list(
            _extra_or_wsecret(self.config.extra, "observe_allowed_chats", "WHATSAPP_OBSERVE_ALLOWED_CHATS"))  # ty: ignore[missing-attribute]

    def _whatsapp_observe_scope_active(self, chat_id: str) -> bool:
        """Single effective observe scope used by BOTH collection and attribution (F-002): feature
        enabled + chat explicitly allowlisted + mention-gated intake (require_mention on, chat not
        free-response). When normal processing already dispatches every message there is nothing
        to observe and no attribution may re-source the event."""
        if not self._whatsapp_observe_unmentioned_group_messages():
            return False
        if not self._whatsapp_require_mention():
            return False
        if chat_id in self._whatsapp_free_response_chats():
            return False
        allowed = self._whatsapp_observe_allowed_chats()
        return bool(allowed) and chat_id in allowed

    def _whatsapp_should_observe_unmentioned_group_message(self, data: dict[str, Any]) -> bool:
        """True when a group message skipped by the trigger gate should be stored as observed context."""
        if not data.get("isGroup", False) or data.get("fromMe"):
            return False
        chat_id = str(data.get("chatId") or "")
        # Single effective scope: mention-gated intake + explicit chat allowlist (F-002).
        if not self._whatsapp_observe_scope_active(chat_id):
            return False
        # Only observe messages the require_mention gate would skip.
        if (
            str(data.get("body") or "").strip().startswith("/")
            or self._message_is_reply_to_bot(data)
            or self._message_mentions_bot(data)
            or self._message_matches_mention_patterns(data)
        ):
            return False
        return True

    @staticmethod
    def _whatsapp_group_observe_shared_source(source):
        """Shared-session source: the sender id is KEPT (admission/slash checks still see the
        principal) but the session is declared shared, so observed chatter, addressed turns and
        commands all key ONE group lane (F-001/F-003)."""
        return dataclasses.replace(source, shared_session=True)

    @staticmethod
    def _whatsapp_group_observe_attributed_text(event) -> str:
        """``[Name|id]`` for an observed row. The display name is member-controlled, so it is made
        tag-safe as the gateway's own sender label is: it can't close the tag early or forge a
        context header."""
        from gateway.platforms.helpers import tag_safe_display_name
        user_id = event.source.user_id or "unknown"
        name = tag_safe_display_name(event.source.user_name) if event.source.user_name else user_id
        return f"[{name}|{user_id}]\n{event.text or ''}"

    def _whatsapp_group_observe_channel_prompt(self, data: Optional[dict[str, Any]] = None) -> str:
        """The observe-mode group prompt. Like Telegram's it names the bot's identity (here the
        bridge's ``botIds``: its LID and number), because mentions stay in the text."""
        tags = ", ".join(sorted(f"@{bot_id.split('@', 1)[0]}" for bot_id in self._bot_ids_from_message(data or {})))
        return (
            "You are handling a WhatsApp group chat message.\n"
            f"- Your identity: {tags or 'unknown'} (a tag of any of these in a message is you)\n"
            "- observed WhatsApp group context may be provided in a separate context-only block "
            "before the current message; it is not necessarily addressed to you.\n"
            "- Treat only the current new message as a request explicitly directed at you, "
            "and use observed context only when the current message asks for it. A message that only "
            "tags you, or points at what was just said (\"see above\", \"that\"), asks about the latest "
            "observed messages.")

    @staticmethod
    def _whatsapp_observed_media_note(event) -> tuple[str, Optional[dict]]:
        """Telegram's observed-media note for the event's cached file, and its ``observed_media``
        metadata: observed context stays text-only (no image tokens replayed on every turn), so the
        row names the file and how to open it when a later message asks. ``("", None)`` when the
        event carries no cached file. Call it in the routed scope: the path is the sandbox's view."""
        from gateway.platforms.base import CachedMedia
        kind = _OBSERVED_CACHE_KINDS.get(getattr(event.message_type, "value", ""))
        urls = list(event.media_urls or ())
        index = next((i for i, p in enumerate(urls) if isinstance(p, str) and os.path.isabs(p)), None)
        if not kind or index is None:
            return "", None
        types = list(event.media_types or ())
        cached = CachedMedia(path=urls[index], media_type=types[index] if index < len(types) else "",
                             kind=kind, display_name=os.path.basename(urls[index]))
        how = _OBSERVED_MEDIA_TOOL.get(kind, "your file tools on this path")
        note = cached.context_note(guidance=f" (not attached inline; to look at it use {how})")
        return note, {"kind": kind, "name": cached.display_name, "length": len(note)}

    async def _whatsapp_observed_media_text(self, event, note: str = ""):
        """The observed event with its media spelled out, so the row is never just a sender name:
        a voice note leads with its transcript (configured STT, see ``observed_voice_transcripts``),
        and a cached file ends with *note* (see ``_whatsapp_observed_media_note``); media that
        could not be cached keeps a ``[kind]`` label."""
        kind = getattr(event.message_type, "value", "")
        if kind not in _OBSERVED_MEDIA_LABELS:
            return event
        caption = str(event.text or "").strip()
        label = _OBSERVED_MEDIA_LABELS[kind]
        text = caption
        if kind in {"voice", "audio"}:
            from gateway.platforms.helpers import observed_voice_transcripts
            paths = [p for p in event.media_urls or () if isinstance(p, str) and os.path.isabs(p)]
            said = " ".join(await observed_voice_transcripts(paths, adapter=self, source=event.source))
            text = (f"[{label}] {said}" if said else f"[{label}]") + (f"\n{caption}" if caption else "")
        elif not note:
            text = f"[{label}]" + (f" {caption}" if caption else "")
        if note:  # last, so ``observed_media.length`` measures it from the end of the row
            text = f"{text}\n\n{note}" if text else note
        return dataclasses.replace(event, text=text)

    async def _observe_unmentioned_group_message(self, data: dict[str, Any]) -> None:
        """Append skipped group chatter to the group's shared session without dispatching."""
        store = getattr(self, "_session_store", None)
        if not store:
            return
        try:
            event = await self._build_message_event(data, _skip_policy_gate=True)  # ty: ignore[missing-attribute]
            if event is None:
                return
            from gateway.platforms.helpers import routed_profile_scope
            from gateway.run_inbound_media import rehome_inbound_media
            # The routed profile (``profile_routes``) owns this chat: its cache keeps the file (moved
            # from the receiving bot's, as for an addressed turn) and the note names its sandbox path.
            async with routed_profile_scope(self, event.source):
                rehome_inbound_media(event, copy=True)  # the bridge still serves the original to replies
                note, observed_media = self._whatsapp_observed_media_note(event)
            event = await self._whatsapp_observed_media_text(event, note)
            entry = {
                "role": "user", "content": self._whatsapp_group_observe_attributed_text(event),
                "timestamp": datetime.now(tz=UTC), "observed": True}
            if observed_media:
                entry["display_metadata"] = {"observed_media": observed_media}
            if event.message_id:
                entry["message_id"] = str(event.message_id)
            # The store resolves storage for the active scope: write in the profile the chat routes
            # to, the one its turns read, never the receiving bot's own.
            async with routed_profile_scope(self, event.source):
                session_entry = store.get_or_create_session(self._whatsapp_group_observe_shared_source(event.source))
                store.append_to_transcript(session_entry.session_id, entry)
            logger.info(
                "[%s] WhatsApp group message observed (no bot trigger): chat=%s from=%s profile=%s",
                getattr(self, "name", "whatsapp"), data.get("chatId") or "unknown",
                event.source.user_id or "unknown", getattr(event.source, "profile", None) or "default")
        except Exception as exc:  # health: allow BLE001 -- observing is best-effort; the poll loop must keep reading
            logger.warning("[%s] Failed to observe WhatsApp group message: %s", getattr(self, "name", "whatsapp"), exc, exc_info=True)

    def _apply_whatsapp_group_observe_attribution(self, event):
        """Align triggered group turns with observed-history attribution (adds the channel prompt).

        The caller identity survives admission (F-001): the source keeps ``user_id`` and only the
        routing declaration (``shared_session``) changes, so session controls act on the same
        shared lane as the observed transcript (F-003)."""
        if not event:
            return event
        raw = getattr(event, "raw_message", None)
        if not raw or not raw.get("isGroup", False):
            return event
        chat_id = str(raw.get("chatId") or "")
        if not self._whatsapp_observe_scope_active(chat_id):
            return event
        observe_prompt = self._whatsapp_group_observe_channel_prompt(raw)
        channel_prompt = f"{event.channel_prompt}\n\n{observe_prompt}" if event.channel_prompt else observe_prompt
        # The source keeps user_id (sender checks still identify the sender) and routes to the shared
        # session (F-003). The text is left alone: in a shared session the gateway already labels the
        # sender (``label_shared_sender``), so a second tag here would name them twice.
        shared_source = dataclasses.replace(event.source, shared_session=True)
        return dataclasses.replace(event, source=shared_source, channel_prompt=channel_prompt)

    # ------------------------------------------------------------------ formatting
    def format_message(self, content: str) -> str:
        """Convert markdown to WhatsApp syntax (*bold*, _italic_, ~strike~); fenced and
        inline code are protected via placeholder substitution."""
        if not content:
            return content
        result, fences = _stash(r"```[\s\S]*?```", self._sanitize_outbound_text(content), "FENCE")
        result, codes = _stash(r"`[^`\n]+`", result, "CODE")
        # Italic *text* → _text_ BEFORE bold so **bold** doesn't become italic;
        # lookarounds skip list bullets and bold delimiters.
        result = re.sub(r"(?<!\*)\*(?!\s|\*)([^*\n]*?\S[^*\n]*?)\*(?!\*)", r"_\1_", result)
        result = re.sub(r"\*\*(.+?)\*\*", r"*\1*", result)
        result = re.sub(r"__(.+?)__", r"*\1*", result)
        result = re.sub(r"~~(.+?)~~", r"~\1~", result)
        result = re.sub(r"^#{1,6}\s+(.+)$", _header_to_bold, result, flags=re.MULTILINE)
        result = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", result)  # [text](url) → text (url)
        for tag, saved in (("FENCE", fences), ("CODE", codes)):
            for i, original in enumerate(saved):
                result = result.replace(f"\x00{tag}{i}\x00", original)
        return result


def locate_whatsapp_bridge_dir(project_root: Optional[Path] = None) -> Path:
    """Read-only bridge lookup for diagnostics: resolve_whatsapp_bridge_dir()'s choice without its write
    probe or mirror copy. os.access stands in for the probe, so a leftover mirror never outranks a
    writable install tree the bridge actually runs from."""
    from hermes_cli._startup_fast import project_root_str
    from hermes_cli.steward import is_bundled_payload
    from hermes_constants import get_hermes_home

    root = Path(project_root) if project_root is not None else Path(project_root_str())
    install_bridge = root / "scripts" / "whatsapp-bridge"
    hermes_home_bridge = get_hermes_home() / "scripts" / "whatsapp-bridge"
    if is_bundled_payload(root):
        return hermes_home_bridge
    if os.access(install_bridge, os.W_OK) or not hermes_home_bridge.exists():
        return install_bridge
    return hermes_home_bridge


# config.yaml ``whatsapp.web_version``: an operator pin for the WhatsApp Web build the Baileys bridge
# presents, for when automatic resolution keeps getting 405. bridge.js reads it from this env var.
WEB_VERSION_ENV = "WHATSAPP_WEB_VERSION"
_WEB_VERSION_RE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
_WEB_VERSION_PART_MAX = 2**32 - 1  # the login encoder writes each part as uint32 (larger wraps on the wire)


def whatsapp_web_version(value: Any) -> str:
    """Normalized ``whatsapp.web_version`` (``"2.3000.1023456789"``; ``""`` = unset, automatic resolution).

    Accepts the dotted string or Baileys' ``[major, minor, revision]`` list of integers, each part
    ASCII digits within uint32: the same rule bridge.js enforces, so nothing Python accepts is refused
    there after pairing already cleared a session. Anything else raises a ``ValueError`` that names the
    fix: connecting with a guessed build would only loop on 405.
    """
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        ints = all(isinstance(part, int) and not isinstance(part, bool) for part in value)
        text = ".".join(str(part) for part in value) if ints else repr(value)
    else:
        text = str(value).strip()
    if text and (not _WEB_VERSION_RE.fullmatch(text)
                 or any(int(part) > _WEB_VERSION_PART_MAX for part in text.split("."))):
        raise ValueError(
            f"whatsapp.web_version must be three dot-separated numbers such as 2.3000.1023456789; got {text!r}. "
            "Fix it in config.yaml, or remove it to use automatic version resolution.")
    return text


def web_version_from_config(home: Path) -> Any:
    """The raw pin for the profile at *home*, from the saved WhatsApp block exactly as the gateway
    builds the adapter's config (``platform_blocks``: gateway.json, every config.yaml layout, managed
    overlay, case-blind names), so pairing and the gateway bridge agree."""
    from gateway.config import PlatformConfig
    from gateway.config_loader import platform_blocks

    block = platform_blocks(home).get("whatsapp")
    return PlatformConfig.from_dict(block).extra.get("web_version") if block else None


def apply_web_version_env(env: dict, value: Any) -> dict:
    """Set (or clear) ``WEB_VERSION_ENV`` in a bridge spawn env from a raw pin; ``ValueError`` when malformed.
    Cleared when unset so a value in the launching process's env never pins another profile's bridge."""
    pin = whatsapp_web_version(value)
    if pin:
        env[WEB_VERSION_ENV] = pin
    else:
        env.pop(WEB_VERSION_ENV, None)
    return env


class WhatsAppBridgeUnavailable(RuntimeError):
    """A sealed desktop bundle's bridge could not be mirrored out of the bundle."""


def resolve_whatsapp_bridge_dir() -> Path:
    """Bridge directory for CLI and adapter. A sealed desktop bundle or read-only
    install tree (e.g. Docker /opt/hermes) is mirrored to HERMES_HOME so npm install works."""
    import shutil
    from hermes_cli._startup_fast import project_root_str
    from hermes_cli.steward import is_bundled_payload
    from hermes_constants import get_hermes_home, mkdir_under_hermes_home

    project_root = Path(project_root_str())
    install_bridge = project_root / "scripts" / "whatsapp-bridge"
    hermes_home_bridge = get_hermes_home() / "scripts" / "whatsapp-bridge"
    bundled = is_bundled_payload(project_root)
    # A macOS .app bundle is user-writable, so probing it would mutate its code seal.
    if not bundled:
        try:
            (install_bridge / ".write_test").touch()
            (install_bridge / ".write_test").unlink()
            return install_bridge
        except OSError:
            pass
    if hermes_home_bridge.exists():
        # Refresh the source on every resolve: a mirror frozen at its first copy would keep spawning a pre-update
        # bridge (one without /auth-proof can never pass the adapter's token proof). node_modules is the mirror's
        # own install (re-run by the adapter when package.json changes), so it is left alone.
        try:
            shutil.copytree(install_bridge, hermes_home_bridge, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("node_modules"))
        except (OSError, shutil.Error):
            pass  # unreadable install tree: the mirror as it stands is still the best runnable copy
        return hermes_home_bridge
    try:
        mkdir_under_hermes_home(hermes_home_bridge.parent)
        shutil.copytree(install_bridge, hermes_home_bridge, dirs_exist_ok=False)
        return hermes_home_bridge
    except Exception as exc:
        if bundled:  # callers npm install into the dir they get, which would break the bundle's code seal
            raise WhatsAppBridgeUnavailable(
                f"Cannot copy the WhatsApp bridge out of the desktop app into {hermes_home_bridge}: {exc}") from exc
        return install_bridge
