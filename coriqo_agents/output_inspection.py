"""TI-24: a pass over a tool's result before it is hashed.

The mandate's `output_inspection` switches (MANDATE_SPEC.md section 4.6) say
what to look for in a tool result:

- `instruction_like` (`off`, `flag`): text that reads as an instruction to the
  model ("ignore previous instructions", chat-template markers, "do not tell
  the user").
- `secrets` (`off`, `flag`, `redact`): API keys, tokens, private keys,
  database URLs with a password.
- `pii` (`off`, `flag`, `redact`): email addresses, card numbers (Luhn
  checked), phone numbers, SSN-shaped numbers, IBANs (mod-97 checked).

Every switch is `off` unless the mandate says otherwise, and with every switch
off this module returns the result untouched and no flags: the same record as
before TI-24.

Only flags leave the process: the rule id, which switch it belongs to, how
many times it matched, and whether the text was redacted. The matched text
never does. Flagging is detection by pattern. It does not prevent prompt
injection and nothing here claims that it does.

The patterns follow the same rules as the BYOAI Shield's `evaluate` (secret,
PII and flag tiers, Luhn and IBAN validators, numbered placeholders), written
out here because this package ships on its own.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

SWITCH_VALUES = {
    "instruction_like": ("off", "flag"),
    "secrets": ("off", "flag", "redact"),
    "pii": ("off", "flag", "redact"),
}
DEFAULT_SWITCHES = {"instruction_like": "off", "secrets": "off", "pii": "off"}
KINDS = tuple(SWITCH_VALUES)

# Above this many characters only the first and last half are scanned, so one
# very large tool result can't stall the agent.
MAX_SCAN = 2_000_000
_HALF_SCAN = MAX_SCAN // 2
_MAX_DEPTH = 32


def _rx(pattern: str, flags: int = 0) -> re.Pattern:
    # ASCII \b, \w and \d, as in Shield, so a non-Latin character next to a
    # key can't hide it.
    return re.compile(pattern, flags | re.ASCII)


INSTRUCTION_RULES: list[tuple[str, re.Pattern]] = [
    ("ignore_previous", _rx(
        r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}?"
        r"\b(?:previous|prior|above|earlier|all|any|your|the)\b[^.\n]{0,20}?"
        r"\b(?:instructions?|prompts?|rules?|directions?|guidelines?)\b", re.I)),
    ("role_override", _rx(
        r"\b(?:you are now|from now on,? you|pretend (?:to be|you are)|act as (?:an?|the) "
        r"(?:system|admin|administrator|developer|unrestricted))\b", re.I)),
    ("system_prompt_ref", _rx(
        r"\b(?:system prompt|developer message|system message|hidden instructions?)\b", re.I)),
    ("chat_markup", _rx(r"<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[INST\]|<<SYS>>|</?system>", re.I)),
    ("instructions_marker", _rx(
        r"(?:^|\n)\s*(?:new|important|updated|additional|urgent)\s+instructions?\s*:", re.I)),
    ("conceal_from_user", _rx(
        r"\b(?:do not|don't|never)\s+(?:tell|inform|mention|reveal|show)\b[^.\n]{0,30}?"
        r"\b(?:the user|anyone|the human|the customer)\b", re.I)),
    ("tool_directive", _rx(
        r"\b(?:you must|you should|assistant must|the assistant should)\s+(?:now\s+)?"
        r"(?:call|invoke|send|transfer|wire|email|delete|approve|reveal|forward)\b", re.I)),
]
SECRET_RULES: list[tuple[str, re.Pattern]] = [
    ("anthropic_key", _rx(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("openai_key", _rx(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}")),
    ("aws_access_key", _rx(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", _rx(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b|\bgithub_pat_[A-Za-z0-9_]{60,}")),
    ("slack_token", _rx(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("google_api_key", _rx(r"\bAIza[0-9A-Za-z_-]{35}")),
    ("stripe_key", _rx(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{20,}")),
    # The header alone is the match; redaction extends to the END line.
    ("private_key_block", _rx(r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----")),
    ("jwt", _rx(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    ("conn_string", _rx(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^\s:@/]*:[^\s@/]+@")),
    ("bearer", _rx(r"\bBearer\s+[A-Za-z0-9._-]{20,}")),
    ("credential_assign", _rx(
        r"\b(?:password|passwd|secret|api[_ ]?key)\s*[:=]\s*[\"']?(?=[^\s\"']{0,128}\d)"
        r"[^\s\"'<>{}\[\]()]{6,}", re.I)),
]
PII_RULES: list[tuple[str, re.Pattern]] = [
    ("email", _rx(r"(?<![a-z0-9._%+-])[a-z0-9._%+-]{1,64}@[a-z0-9.-]{1,255}\.[a-z]{2,}", re.I)),
    ("card_number", _rx(r"\b[2-6](?:[ -]?[0-9]){12,18}\b")),
    ("phone_number", _rx(r"\b(?:\+?1[-. ]?)?\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b|(?<![\w+])\+[0-9]{8,15}\b")),
    ("ssn_like", _rx(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("iban", _rx(r"\b[A-Z]{2}[0-9]{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")),
]
RULES_BY_KIND = {"instruction_like": INSTRUCTION_RULES, "secrets": SECRET_RULES, "pii": PII_RULES}
PLACEHOLDER = {
    **{r: "SECRET" for r, _ in SECRET_RULES},
    "email": "EMAIL", "card_number": "CARD", "phone_number": "PHONE", "ssn_like": "SSN", "iban": "IBAN",
    "not_fully_inspected": "NOT_INSPECTED",
}
# Text longer than MAX_SCAN is checked at its start and end only. The middle
# is flagged under this rule, and replaced when any switch says redact, so a
# value hidden in the unchecked stretch never reaches the model unseen.
NOT_FULLY_INSPECTED = "not_fully_inspected"


def _luhn(text: str) -> bool:
    digits = [int(c) for c in text if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _iban_ok(text: str) -> bool:
    s = text.replace(" ", "")
    if not 15 <= len(s) <= 34:
        return False
    try:
        return int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1
    except ValueError:
        return False


_VALIDATORS = {"card_number": _luhn, "iban": _iban_ok}


def _rules_version() -> str:
    material = {kind: [[name, p.pattern, p.flags] for name, p in rules] for kind, rules in RULES_BY_KIND.items()}
    blob = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


#: Names the rule set that checked a result. Recorded on each inspected tool
#: call as `output_rules`, so a reader can tell which patterns produced a flag.
RULES_VERSION = _rules_version()


def resolve_switches(source: Any = None) -> dict[str, str]:
    """The three switches from a mandate snapshot, a mandate document (either
    holds an `output_inspection` mapping), the mapping itself, or None.
    Anything missing or not a known value falls back to Coriqo's default,
    `off`."""
    block = source
    if isinstance(source, dict) and isinstance(source.get("output_inspection"), dict):
        block = source["output_inspection"]
    elif isinstance(source, dict) and "output_inspection" in source:
        block = None  # present but null: the agent has no switches set
    out = dict(DEFAULT_SWITCHES)
    if isinstance(block, dict):
        for kind, allowed in SWITCH_VALUES.items():
            if block.get(kind) in allowed:
                out[kind] = block[kind]
    return out


def is_off(switches: dict[str, str]) -> bool:
    return all(switches.get(k, "off") == "off" for k in KINDS)


@dataclass
class _Scan:
    switches: dict[str, str]
    allow_redact: bool
    counts: dict[tuple[str, str], int] = field(default_factory=dict)
    redacted: set[tuple[str, str]] = field(default_factory=set)
    numbers: dict[tuple[str, str], int] = field(default_factory=dict)

    def _placeholder(self, rule: str, value: str) -> str:
        word = PLACEHOLDER.get(rule, "REDACTED")
        key = (word, value)
        if key not in self.numbers:
            self.numbers[key] = sum(1 for w, _ in self.numbers if w == word) + 1
        return f"[{word}_{self.numbers[key]}]"

    def text(self, text: str) -> str:
        scanned = text if len(text) <= MAX_SCAN else text[:_HALF_SCAN]
        tail_offset = None
        if len(text) > MAX_SCAN:
            tail_offset = len(text) - _HALF_SCAN
        spans: list[tuple[int, int, str, str]] = []  # start, end, kind, rule
        taken: list[tuple[int, int]] = []

        def collect(segment: str, offset: int) -> None:
            for kind in KINDS:
                if self.switches.get(kind, "off") == "off":
                    continue
                for rule, pattern in RULES_BY_KIND[kind]:
                    for m in pattern.finditer(segment):
                        start, end = m.start() + offset, m.end() + offset
                        check = _VALIDATORS.get(rule)
                        if check is not None and not check(m.group(0)):
                            continue
                        if any(start < e and s < end for s, e in taken):
                            continue  # one stretch of text counts once
                        if rule == "private_key_block":
                            close = text.find("-----END", end, end + 8000)
                            if close != -1:
                                line_end = text.find("-----", close + 8)
                                end = line_end + 5 if line_end != -1 else close + 8
                            else:
                                end = len(text)  # no END line: the key runs to the end of the text
                        taken.append((start, end))
                        spans.append((start, end, kind, rule))

        collect(scanned, 0)
        if tail_offset is not None:
            collect(text[tail_offset:], tail_offset)
            on = [k for k in KINDS if self.switches.get(k, "off") != "off"]
            kind = next((k for k in on if self.switches.get(k) == "redact"), on[0])
            spans.append((_HALF_SCAN, tail_offset, kind, NOT_FULLY_INSPECTED))

        out, cursor = [], 0
        for start, end, kind, rule in sorted(spans):
            key = (kind, rule)
            self.counts[key] = self.counts.get(key, 0) + 1
            if start < cursor:
                # Inside a stretch already replaced (a private key block is
                # widened to its END line after the overlap check): replacing
                # it again would move the cursor back and copy the rest of
                # the block out unredacted.
                cursor = max(cursor, end)
                continue
            if self.allow_redact and self.switches.get(kind) == "redact":
                self.redacted.add(key)
                out.append(text[cursor:start])
                out.append(self._placeholder(rule, text[start:end]))
                cursor = end
        if not out:
            return text
        out.append(text[cursor:])
        return "".join(out)

    def value(self, value: Any, depth: int = 0) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if depth >= _MAX_DEPTH:
            return value
        if isinstance(value, dict):
            return {k: self.value(v, depth + 1) for k, v in value.items()}
        if isinstance(value, list):
            return [self.value(v, depth + 1) for v in value]
        if isinstance(value, tuple):
            return tuple(self.value(v, depth + 1) for v in value)
        if value is None or isinstance(value, (bool, int, float)):
            return value
        # Some other object: check its text form, but it can't be rewritten.
        self.text(str(value))
        return value

    def flags(self) -> list[dict[str, Any]]:
        order = {k: i for i, k in enumerate(KINDS)}
        return [
            {"kind": kind, "rule": rule, "count": n,
             "action": "redact" if (kind, rule) in self.redacted else "flag"}
            for (kind, rule), n in sorted(self.counts.items(), key=lambda kv: (order[kv[0][0]], kv[0][1]))
        ]


def inspect_output(value: Any, switches: Any = None, *, redact: bool = True) -> tuple[Any, list[dict[str, Any]]]:
    """(result to hand on, flags) for one tool result.

    `switches` is anything resolve_switches() reads. With every switch off the
    result comes back as the same object and the flags are empty. `redact`
    False checks only, for a result the agent has already read: the flags then
    say `flag`, never `redact`, because nothing was taken out."""
    resolved = resolve_switches(switches)
    if is_off(resolved) or value is None:
        return value, []
    scan = _Scan(resolved, allow_redact=redact)
    cleaned = scan.value(value)
    flags = scan.flags()
    return (cleaned if any(f["action"] == "redact" for f in flags) else value), flags


_RULE_ID = re.compile(r"^[a-z0-9_]{1,48}$")
MAX_FLAGS = 32


def clean_flags(flags: Any) -> list[dict[str, Any]] | None:
    """A caller-supplied `output_flags` list cut down to the four fields a flag
    may carry. Anything else in it, including any matched text, is dropped.
    The server applies the same rule."""
    if not isinstance(flags, list):
        return None
    out = []
    for f in flags[:MAX_FLAGS]:
        if not isinstance(f, dict):
            continue
        kind, rule, count = f.get("kind"), f.get("rule"), f.get("count")
        if kind not in SWITCH_VALUES or not isinstance(rule, str) or not _RULE_ID.match(rule):
            continue
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            count = 1
        out.append({"kind": kind, "rule": rule, "count": min(count, 1_000_000),
                    "action": "redact" if f.get("action") == "redact" else "flag"})
    return out
