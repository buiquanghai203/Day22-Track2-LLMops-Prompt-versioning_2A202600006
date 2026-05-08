import json
import re
import sys

from guardrails import Guard
from guardrails.validator_base import (
    FailResult,
    OnFailAction,
    PassResult,
    Validator,
    register_validator,
)


@register_validator(name="custom/pii-detector", data_type="string")
class PIIDetector(Validator):
    PII_PATTERNS = {
        "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "PHONE": r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\d)",
        "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
        "CREDIT_CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    }

    def validate(self, value: str, metadata: dict):
        redacted = value
        found_types = []

        for pii_type, pattern in self.PII_PATTERNS.items():
            matches = re.findall(pattern, redacted)
            if matches:
                found_types.append(pii_type)
                redacted = re.sub(pattern, f"[{pii_type}_REDACTED]", redacted)

        if found_types:
            return FailResult(
                error_message=f"Detected PII types: {', '.join(found_types)}",
                fix_value=redacted,
            )

        return PassResult()


@register_validator(name="custom/json-formatter", data_type="string")
class JSONFormatter(Validator):
    @staticmethod
    def _repair(text: str) -> str:
        text = text.strip()

        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

        text = text.replace("'", '"')
        text = re.sub(r",\s*([}\]])", r"\1", text)

        return text

    def validate(self, value: str, metadata: dict):
        try:
            json.loads(value)
            return PassResult()
        except json.JSONDecodeError:
            pass

        try:
            repaired_text = self._repair(value)
            parsed = json.loads(repaired_text)
            formatted = json.dumps(parsed, indent=2)
            return FailResult(
                error_message="JSON was repaired",
                fix_value=formatted,
            )
        except json.JSONDecodeError as exc:
            fallback = json.dumps(
                {
                    "error": "Invalid JSON after repair attempt",
                    "raw": value,
                },
                indent=2,
            )
            return FailResult(
                error_message=str(exc),
                fix_value=fallback,
            )


def demo_pii_guard():
    print("=" * 60)
    print("PII Detection Demo")
    print("=" * 60)

    guard = Guard().use(PIIDetector(on_fail=OnFailAction.FIX))

    test_cases = [
        ("Email", "Contact John at john.doe@example.com for details."),
        ("Phone", "Call support at (555) 867-5309."),
        ("SSN", "Patient SSN is 123-45-6789 on file."),
        ("Credit Card", "Payment used card 4532 1234 5678 9010."),
        ("Multi-PII", "Email alice@example.com or call 555-123-4567."),
        ("Clean", "No sensitive information in this text."),
    ]

    for label, text in test_cases:
        result = guard.validate(text)

        print(f"\n[{label}]")
        print(f"Input : {text}")
        print(f"Passed: {result.validation_passed}")
        print(f"Output: {result.validated_output}")


def demo_json_guard():
    print("=" * 60)
    print("JSON Formatting Demo")
    print("=" * 60)

    guard = Guard().use(JSONFormatter(on_fail=OnFailAction.FIX))

    test_cases = [
        ("Valid JSON", '{"name": "Alice", "age": 30}'),
        ("Markdown fences", '```json\n{"name": "Bob"}\n```'),
        ("Single quotes", "{'name': 'Charlie', 'score': 95}"),
        ("Trailing comma", '{"key": "value",}'),
        ("Broken", "This is not JSON at all: ??? {]"),
    ]

    for label, text in test_cases:
        result = guard.validate(text)

        print(f"\n[{label}]")
        print(f"Input : {text}")
        print(f"Passed: {result.validation_passed}")
        print(f"Output: {result.validated_output}")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--all"

    if mode == "--pii":
        demo_pii_guard()
    elif mode == "--json":
        demo_json_guard()
    else:
        demo_pii_guard()
        print()
        demo_json_guard()


if __name__ == "__main__":
    main()
