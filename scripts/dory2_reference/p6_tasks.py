"""Deterministic long-context CPU task set for the Dory2 P6 comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


FAMILIES = (
    "record_lookup",
    "two_hop_join",
    "retrieved_arithmetic",
    "state_update",
    "code_tracing",
    "structured_extraction",
)

_LANGUAGES = (
    ("en", "ru", "en", "ru", "en"),
    ("ru", "en", "ru", "en", "ru"),
    ("en", "ru", "en", "ru", "en"),
    ("ru", "en", "ru", "en", "ru"),
    ("en", "ru", "en", "ru", "en"),
    ("ru", "en", "ru", "en", "ru"),
)


@dataclass(frozen=True)
class _Case:
    question: str
    evidence: tuple[str, ...]
    expected: Any
    kind: str
    context: tuple[str, ...] = ()


def _token_count(tokenizer: Any, text: str) -> int:
    """Count with a Hugging Face Tokenizer or tokenizers.Tokenizer instance."""
    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        encoded = tokenizer.encode(text)
    ids = getattr(encoded, "ids", encoded)
    return len(ids)


def _filler(task_id: str, number: int, language: str) -> str:
    zones = ("north", "west", "central", "east", "south", "annex")
    states = ("sealed", "queued", "checked", "idle", "routed", "archived")
    zone = zones[(number * 5 + len(task_id)) % len(zones)]
    state = states[(number * 7 + len(task_id)) % len(states)]
    carrier = 31 + (number * 13 + len(task_id) * 3) % 67
    count = 204 + (number * 29 + len(task_id) * 11) % 701
    if language == "ru":
        return (
            f"Журнал {task_id}-{number:03d}: сектор {zone}, перевозчик C{carrier:02d}, "
            f"статус {state}, счётчик {count}; отметка архивная, назначений нет."
        )
    return (
        f"Journal {task_id}-{number:03d}: zone {zone}, carrier C{carrier:02d}, "
        f"status {state}, counter {count}; archived note, no assignment made."
    )


def _case(family_index: int, ordinal: int, language: str) -> _Case:
    serial = family_index * 5 + ordinal + 1
    ru = language == "ru"

    if family_index == 0:
        key = f"REC-{serial:02d}-Q"
        value = f"RACK-{(serial * 17 + 29) % 89:02d}"
        if ordinal == 4:
            left = 130 + serial * 3
            values = [left, left + 7, left + 19]
            answer_line = f"Запись {key}: очередь=[{values[0]}, {values[1]}, {values[2]}]." if ru else \
                f"Entry {key}: queue=[{values[0]}, {values[1]}, {values[2]}]."
            decoy_line = (
                f"Запись REC-{serial:02d}-P: очередь=[{left + 1}, {left + 8}, {left + 20}]."
                if ru else f"Entry REC-{serial:02d}-P: queue=[{left + 1}, {left + 8}, {left + 20}]."
            )
            second_decoy = (
                f"Запись REC-{serial:02d}-R: очередь=[{left + 2}, {left + 9}, {left + 21}]."
                if ru else f"Entry REC-{serial:02d}-R: queue=[{left + 2}, {left + 9}, {left + 21}]."
            )
            question = (
                f"Для записи {key} укажи три номера очереди по порядку, только через запятую."
                if ru else f"For entry {key}, return its three queue numbers in order, comma-separated only."
            )
            return _Case(question, (answer_line,), values, "list", (decoy_line, answer_line, second_decoy))
        answer_line = f"Запись {key}: стойка={value}; смена={serial % 4 + 1}." if ru else \
            f"Entry {key}: rack={value}; shift={serial % 4 + 1}."
        decoys = (
            f"Запись REC-{serial:02d}-P: стойка=RACK-{(serial * 11 + 7) % 89:02d}." if ru else
            f"Entry REC-{serial:02d}-P: rack=RACK-{(serial * 11 + 7) % 89:02d}.",
            f"Запись REC-{serial:02d}-R: стойка=RACK-{(serial * 13 + 5) % 89:02d}." if ru else
            f"Entry REC-{serial:02d}-R: rack=RACK-{(serial * 13 + 5) % 89:02d}.",
        )
        question = (
            f"Найди стойку для точного идентификатора {key}. Верни только код стойки."
            if ru else f"Find the rack for the exact identifier {key}. Return only the rack code."
        )
        return _Case(question, (answer_line,), value, "literal", (decoys[0], answer_line, decoys[1]))

    if family_index == 1:
        shipment = f"SHIP-{serial:02d}-K"
        manifest = f"MAN-{(serial * 23 + 41) % 97:02d}-X"
        dock = f"DOCK-{(serial * 31 + 13) % 83:02d}"
        route_line = f"Маршрут {shipment}: манифест={manifest}." if ru else \
            f"Route {shipment}: manifest={manifest}."
        destination_line = f"Манифест {manifest}: рампа={dock}." if ru else \
            f"Manifest {manifest}: dock={dock}."
        decoy_shipment = f"SHIP-{serial:02d}-J"
        decoy_manifest = f"MAN-{(serial * 19 + 53) % 97:02d}-Y"
        decoy_dock = f"DOCK-{(serial * 29 + 17) % 83:02d}"
        decoy_route_line = f"Маршрут {decoy_shipment}: манифест={decoy_manifest}." if ru else \
            f"Route {decoy_shipment}: manifest={decoy_manifest}."
        decoy_destination_line = f"Манифест {decoy_manifest}: рампа={decoy_dock}." if ru else \
            f"Manifest {decoy_manifest}: dock={decoy_dock}."
        question = (
            f"Проследи {shipment} через манифест и укажи конечную рампу. Только код рампы."
            if ru else f"Follow {shipment} through its manifest and give the final dock. Return only the dock code."
        )
        return _Case(
            question,
            (route_line, destination_line),
            dock,
            "literal",
            (decoy_route_line, decoy_destination_line, route_line, destination_line),
        )

    if family_index == 2:
        route = f"METER-{serial:02d}-B"
        first = 14 + serial * 7
        second = 3 + serial * 5
        result = first + 2 * second
        line = f"Пара {route}: левое={first}; правое={second}." if ru else \
            f"Pair {route}: left={first}; right={second}."
        question = (
            f"Для пары {route} вычисли левое + 2 × правое. Верни только целое число."
            if ru else f"For pair {route}, compute left + 2 × right. Return only the integer."
        )
        return _Case(question, (line,), result, "integer")

    if family_index == 3:
        register = f"REG-{serial:02d}-T"
        start = 17 + serial * 4
        add = 5 + serial % 8
        subtract = 2 + serial % 5
        set_to = 31 + serial * 2
        final_add = 3 + serial % 9
        result = set_to + final_add
        line = (
            f"Регистр {register}: старт={start}; операции=+{add}, -{subtract}, set {set_to}, +{final_add}."
            if ru else
            f"Register {register}: start={start}; operations=+{add}, -{subtract}, set {set_to}, +{final_add}."
        )
        question = (
            f"Примени операции регистра {register} по порядку и верни итоговое значение. Только целое число."
            if ru else f"Apply the operations for register {register} in order. Return only the final integer."
        )
        return _Case(question, (line,), result, "integer")

    if family_index == 4:
        function = f"replay_{serial:02d}"
        seed = 19 + serial * 3
        steps = (3 + serial % 4, 8 + serial % 5, 5 + serial % 6, 12 + serial % 7)
        value = seed
        for step in steps:
            value = value - step if step % 2 else value + step // 2
        code = (
            f"def {function}(x):\n"
            f"    score = x\n"
            f"    for step in ({steps[0]}, {steps[1]}, {steps[2]}, {steps[3]}):\n"
            f"        if step % 2:\n"
            f"            score = score - step\n"
            f"        else:\n"
            f"            score = score + step // 2\n"
            f"    return score\n"
            f"print({function}({seed}))"
        )
        question = (
            f"Выполни данный код без изменений и верни напечатанное целое число."
            if ru else "Trace the code exactly as written and return the printed integer."
        )
        return _Case(question, (code,), value, "integer")

    bundle = f"BUNDLE-{serial:02d}-M"
    serial_number = f"SN-{(serial * 37 + 101) % 997:03d}-Z"
    bay = 20 + serial * 3
    tags = [f"tag-{serial:02d}-a", f"tag-{serial:02d}-c"]
    line = (
        f"Пакет {bundle}: serial={serial_number}; bay={bay}; tags=[{tags[0]}, {tags[1]}]."
        if ru else f"Bundle {bundle}: serial={serial_number}; bay={bay}; tags=[{tags[0]}, {tags[1]}]."
    )
    question = (
        f"Извлеки поля пакета {bundle} как JSON-объект с ключами serial, bay, tags. Только JSON."
        if ru else f"Extract bundle {bundle} as a JSON object with keys serial, bay, tags. JSON only."
    )
    return _Case(question, (line,), {"serial": serial_number, "bay": bay, "tags": tags}, "json")


def _opening(language: str) -> str:
    if language == "ru":
        return (
            "Архивные записи независимы; похожие идентификаторы могут быть отвлекающими. "
            "Используй только точное совпадение ключа."
        )
    return "Archive records are independent; similar identifiers may be distractors. Use exact key matches only."


def tasks(tokenizer: Any, *, extended: bool = False) -> list[dict[str, Any]]:
    """Build the 30-task suite or extend its six longest cases to roughly 8K."""
    result: list[dict[str, Any]] = []
    for family_index, family in enumerate(FAMILIES):
        for ordinal, language in enumerate(_LANGUAGES[family_index]):
            if extended and ordinal != 4:
                continue
            task_id = f"{family}_{language}_{ordinal + 1:02d}"
            case = _case(family_index, ordinal, language)
            opening = _opening(language)
            pre_target = (180, 510, 840, 300)[ordinal] if ordinal < 4 else 1500 + 95 * family_index
            target_total = 2150 + 29 * family_index + 17 * ordinal if ordinal < 4 else 3500 + 62 * family_index
            if extended:
                target_total = 8176  # 16 more tokens in the chat template.
            chunks = [opening]
            number = 0

            def current() -> str:
                return "\n".join(chunks)

            while _token_count(tokenizer, current()) < pre_target:
                chunks.append(_filler(task_id, number, language))
                number += 1
            target_text = "\n".join(case.context or case.evidence)
            chunks.append(target_text)
            prompt_prefix = current()
            if language == "ru":
                instruction = "Ответь только запрошенным значением, без объяснений и шагов.\n"
            else:
                instruction = "Give only the requested answer, with no explanation or steps.\n"
            tail_start = prompt_prefix + "\n"
            while _token_count(tokenizer, tail_start + instruction + case.question) < target_total:
                chunks.append(_filler(task_id, number, language))
                number += 1
                tail_start = current() + "\n"
            prompt = tail_start + instruction + case.question
            result.append(
                {
                    "id": task_id,
                    "family": family,
                    "language": language,
                    "prompt": prompt,
                    "kind": case.kind,
                    "expected": case.expected,
                    "evidence": list(case.evidence),
                    "max_new": 80 if case.kind == "json" else 48 if case.kind == "list" else 32,
                }
            )
    return result
