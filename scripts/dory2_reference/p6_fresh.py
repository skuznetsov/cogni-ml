"""Deterministic, cross-topic cold-fact tasks for the Dory2 P6 comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


FAMILIES = (
    "booking_resolution",
    "release_exception",
    "cue_revision",
    "field_kit_plan",
)


@dataclass(frozen=True)
class _Case:
    task_id: str
    family: str
    language: str
    evidence: tuple[str, ...]
    question: str
    expected: Any
    kind: str


_CASES = (
    _Case(
        "booking_resolution_en_01", FAMILIES[0], "en",
        (
            "SOURCE CAL-41-RULE: An accepted addendum changes only named fields; a pending draft has no effect. A signed date exception applies only to its exact booking and date.",
            "SOURCE CAL-41-B3: approved base; booking=STAGE-482-R; date=2027-05-14; room=North Hall; start=18:30; setup=17:45.",
            "SOURCE CAL-41-A2: accepted addendum; booking=STAGE-482-R; date=2027-05-14; replace_room=Studio C; other fields unchanged.",
            "SOURCE CAL-41-D9: pending draft; booking=STAGE-482-R; date=2027-05-14; proposed_room=Gallery C; owner approval missing.",
            "SOURCE CAL-41-X1: signed date exception; booking=STAGE-482-R; date=2027-05-14; setup=18:00.",
            "SOURCE CAL-41-N1: separate booking=STAGE-482-P; date=2027-05-14; room=Studio B; start=18:00; setup=17:30.",
        ),
        "For booking STAGE-482-R on 2027-05-14, return JSON with exactly room, start, and setup.",
        {"room": "Studio C", "start": "18:30", "setup": "18:00"}, "json",
    ),
    _Case(
        "booking_resolution_en_02", FAMILIES[0], "en",
        (
            "SOURCE CAL-52-RULE: An accepted addendum changes only named fields; a pending draft has no effect. A signed date exception applies only to its exact booking and date.",
            "SOURCE CAL-52-B4: approved base; booking=FORUM-731-K; date=2027-06-02; room=Auditorium D; start=19:10; setup=18:25.",
            "SOURCE CAL-52-A3: accepted addendum; booking=FORUM-731-K; date=2027-06-02; replace_room=Auditorium E; other fields unchanged.",
            "SOURCE CAL-52-D8: pending draft; booking=FORUM-731-K; date=2027-06-02; proposed_start=19:30; not approved.",
            "SOURCE CAL-52-X2: signed date exception; booking=FORUM-731-K; date=2027-06-02; setup=18:20.",
            "SOURCE CAL-52-N1: separate booking=FORUM-731-P; date=2027-06-02; room=Auditorium F; start=19:00; setup=18:15.",
        ),
        "For booking FORUM-731-K on 2027-06-02, return JSON with exactly room, start, and setup.",
        {"room": "Auditorium E", "start": "19:10", "setup": "18:20"}, "json",
    ),
    _Case(
        "booking_resolution_ru_01", FAMILIES[0], "ru",
        (
            "SOURCE CAL-63-RULE: Принятое дополнение меняет только названные поля; черновик без утверждения не действует. Подписанное исключение относится только к указанной брони и дате.",
            "SOURCE CAL-63-B2: утверждённая основа; booking=LECTURE-284-M; date=2027-07-19; room=Зал Север; start=17:40; setup=17:00.",
            "SOURCE CAL-63-A5: принятое дополнение; booking=LECTURE-284-M; date=2027-07-19; replace_room=Зал Сад; остальные поля без изменений.",
            "SOURCE CAL-63-D7: черновик; booking=LECTURE-284-M; date=2027-07-19; proposed_room=Зал Мост; подписи ответственного нет.",
            "SOURCE CAL-63-X4: подписанное исключение на дату; booking=LECTURE-284-M; date=2027-07-19; setup=16:50.",
            "SOURCE CAL-63-N1: другая бронь booking=LECTURE-284-N; date=2027-07-19; room=Зал Сад; start=17:20; setup=16:40.",
        ),
        "Для брони LECTURE-284-M на 2027-07-19 верни JSON ровно с полями room, start и setup.",
        {"room": "Зал Сад", "start": "17:40", "setup": "16:50"}, "json",
    ),
    _Case(
        "booking_resolution_ru_02", FAMILIES[0], "ru",
        (
            "SOURCE CAL-74-RULE: Принятое дополнение меняет только названные поля; черновик без утверждения не действует. Подписанное исключение относится только к указанной брони и дате.",
            "SOURCE CAL-74-B6: утверждённая основа; booking=WORKSHOP-915-Q; date=2027-08-23; room=Зал Мастерская; start=16:20; setup=15:40.",
            "SOURCE CAL-74-A1: принятое дополнение; booking=WORKSHOP-915-Q; date=2027-08-23; replace_room=Атриум 2; остальные поля без изменений.",
            "SOURCE CAL-74-D5: черновик; booking=WORKSHOP-915-Q; date=2027-08-23; proposed_start=16:45; ожидает согласования.",
            "SOURCE CAL-74-X3: подписанное исключение на дату; booking=WORKSHOP-915-Q; date=2027-08-23; setup=15:25.",
            "SOURCE CAL-74-N1: другая бронь booking=WORKSHOP-915-P; date=2027-08-23; room=Атриум 2; start=16:00; setup=15:20.",
        ),
        "Для брони WORKSHOP-915-Q на 2027-08-23 верни JSON ровно с полями room, start и setup.",
        {"room": "Атриум 2", "start": "16:20", "setup": "15:25"}, "json",
    ),
    _Case(
        "release_exception_en_01", FAMILIES[1], "en",
        (
            "SOURCE REL-81-RULE: Choose the newest generally approved release effective on the query date, unless a signed exception matches the exact package, platform, and date; pending notes do not apply.",
            "SOURCE REL-81-BASE: package=CueBoard; previous=4.6.9; supported platforms=macOS ARM64, macOS x64.",
            "SOURCE REL-81-RELEASE: package=CueBoard; version=4.8.0; generally approved for desktop; effective=2027-07-01.",
            "SOURCE REL-81-EX1: signed exception; package=CueBoard; platform=macOS ARM64; version=4.7.4; from=2027-07-01; through=2027-08-15 inclusive.",
            "SOURCE REL-81-EX2: signed exception; package=CueBoard; platform=macOS x64; version=4.7.2; from=2027-07-01; through=2027-08-31 inclusive.",
            "SOURCE REL-81-DRAFT: pending; package=CueBoard; platform=macOS ARM64; proposed_version=4.7.8; approval absent.",
        ),
        "For CueBoard on macOS ARM64 on 2027-08-12, return only the approved version.",
        "4.7.4", "literal",
    ),
    _Case(
        "release_exception_en_02", FAMILIES[1], "en",
        (
            "SOURCE REL-92-RULE: Choose the newest generally approved release effective on the query date, unless a signed exception matches the exact package, platform, and date; pending notes do not apply.",
            "SOURCE REL-92-BASE: package=FrameLedger; previous=6.1.0; supported platforms=Windows x64, Windows x86.",
            "SOURCE REL-92-RELEASE: package=FrameLedger; version=6.2.1; generally approved for desktop; effective=2028-01-05.",
            "SOURCE REL-92-EX1: signed exception; package=FrameLedger; platform=Windows x86; version=6.1.8; from=2028-01-05; through=2028-01-10 inclusive.",
            "SOURCE REL-92-EX2: signed exception; package=FrameLedger; platform=Windows ARM64; version=6.1.9; through=2028-01-10; this platform is not in the base support list.",
            "SOURCE REL-92-DRAFT: pending; package=FrameLedger; platform=Windows x64; proposed_version=6.2.0; approval absent.",
        ),
        "For FrameLedger on Windows x64 on 2028-01-07, return only the approved version.",
        "6.2.1", "literal",
    ),
    _Case(
        "release_exception_ru_01", FAMILIES[1], "ru",
        (
            "SOURCE REL-13-RULE: Выбери последнюю общую утверждённую версию, действующую на дату запроса; подписанное исключение имеет приоритет только при точном совпадении пакета, платформы и даты. Черновики не действуют.",
            "SOURCE REL-13-BASE: package=ClipIndex; previous=2.9.1; supported platforms=Linux x86_64, Linux ARM64.",
            "SOURCE REL-13-RELEASE: package=ClipIndex; version=3.0.0; общая desktop-версия; effective=2027-03-01.",
            "SOURCE REL-13-EX1: подписанное исключение; package=ClipIndex; platform=Linux ARM64; version=2.9.7; from=2027-03-01; through=2027-03-10 включительно.",
            "SOURCE REL-13-EX2: подписанное исключение; package=ClipIndex; platform=Linux x86_64; version=2.8.9; through=2027-02-28; срок истёк.",
            "SOURCE REL-13-DRAFT: черновик; package=ClipIndex; platform=Linux x86_64; proposed_version=2.9.9; подписи нет.",
        ),
        "Для ClipIndex на Linux x86_64 на 2027-03-02 верни только утверждённую версию.",
        "3.0.0", "literal",
    ),
    _Case(
        "release_exception_ru_02", FAMILIES[1], "ru",
        (
            "SOURCE REL-24-RULE: Выбери последнюю общую утверждённую версию, действующую на дату запроса; подписанное исключение имеет приоритет только при точном совпадении пакета, платформы и даты. Черновики не действуют.",
            "SOURCE REL-24-BASE: package=StageTimer; previous=5.3.0; supported platforms=Windows ARM64, Windows x64.",
            "SOURCE REL-24-RELEASE: package=StageTimer; version=5.4.2; общая desktop-версия; effective=2027-04-01.",
            "SOURCE REL-24-EX1: подписанное исключение; package=StageTimer; platform=Windows ARM64; version=5.3.7; from=2027-04-01; through=2027-04-12 включительно.",
            "SOURCE REL-24-EX2: подписанное исключение; package=StageTimer; platform=Windows x64; version=5.3.4; from=2027-04-01; through=2027-04-20 включительно.",
            "SOURCE REL-24-DRAFT: черновик; package=StageTimer; platform=Windows ARM64; proposed_version=5.4.0; согласование не завершено.",
        ),
        "Для StageTimer на Windows ARM64 на 2027-04-09 верни только утверждённую версию.",
        "5.3.7", "literal",
    ),
    _Case(
        "cue_revision_en_01", FAMILIES[2], "en",
        (
            "SOURCE CUE-31-RULE: Apply accepted changes only to their named show and date. A replacement keeps one position; a signed hold removes one position; a pending note has no effect.",
            "SOURCE CUE-31-BASE: show=LANTERN-FEST-27; date=2027-09-07; ordered_cues=12,18,24,31,42.",
            "SOURCE CUE-31-A1: accepted show change; show=LANTERN-FEST-27; date=2027-09-07; replace=31->33.",
            "SOURCE CUE-31-X2: signed date hold; show=LANTERN-FEST-27; date=2027-09-07; hold=42.",
            "SOURCE CUE-31-X3: signed rehearsal-only note; show=LANTERN-FEST-27; date=2027-09-06; hold=18.",
            "SOURCE CUE-31-D4: pending note; show=LANTERN-FEST-27; date=2027-09-07; hold=24; stage manager signature absent.",
            "SOURCE CUE-31-N1: separate show=LANTERN-FEST-27P; date=2027-09-07; ordered_cues=12,18,24.",
        ),
        "For LANTERN-FEST-27 on 2027-09-07, return the number of active cue positions as one integer.",
        4, "integer",
    ),
    _Case(
        "cue_revision_en_02", FAMILIES[2], "en",
        (
            "SOURCE CUE-42-RULE: Apply accepted changes only to their named show and date. A replacement keeps one position; a signed hold removes one position; a pending note has no effect.",
            "SOURCE CUE-42-BASE: show=RIVER-SOUND-29; date=2028-03-21; ordered_cues=7,15,22,34.",
            "SOURCE CUE-42-A3: accepted show change; show=RIVER-SOUND-29; date=2028-03-21; replace=15->16.",
            "SOURCE CUE-42-X4: signed date hold; show=RIVER-SOUND-29; date=2028-03-21; hold=34.",
            "SOURCE CUE-42-X5: signed preview-only note; show=RIVER-SOUND-29; date=2028-03-20; hold=22.",
            "SOURCE CUE-42-D6: pending note; show=RIVER-SOUND-29; date=2028-03-21; hold=7; approval absent.",
            "SOURCE CUE-42-N1: separate show=RIVER-SOUND-29P; date=2028-03-21; ordered_cues=7,15,22.",
        ),
        "For RIVER-SOUND-29 on 2028-03-21, return the number of active cue positions as one integer.",
        3, "integer",
    ),
    _Case(
        "cue_revision_ru_01", FAMILIES[2], "ru",
        (
            "SOURCE CUE-53-RULE: Применяй принятые изменения только к указанному показу и дате. Замена сохраняет одну позицию; подписанная блокировка убирает одну; черновик не действует.",
            "SOURCE CUE-53-BASE: show=WINTER-ARCADE-18; date=2027-12-16; ordered_cues=9,14,20,27,35.",
            "SOURCE CUE-53-A2: принятое изменение показа; show=WINTER-ARCADE-18; date=2027-12-16; replace=20->21.",
            "SOURCE CUE-53-X3: подписанная блокировка на дату; show=WINTER-ARCADE-18; date=2027-12-16; hold=35.",
            "SOURCE CUE-53-X4: подписанная заметка только для репетиции; show=WINTER-ARCADE-18; date=2027-12-15; hold=14.",
            "SOURCE CUE-53-D5: черновик; show=WINTER-ARCADE-18; date=2027-12-16; hold=9; утверждения нет.",
            "SOURCE CUE-53-N1: отдельный показ show=WINTER-ARCADE-18P; date=2027-12-16; ordered_cues=9,14,20.",
        ),
        "Для WINTER-ARCADE-18 на 2027-12-16 верни число активных позиций cue одним целым числом.",
        4, "integer",
    ),
    _Case(
        "cue_revision_ru_02", FAMILIES[2], "ru",
        (
            "SOURCE CUE-64-RULE: Применяй принятые изменения только к указанному показу и дате. Замена сохраняет одну позицию; подписанная блокировка убирает одну; черновик не действует.",
            "SOURCE CUE-64-BASE: show=HARBOR-LIGHTS-06; date=2028-01-13; ordered_cues=5,11,19,26,38,44.",
            "SOURCE CUE-64-A4: принятое изменение показа; show=HARBOR-LIGHTS-06; date=2028-01-13; replace=26->28.",
            "SOURCE CUE-64-X5: подписанная блокировка на дату; show=HARBOR-LIGHTS-06; date=2028-01-13; hold=44.",
            "SOURCE CUE-64-X6: подписанная заметка только для монтажа; show=HARBOR-LIGHTS-06; date=2028-01-12; hold=19.",
            "SOURCE CUE-64-D7: черновик; show=HARBOR-LIGHTS-06; date=2028-01-13; hold=5; ждёт подписи.",
            "SOURCE CUE-64-N1: отдельный показ show=HARBOR-LIGHTS-06P; date=2028-01-13; ordered_cues=5,11,19.",
        ),
        "Для HARBOR-LIGHTS-06 на 2028-01-13 верни число активных позиций cue одним целым числом.",
        5, "integer",
    ),
    _Case(
        "field_kit_plan_en_01", FAMILIES[3], "en",
        (
            "SOURCE KIT-71-RULE: Apply signed component notices only to the named kit; a dated rider overrides its named field for that kit and event date. Quotes marked pending do not change the plan.",
            "SOURCE KIT-71-BASE: kit=KIT-AB-716; event_date=2027-11-03; case=BX-4; adapter=AD-18; battery_count=3.",
            "SOURCE KIT-71-A1: signed component notice; kit=KIT-AB-716; replace_adapter=AD-21; case and battery_count unchanged.",
            "SOURCE KIT-71-X2: signed event rider; kit=KIT-AB-716; event_date=2027-11-03; battery_count=2.",
            "SOURCE KIT-71-D3: pending supplier quote; kit=KIT-AB-716; proposed_case=BX-9; not authorized.",
            "SOURCE KIT-71-N1: separate kit=KIT-AB-761; event_date=2027-11-03; case=BX-7; adapter=AD-22; battery_count=6.",
        ),
        "For KIT-AB-716 on 2027-11-03, return JSON with exactly case, adapter, and battery_count.",
        {"case": "BX-4", "adapter": "AD-21", "battery_count": 2}, "json",
    ),
    _Case(
        "field_kit_plan_en_02", FAMILIES[3], "en",
        (
            "SOURCE KIT-82-RULE: Apply signed component notices only to the named kit; a dated rider overrides its named field for that kit and event date. Quotes marked pending do not change the plan.",
            "SOURCE KIT-82-BASE: kit=KIT-GL-305; event_date=2028-02-18; case=BX-8; adapter=AD-32; battery_count=4.",
            "SOURCE KIT-82-A2: signed component notice; kit=KIT-GL-305; replace_case=BX-10; adapter and battery_count unchanged.",
            "SOURCE KIT-82-X4: signed event rider; kit=KIT-GL-305; event_date=2028-02-18; battery_count=5.",
            "SOURCE KIT-82-D5: pending supplier quote; kit=KIT-GL-305; proposed_adapter=AD-39; not authorized.",
            "SOURCE KIT-82-N1: separate kit=KIT-GL-350; event_date=2028-02-18; case=BX-11; adapter=AD-35; battery_count=2.",
        ),
        "For KIT-GL-305 on 2028-02-18, return JSON with exactly case, adapter, and battery_count.",
        {"case": "BX-10", "adapter": "AD-32", "battery_count": 5}, "json",
    ),
    _Case(
        "field_kit_plan_ru_01", FAMILIES[3], "ru",
        (
            "SOURCE KIT-93-RULE: Подписанное уведомление меняет только названную деталь указанного комплекта; датированное приложение заменяет своё поле для этой даты. Черновое предложение поставщика не действует.",
            "SOURCE KIT-93-BASE: kit=KIT-RU-824; event_date=2027-12-10; case=CASE-6; adapter=PA-40; battery_count=2.",
            "SOURCE KIT-93-A3: подписанное уведомление о детали; kit=KIT-RU-824; replace_adapter=PA-41; корпус и число батарей без изменений.",
            "SOURCE KIT-93-X4: подписанное приложение к мероприятию; kit=KIT-RU-824; event_date=2027-12-10; battery_count=3.",
            "SOURCE KIT-93-D5: черновое предложение поставщика; kit=KIT-RU-824; proposed_case=CASE-9; не утверждено.",
            "SOURCE KIT-93-N1: другой комплект kit=KIT-RU-842; event_date=2027-12-10; case=CASE-7; adapter=PA-44; battery_count=5.",
        ),
        "Для KIT-RU-824 на 2027-12-10 верни JSON ровно с полями case, adapter и battery_count.",
        {"case": "CASE-6", "adapter": "PA-41", "battery_count": 3}, "json",
    ),
    _Case(
        "field_kit_plan_ru_02", FAMILIES[3], "ru",
        (
            "SOURCE KIT-14-RULE: Подписанное уведомление меняет только названную деталь указанного комплекта; датированное приложение заменяет своё поле для этой даты. Черновое предложение поставщика не действует.",
            "SOURCE KIT-14-BASE: kit=KIT-RU-196; event_date=2028-03-05; case=CASE-3; adapter=PA-12; battery_count=4.",
            "SOURCE KIT-14-A2: подписанное уведомление о детали; kit=KIT-RU-196; replace_case=CASE-5; адаптер и число батарей без изменений.",
            "SOURCE KIT-14-X6: подписанное приложение к мероприятию; kit=KIT-RU-196; event_date=2028-03-05; battery_count=2.",
            "SOURCE KIT-14-D7: черновое предложение поставщика; kit=KIT-RU-196; proposed_adapter=PA-19; согласование не завершено.",
            "SOURCE KIT-14-N1: другой комплект kit=KIT-RU-169; event_date=2028-03-05; case=CASE-8; adapter=PA-18; battery_count=6.",
        ),
        "Для KIT-RU-196 на 2028-03-05 верни JSON ровно с полями case, adapter и battery_count.",
        {"case": "CASE-5", "adapter": "PA-12", "battery_count": 2}, "json",
    ),
)


def _token_count(tokenizer: Any, text: str) -> int:
    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        encoded = tokenizer.encode(text)
    ids = getattr(encoded, "ids", encoded)
    return len(ids)


def _opening(language: str) -> str:
    if language == "ru":
        return (
            "Пакет собран из календаря площадки, журнала версий, cue-листа или ведомости комплектов. "
            "Идентификаторы рядом по написанию могут относиться к другому объекту. Сверяй область, дату и статус записи."
        )
    return (
        "This packet combines a venue calendar, release ledger, cue sheet, or equipment-kit plan. "
        "Identifiers that look alike can refer to another object. Check scope, date, and record status."
    )


def _filler(task_id: str, number: int, language: str) -> str:
    shelf = (number * 7 + len(task_id) * 3) % 41 + 10
    cart = (number * 13 + len(task_id)) % 28 + 2
    minute = (number * 11 + len(task_id) * 5) % 60
    hour = (number * 7 + len(task_id)) % 12 + 1
    if language == "ru":
        return (
            f"Примечание архива A-{shelf:02d}-{number:03d}: тележку учебного отдела {cart:02d} "
            f"вернули на полку после обхода в {hour:02d}:{minute:02d}; запись закрыта и к запрошенному объекту не относится."
        )
    return (
        f"Archive note A-{shelf:02d}-{number:03d}: training desk cart {cart:02d} "
        f"returned to its shelf after a {hour:02d}:{minute:02d} walk-through; this closed note concerns no requested item."
    )


def _instruction(language: str) -> str:
    return (
        "Ответь только запрошенным значением, без объяснений и шагов.\n"
        if language == "ru" else
        "Give only the requested value, with no explanation or steps.\n"
    )


def tasks(tokenizer: Any) -> list[dict[str, Any]]:
    """Build 16 deterministic 1.9K-token tasks with evidence in the cold prefix."""
    result: list[dict[str, Any]] = []
    target_tokens = 1900
    for case in _CASES:
        chunks = [_opening(case.language)]
        filler_number = 0
        while _token_count(tokenizer, "\n".join(chunks)) < 420:
            chunks.append(_filler(case.task_id, filler_number, case.language))
            filler_number += 1
        chunks.extend(case.evidence)
        instruction = _instruction(case.language)
        suffix = f"\n{instruction}{case.question}"
        while _token_count(tokenizer, "\n".join(chunks) + suffix) < target_tokens:
            chunks.append(_filler(case.task_id, filler_number, case.language))
            filler_number += 1
        prompt = "\n".join(chunks) + suffix
        result.append({
            "id": case.task_id,
            "family": case.family,
            "language": case.language,
            "prompt": prompt,
            "kind": case.kind,
            "expected": case.expected,
            "evidence": list(case.evidence),
            "max_new": 96 if case.kind == "json" else 64,
        })
    return result
