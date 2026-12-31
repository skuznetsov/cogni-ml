"""Fresh, self-contained long-context prose tasks for the Dory2 P6 set."""

from __future__ import annotations


# Four ordered answer conditions for the blinded prose review.
CHECKS = {
    "en_theatre_program_correction": [
        "Move the Saturday 14:30 performance from Main Hall to Studio B.",
        "Keep existing tickets valid and leave seats unassigned.",
        "Keep the 13:45 audio-description session in Main Hall.",
        "Post the correction online and at the box office at 10:00; do not refund tickets.",
    ],
    "en_subtitle_release_note": [
        "Version 2.7 imports WebVTT and exports SRT or WebVTT.",
        "The new frame-rate conversion changes cue times only when the user selects Convert.",
        "Projects made with version 2.6 remain editable and keep their original frame rate.",
        "Describe the waveform cache as optional and rebuildable, not as subtitle content.",
    ],
    "en_print_studio_booking_policy": [
        "Reserve the large press in 90-minute blocks at least one day ahead.",
        "A member may hold one future booking at a time and must cancel two hours ahead.",
        "Walk-ins may use the small proofing press only after the monitor records a safety briefing.",
        "Unused ink and paper stay with the studio; the booking fee is not refundable after the session begins.",
    ],
    "en_architecture_walk_route": [
        "The east arcade route is closed during stonework from 09:00 to 15:00 on Thursday.",
        "The 11:00 tour starts at the courtyard map and uses the canal-side path instead.",
        "The 16:00 tour keeps its usual entrance and route.",
        "Existing reservations remain valid, with no surcharge or rebooking required.",
    ],
    "ru_ceramics_fair_notice": [
        "Приём заявок на гончарную ярмарку заканчивается 18 мая в 17:00.",
        "В заявке нужны три фотографии готовой работы и размеры упаковки.",
        "Организаторы подтверждают место до 24 мая; подача заявки сама по себе не означает отбора.",
        "Исправленное объявление публикуют на сайте ярмарки и на стенде мастерской; плата за заявку не возвращается.",
    ],
    "ru_observatory_visit_change": [
        "В пятницу вечерний сеанс начинается в 20:40, а не в 20:00.",
        "Сбор группы проходит у западных ворот, вход в купол остаётся по билетам.",
        "Показ в зале с макетом в 19:15 сохраняется без изменений.",
        "Билеты действуют на перенесённый сеанс, доплата и повторная регистрация не нужны.",
    ],
    "ru_library_room_policy": [
        "Малый зал бронируют не позднее чем за два рабочих дня.",
        "Одна организация может держать не более двух будущих броней одновременно.",
        "Зал закрывают в 20:30, даже если мероприятие началось позже.",
        "Отмену без удержания платы принимают за сутки; поздняя отмена списывает половину сбора.",
    ],
    "ru_caption_editor_release": [
        "Версия 4.1 открывает файлы SRT и WebVTT и сохраняет оба формата.",
        "Проверка длины строки показывает предупреждение, но не меняет текст автоматически.",
        "Старые проекты версии 4.0 открываются без конвертации и сохраняют исходные метки времени.",
        "Резервная копия делается только по команде пользователя и остаётся в выбранной им папке.",
    ],
}


def _token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text).ids)


def _archive_note(task_id: str, number: int, language: str) -> str:
    """Produce a deterministic catalog fact unrelated to the task decision."""
    seed = sum((position + 1) * ord(char) for position, char in enumerate(task_id))
    shelf = 12 + (seed + number * 17) % 83
    bundle = 3 + (seed * 3 + number * 11) % 47
    count = 2 + (seed + number * 7) % 19
    year = 2011 + (seed + number * 5) % 15
    month = 1 + (seed * 5 + number * 3) % 12
    code = f"{task_id[:3].upper()}-{seed % 997:03d}-{number:03d}"
    if language == "ru":
        return (
            f"Архивная карточка {code}: на полке R-{shelf:02d} числятся {count} схем в папке {bundle:02d}; "
            f"сверку выполнили в {month:02d}.{year}. Запись относится к каталогу фонда и не влияет на решение в этом пакете."
        )
    return (
        f"Archive slip {code}: shelf R-{shelf:02d} lists {count} diagrams in folder {bundle:02d}; "
        f"the index was checked in {year}-{month:02d}. This collection note does not affect the packet decision."
    )


def _archive_tail(tokenizer, task_id: str, language: str) -> str:
    """Build 1,080–1,150 tokens of unique, decision-irrelevant archive notes."""
    records: list[str] = []
    for number in range(160):
        records.append(_archive_note(task_id, number, language))
        tail = "\n\n".join(records)
        count = _token_count(tokenizer, tail)
        if count >= 1080:
            if count > 1150:
                raise ValueError(f"archive tail overshot token window for {task_id}: {count}")
            return tail
    raise ValueError(f"could not fill archive tail for {task_id}")


def _packet(title: str, opening: str, evidence: tuple[str, ...], context: str, tail: str, question: str) -> str:
    """Keep decision evidence verbatim and ahead of a substantial context tail."""
    return "\n\n".join(
        (
            title,
            opening,
            "Decision record:\n" + "\n".join(evidence),
            context,
            tail,
            "Task:\n" + question,
        )
    )


def tasks(tokenizer) -> list[dict[str, object]]:
    """Return eight fresh English and Russian one-paragraph writing tasks."""
    definitions = [
        (
            "en_theatre_program_correction",
            "en",
            "Rookery Theatre: correction to the Saturday program",
            "The house manager is preparing a short correction after the lighting crew found a loose rail above the main stage. The venue can keep the evening schedule, but the afternoon performance needs a smaller room while the rail is secured. A draft notice accidentally combines the room change with a separate access session and makes it sound as though ticket holders must buy replacements. The manager wants a calm, practical paragraph that can be copied into the program email and read aloud at the lobby desk. The correction should state only what the schedule team has approved, so nobody treats a temporary room assignment as a change to the production itself.",
            (
                "The Saturday 14:30 performance moves from Main Hall to Studio B while the stage rail is secured.",
                "All existing tickets remain valid, and seats in Studio B are unassigned.",
                "The 13:45 audio-description session remains in Main Hall.",
                "At 10:00 the correction goes on the theatre website and at the box office; ticket refunds are not being issued for this room change.",
            ),
            "The production is a touring comedy with a fixed running time of 82 minutes and no interval. Its touring company has already approved the Studio B floor plan, which preserves the same playing area but uses two rows fewer than the main auditorium. The front-of-house lead has asked ushers to point guests to the temporary room sign after scanning, rather than relying on the seat number printed on a ticket. The ticketing system cannot assign replacement seats without cancelling the original order, so the manager specifically rejected a plan to reissue every booking. A volunteer suggested moving the performance to Sunday, but the cast leaves town that night and no Sunday call is approved. The separate afternoon access session uses a receiver check and a short orientation before the doors open; it does not depend on the stage rail and is not part of the room move. A facilities note says the rail contractor expects to finish before the evening call, although the public notice must not promise a reopening time that has not been inspected. The lobby desk will have a printed copy of the corrected schedule, and the email subject line will include the date to distinguish it from last month’s program. The bar team asked whether the Studio B change affects its counter hours; the manager replied that the counter stays open on its normal timetable. The volunteer usher rota is still being reconciled, but that staffing detail does not alter the approved audience instructions. The company requested that the notice use the production title only once because several subscribers read the email on small phone screens. A poster proof is already at the printer and cannot be changed before noon, so the online notice is the first correction channel. The box office can answer questions during its normal opening hours; staff should not invent a seat map while the room is unassigned.",
            "Write one compact paragraph for ticket holders. Cover all four items: (1) the affected performance's time and venue change; (2) how current tickets and seating will work; (3) the separate access-session schedule; and (4) the correction's publication time and channels, plus the refund rule.",
            "A complete answer states the Saturday 14:30 move from Main Hall to Studio B, confirms that current tickets remain valid with unassigned seats, keeps the 13:45 audio-description session in Main Hall, and names the 10:00 website and box-office correction while saying refunds are not being issued for the room change. Keep it to one compact paragraph and do not imply a schedule change to the access session.",
        ),
        (
            "en_subtitle_release_note",
            "en",
            "CaptionBench 2.7: editor release note review",
            "The documentation editor has a release note draft for a desktop captioning tool used by small film festivals. A reviewer found that the draft makes an optional cache sound like required project data and implies that merely opening a project will rewrite every timecode. The engineering note is more limited: format support was expanded, a conversion action was added, and compatibility was retained for the prior project version. The public note should tell editors what they can do and what will remain untouched unless they choose the new action. It should avoid internal implementation names that do not help a user decide whether to upgrade.",
            (
                "CaptionBench 2.7 imports WebVTT files and exports either SRT or WebVTT.",
                "Frame-rate conversion changes cue times only after the user selects Convert; opening a project does not apply it.",
                "Projects created in 2.6 remain editable in 2.7 and retain their original frame rate.",
                "The waveform cache is optional and can be rebuilt; it is not subtitle text or timing data.",
            ),
            "The team tested the upgrade with projects saved at 24, 25, and 30 frames per second. In each case, the old project opened and displayed its existing cues before any conversion control was used. The conversion dialog previews the target rate and asks the editor to confirm; the dialog is not shown during ordinary file opening. The export menu offers two destinations, while import recognizes the two documented interchange formats. A third-party plug-in mentioned in an internal issue is still experimental and does not belong in the release note. The waveform cache stores a rendered visual aid for faster scrolling; deleting it does not remove the source audio, words, cue boundaries, or exported caption file. On first launch after upgrading, the cache may be absent and the editor can regenerate it from the media already linked to the project. The documentation team prefers “rebuild” to “restore” because no user-authored content is recovered from that cache. Some festival teams archive projects on read-only drives, so the note should not suggest that an upgrade writes changes before the editor saves. A support ticket asked whether conversion can be undone; the feature page explains that users should keep a copy before confirming a conversion, but this release note is not a full workflow guide. Another ticket used “subtitles” and “captions” interchangeably; the product uses “captions” in its interface, but the file formats remain the same regardless of the film’s language. The release is scheduled for the first Monday in June, though the exact hour depends on the app store review queue. A changelog entry for keyboard shortcuts is awaiting translation and should not be folded into this correction. The editor asked that the final paragraph be useful even when detached from the rest of the release page, and that it distinguish an available option from an automatic migration.",
            "Write one compact paragraph and cover all four items: (1) which interchange formats can be opened and saved; (2) whether frame-rate conversion happens without an explicit action; (3) how projects from the prior release behave when opened; and (4) what the waveform cache contains and whether it is required.",
            "A complete note names WebVTT import and SRT or WebVTT export, says conversion changes cue times only after the user selects Convert, preserves editability and original frame rate for 2.6 projects, and describes the waveform cache as optional and rebuildable rather than caption content. Keep the explanation user-facing and do not imply automatic conversion on open.",
        ),
        (
            "en_print_studio_booking_policy",
            "en",
            "Common Press cooperative: booking rule clarification",
            "The studio coordinator is revising a web page after members read the old booking note in two different ways. Some thought a reservation could cover a whole afternoon, while others assumed the walk-in queue could use either press without an orientation. The board approved a clearer rule for the large etching press, the small proofing press, cancellation timing, and materials left behind. The coordinator wants a concise explanation that separates booking rights from safety supervision and states the fee boundary plainly. The note is for members, visiting instructors, and the volunteer monitor who opens the room.",
            (
                "The large press is reserved in 90-minute blocks, with a reservation made at least one day in advance.",
                "Each member may hold one future booking at a time and must cancel at least two hours before it begins.",
                "Walk-ins may use the small proofing press only after the monitor records their safety briefing.",
                "Unused ink and paper remain studio supplies, and the booking fee is not refundable once a session has begun.",
            ),
            "The large press is shared by painters who bring plates of different sizes, so the reservation form asks for a rough plate dimension and the preferred block. The monitor checks the day sheet before opening the cabinet; the sheet is the authority for who has the press, while the online calendar is only a planning view. Members can book a second session after the first one has taken place, but the board wanted to avoid one account holding several distant dates while other people wait. The coordinator proposed a weekly lottery, yet the board retained the simple first-available calendar because the volunteer team cannot administer a lottery reliably. A 90-minute booking includes setup and cleanup, not 90 minutes of uninterrupted rolling time. If a person arrives late, the end time does not move, since the next member may already be waiting. The proofing press is smaller and does not need a calendar slot, but the monitor must give a brief orientation and record that it occurred before a walk-in uses it. This log is a local studio record, not a certificate of skill for other equipment. The ink cupboard has labeled communal jars and a tray for personal materials; anything left in the personal tray is removed at month end if it has no owner label. The policy covers only unopened communal ink and ordinary paper stock when it says unused supplies stay with the studio; members should take their own plates and tools home. Cleaning rags and solvent are handled under a separate room procedure, which is being reviewed next quarter. The board asked the coordinator not to say that unused materials are forfeited, because the supplies were never included in a member’s booking fee. The fee covers access to the room and press for the booked period. Once the session starts, the fee supports the staffing and room costs even if the member chooses to stop early. A cancellation submitted through the form records its timestamp, while a verbal message to another member does not change the calendar. The monitor can help a person submit a cancellation but cannot waive the two-hour cutoff.",
            "Write one compact paragraph and cover all four items: (1) the large press's booking block and advance notice; (2) the number of future bookings and cancellation cutoff; (3) the walk-in requirement for the small press; and (4) who keeps unused supplies and when the fee can be refunded.",
            "A complete explanation says that the large press is booked in 90-minute blocks at least one day in advance, gives the one-future-booking limit and two-hour cancellation cutoff, states that a walk-in needs a monitor-recorded briefing to use the small press, and explains that unused ink and paper stay with the studio while the fee becomes nonrefundable after a session starts. Keep the distinction between supplies and the fee clear.",
        ),
        (
            "en_architecture_walk_route",
            "en",
            "Old Foundry District: Thursday walking tour notice",
            "The heritage office must correct a route card for tours of the Old Foundry District. A conservation crew will work on masonry along the east arcade, and the route team has approved a temporary canal-side detour for one departure. An early draft mistakenly applies the detour to every tour and tells guests to exchange their reservations. The office wants a short notice that distinguishes the affected time from the later departure and makes clear that guests do not have to repeat the booking process. It should describe the route simply enough for a printed card at the visitor desk.",
            (
                "The east arcade is closed for stonework from 09:00 to 15:00 on Thursday.",
                "Thursday’s 11:00 tour starts at the courtyard map and follows the canal-side path instead of the east arcade.",
                "The 16:00 tour keeps its normal entrance and route.",
                "All existing reservations remain valid; guests need no surcharge or rebooking.",
            ),
            "The morning crew will place temporary fencing from the gate beside the old weigh house to the covered passage. Their work order covers pointing and a small replacement of chipped stone; it does not close the courtyard or visitor desk. The 11:00 guide has walked the canal-side route and confirmed that it returns to the same final stop, although it adds roughly six minutes. The route avoids a narrow delivery lane that the guide does not want visitors to use. The courtyard map is a recognizable meeting point beside the ticket window, and the desk can direct late arrivals there until the tour begins. The 16:00 guide starts from the usual east entrance because the contractor expects to clear the fencing by 15:00; the office will check the gate before that group gathers. That inspection is part of the day’s routine and is not a reason for guests to call and ask whether their reservations still exist. The heritage office has no replacement ticket stock for this route change and does not want the online form to create duplicate entries. If the work crew reports a delay, the site lead will update the visitor desk and decide whether another route is needed. No such delay has been approved at the time of this notice. The café’s delivery hours are also listed on the route card, but they do not affect the tour entrance. A group arriving by coach asked to meet at the parking lay-by; the office declined because the guide needs to count the group at the courtyard map before departure. The route description must not describe the canal path as a permanent accessible entrance, since it is a temporary walking line and its surface can be wet after rain. A separate access guide describes step-free approaches and can be requested at the desk. The current notice should stick to Thursday’s tour arrangements and not copy that guide’s instructions. The printer can fit a paragraph of about four lines on the card, and the office would rather use clear time labels than a long explanation of the construction method.",
            "Write one compact paragraph and cover all four items: (1) the location and duration of the work closure; (2) the meeting point and alternate route for the affected departure; (3) what changes for the later tour; and (4) whether reservations, extra costs, or rebooking are affected.",
            "A complete notice limits the closure to the east arcade from 09:00 to 15:00 Thursday, sends the 11:00 group from the courtyard map along the canal-side detour, leaves the 16:00 tour on its normal entrance and route, and confirms that reservations remain valid without extra cost or rebooking. Use one compact paragraph and do not generalize the detour to all departures.",
        ),
        (
            "ru_ceramics_fair_notice",
            "ru",
            "Гончарная ярмарка «Тихий двор»: исправление объявления",
            "Координатор ярмарки готовит исправленное объявление для мастерских и сайта. В прошлой версии дедлайн был указан как дата отправки посылки, а не как время приёма электронных заявок; из-за этого участники по-разному поняли, когда им нужно закончить оформление. Оргкомитет согласовал точный срок, перечень материалов и день, когда сообщит результаты отбора. Новая заметка должна быть доброжелательной и короткой, но не обещать место каждому, кто подал заявку. Её будут читать и мастера, которые уже участвовали, и люди, впервые увидевшие ярмарку.",
            (
                "Приём заявок на гончарную ярмарку заканчивается 18 мая в 17:00.",
                "К заявке прикладывают три фотографии готовой работы и указывают размеры упаковки.",
                "Организаторы сообщают о предоставлении места до 24 мая; отправленная заявка не означает автоматического отбора.",
                "Исправленное объявление размещают на сайте ярмарки и на стенде мастерской; регистрационный сбор не возвращают.",
            ),
            "В этом году площадка находится во внутреннем дворе бывшей типографии. Столы расставят вдоль северной стены, а проход посередине оставят свободным для посетителей и тележек организаторов. У каждого выбранного мастера будет один стол размером 120 на 60 сантиметров; просьба о большем месте рассматривается отдельно, но не входит в эту поправку к объявлению. В заявке есть поле для названия мастерской и контактного адреса, а фотографии нужны комиссии, чтобы заранее понять размер и вид готовых изделий. Комиссия попросила показывать уже завершённую работу, а не рисунок будущей серии и не чужую фотографию с выставки. Участник может приложить снимки с телефона, если предмет хорошо виден и на фотографии нет водяного знака магазина. Размер упаковки нужен хозяйственной группе для планирования разгрузочной зоны, но он не означает, что организаторы предоставят коробку нужного размера. Отправлять изделия до сообщения о результате нельзя: склад ярмарки откроют только накануне монтажа, и ранние посылки могут не попасть в перечень. В прежнем объявлении было сказано «место подтверждается после регистрации», что несколько читателей приняли за гарантию. Правление попросило заменить эту фразу, поскольку комиссия сначала проверяет заявки, а затем распределяет ограниченное число столов. Отказ также сообщат отдельно, чтобы участник не ориентировался только на отсутствие письма. Сотрудник мастерской не принимает бумажные формы и не может устно пообещать участие. За технические вопросы отвечает координатор, но окончательное решение о месте принимает комиссия из трёх организаторов. Сбор покрывает печать схемы и подготовку площадки; его берут при подаче и не возвращают после регистрации. Если ярмарка отменится по решению владельца двора, правление рассмотрит порядок возврата отдельным объявлением. Пока такой отмены нет. Обновлённый текст следует поставить на сайт и распечатать для стенда мастерской, где висит старый вариант. Листовку у входа в соседнюю библиотеку заменят позднее, когда туда приедет волонтёр с новой пачкой.",
            "Напишите один короткий абзац и охватите все четыре пункта: (1) срок подачи заявки; (2) состав нужных материалов; (3) когда сообщат решение и означает ли подача гарантированный отбор; (4) где опубликуют исправление и что произойдёт со сбором.",
            "Полный ответ называет срок 18 мая, 17:00, три фотографии готового изделия и размеры упаковки, сообщение о решении до 24 мая без гарантии отбора, а также оба места публикации исправления и невозврат регистрационного сбора. Сохраните краткий формат и не обещайте участнику стол до решения комиссии.",
        ),
        (
            "ru_observatory_visit_change",
            "ru",
            "Обсерватория на Сосновом мысу: изменение вечернего расписания",
            "Администратор обсерватории просит исправить расписание на пятницу. Монтажники временно занимают часть коридора у купола, поэтому вечерний просмотр звёздного неба начнётся позже. Редактор старой таблички перенёс заодно и дневной показ макета, а в кассе стали спрашивать, нужно ли менять билеты. Руководитель смены подтвердил, что затронут только один вечерний сеанс. Уведомление должно ясно развести время сбора и время дневной программы, чтобы посетители приехали к правильным воротам и не оформляли лишнюю регистрацию.",
            (
                "В пятницу вечерний сеанс начинается в 20:40 вместо 20:00.",
                "Группа собирается у западных ворот, а вход в купол остаётся по действующим билетам.",
                "Показ в зале с макетом в 19:15 проходит по обычному расписанию.",
                "Билеты действуют на перенесённый сеанс; доплата и повторная регистрация не требуются.",
            ),
            "Вечерняя программа включает короткое вступление в зале, затем переход к куполу и наблюдение через телескопы по очереди. Задержка относится к началу всего вечернего сеанса, а не только к запуску первого телескопа. Посетителей просят прийти к западным воротам за десять минут до времени начала, чтобы дежурный успел сверить билеты и провести группу по открытому коридору. Это обычная просьба о своевременном прибытии, а не требование заранее зарегистрироваться в новой форме. Дневной показ в зале с макетом посвящён истории приборов и проходит отдельно от вечернего сеанса. Ведущий этого показа подтвердил прежнее начало и не просил менять состав группы. Одна туристическая фирма уже разослала своим клиентам старую табличку; администратор попросит её отправить исправление тем же списком адресатов. Касса может проверить билет по номеру заказа, но у посетителя нет обязанности получать новый документ, если старый билет на пятницу уже выписан. Система бронирования не позволяет провести повторную регистрацию поверх действующего заказа, поэтому в уведомлении не следует предлагать «перезаписаться на новое время». Если человек не может прийти позже, касса разъяснит обычные условия возврата по правилам площадки; отдельного автоматического возврата из-за сдвига начала не утверждали. Программа наблюдений зависит от погоды, но это не меняет времени сбора и не даёт оснований заранее отменять сеанс. Руководитель ночной смены проверит коридор перед запуском группы и поставит указатель у ворот. На северном входе сохраняется прежний режим для сотрудников и поставок, он не предназначен для посетителей. Кафе рядом с парковкой закроется в 21:00, однако это расписание арендатора не относится к работе обсерватории. Для краткой поправки достаточно времени, места сбора и правил действующего билета; внутренние детали монтажа можно не включать.",
            "Напишите один компактный абзац и охватите все четыре пункта: (1) новое время вечернего сеанса; (2) место сбора и порядок входа в купол; (3) что происходит с дневным показом макета; (4) действуют ли билеты и нужны ли доплата или новая регистрация.",
            "Полный ответ переносит только пятничный вечерний сеанс на 20:40, назначает сбор у западных ворот и сохраняет вход в купол по действующему билету, оставляет показ макета в 19:15 без изменений и подтверждает отсутствие доплаты и повторной регистрации. Не переносите дневную программу вместе с вечерней.",
        ),
        (
            "ru_library_room_policy",
            "ru",
            "Библиотека «Маяк»: разъяснение правил малого зала",
            "Заведующая библиотекой обновляет страницу аренды малого зала после нескольких накладок в расписании. В старом тексте не было сказано, сколько заранее нужна заявка и сколько будущих встреч может держать одна организация. Кроме того, часть арендаторов считала, что позднее начало автоматически продлевает время закрытия. Новая формулировка должна объяснить обычную бронь, предел по количеству, фиксированное закрытие и разные условия отмены. Правило касается только малого зала и не меняет порядок работы читального пространства.",
            (
                "Малый зал нужно бронировать не позднее чем за два рабочих дня.",
                "Одна организация может одновременно держать не больше двух будущих броней.",
                "В любой день зал закрывается в 20:30, даже если мероприятие началось позже.",
                "При отмене не позднее чем за сутки сбор не удерживают; при более поздней отмене списывают половину сбора.",
            ),
            "Зал рассчитан на 24 сидячих места и используется для встреч соседских объединений, мастер-классов и небольших презентаций. Заявку проверяет сотрудник расписания, а подтверждённой считается только запись в общей календарной системе после получения письма. Черновик формы с выбранным временем не удерживает слот, пока сотрудник не подтвердил его. Для указания цели мероприятия достаточно короткого названия и числа участников; список фамилий в заявке не нужен. Библиотека не предоставляет проектор автоматически, поэтому организатор отдельно отмечает эту просьбу и получает ответ о наличии оборудования. Эти детали не меняют срок бронирования и не дают права задерживать закрытие здания. Персонал начинает складывать стулья после окончания встречи, но если посетители задержались, зал всё равно должен быть освобождён к 20:30. Организации, которым требуется более позднее окончание, должны выбирать другую площадку, а не рассчитывать на устное разрешение дежурного. Ограничение в две будущие брони задумано для одновременного планирования мероприятий, а не как годовой лимит: когда одна встреча прошла, организация может подать следующую заявку. Система показывает только подтверждённые слоты и не скрывает заявку, находящуюся на проверке. Если две организации выбрали одно время, сотрудник связывается с ними до подтверждения одной из заявок. Отмену следует внести в форму либо отправить с адреса организации, чтобы отметка попала в календарь. Телефонный разговор полезен для предупреждения сотрудника, но сам по себе не меняет запись. Сбор покрывает подготовку комнаты и работу техника по открытию; библиотека удерживает половину суммы при отмене менее чем за 24 часа, потому что слот часто уже нельзя предложить другой группе. При отмене минимум за сутки сбор не удерживается. Срок измеряется от начала забронированного времени, а не от открытия библиотеки. Если мероприятие перенесли на другой день, это считается отменой исходной брони и новой заявкой, поэтому организатору нужно дождаться подтверждения второго времени. В расписании будут отмечены праздники, когда библиотека закрыта, но общая формулировка страницы остаётся действующей для обычных рабочих дней.",
            "Напишите один компактный абзац и охватите все четыре пункта: (1) насколько заранее подают заявку; (2) сколько будущих заявок может одновременно держать одна организация; (3) время закрытия при позднем начале; (4) условия отмены и удержания сбора.",
            "Полный ответ указывает срок подачи в два рабочих дня, максимум две будущие брони на организацию, обязательное освобождение зала к 20:30 независимо от позднего начала, а также отсутствие удержания при отмене за сутки и удержание половины сбора при более поздней отмене. Разъясните правило без расширения его на другие помещения библиотеки.",
        ),
        (
            "ru_caption_editor_release",
            "ru",
            "ТитрМастер 4.1: правка заметки о выпуске",
            "Редактор справки готовит заметку о новой версии программы для монтажа субтитров. В черновике сказано, что программа сама исправляет слишком длинные строки, конвертирует проекты при первом открытии и сохраняет резервную копию рядом с каждым файлом. Команда разработки попросила не обещать автоматических изменений: добавлены форматы, предупреждение о длине строки и более мягкая совместимость с предыдущей версией. Пользователям нужно понять, что именно доступно и где окажется созданная ими копия, если они сами её запросят.",
            (
                "Версия 4.1 открывает файлы SRT и WebVTT и сохраняет результат в обоих форматах.",
                "Проверка длины строки только показывает предупреждение и не переписывает текст автоматически.",
                "Проекты версии 4.0 открываются без конвертации и сохраняют исходные временные метки.",
                "Резервная копия создаётся только по команде пользователя и остаётся в выбранной им папке.",
            ),
            "Проверка интерфейса проводилась на проектах, где были короткие реплики, длинные строки и подписи с несколькими временными метками. Предупреждение появляется рядом со строкой, которая превышает рекомендованную ширину, но пользователь сам решает, сокращать текст или оставить его. Программа не удаляет слова и не разбивает строку на новую подпись без отдельного редактирования. При сохранении можно выбрать формат SRT или WebVTT из обычного меню. Открытие файла старого проекта не вызывает диалог миграции, а существующие временные метки остаются такими, какими были сохранены в предыдущей версии. Редактор может вручную изменить их после открытия, но это отдельное действие пользователя. Команда поддержки просила не называть проверку длины «автоисправлением», потому что в интерфейсе ничего не меняется до правки. Опция резервного копирования находится в меню проекта; после нажатия пользователь выбирает папку и видит имя будущего файла перед подтверждением. Программа не делает копию по расписанию и не выбирает папку сама. Если проект хранится на общем диске, человеку следует проверить права доступа самостоятельно; заметка о выпуске не должна обещать сетевую синхронизацию или совместное редактирование. Внутренний тест также проверял импорт старых файлов с нестандартными названиями дорожек, но это не было отдельным изменением версии и не попало в публичный список. Переводчики попросили оставить аббревиатуры форматов латиницей, как в меню программы. Один пользователь предложил назвать новую версию «полностью совместимой со всеми редакторами», однако такого сравнения команда не проводила. Текст можно ограничить четырьмя проверенными фактами, чтобы не превращать заметку в инструкцию по монтажу. Новая справочная страница с примерами появится позже, поэтому сейчас не нужно ссылаться на неё как на уже готовую. Редактор просит, чтобы предупреждение воспринималось как подсказка для проверки, а не как блокировка публикации проекта.",
            "Напишите один компактный абзац и охватите все четыре условия: (1) поддерживаемые форматы; (2) действие проверки длины строки; (3) совместимость со старыми проектами и их временными метками; (4) когда и где создаётся резервная копия.",
            "Полная заметка называет импорт и сохранение SRT и WebVTT, говорит, что предупреждение о длине строки не переписывает текст, сохраняет открытие проектов 4.0 без конвертации и с исходными метками времени, а также сообщает о резервной копии только по команде пользователя в выбранной папке. Не приписывайте программе автоматическую правку или автоматический бэкап.",
        ),
    ]

    result: list[dict[str, object]] = []
    for task_id, language, title, opening, evidence, context, question, rubric in definitions:
        prompt = _packet(title, opening, evidence, context, _archive_tail(tokenizer, task_id, language), question)
        if not tokenizer.encode(prompt).ids:
            raise ValueError(f"empty prompt for {task_id}")
        result.append(
            {
                "id": task_id,
                "family": "prose",
                "language": language,
                "prompt": prompt,
                "kind": "rubric",
                "expected": rubric,
                "evidence": list(evidence),
                "max_new": 192,
            }
        )
    return result
