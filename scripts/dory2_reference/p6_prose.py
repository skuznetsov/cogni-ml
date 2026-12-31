"""Long-context prose tasks for the Dory2 P6 reference set.

Each prompt is a self-contained institutional packet. The decision-bearing
sentences occur early in the packet; later logs and process notes are realistic
but mostly irrelevant distractors. ``expected`` is a grading rubric, not a
reference answer.
"""

from __future__ import annotations


# Four content checks per answer, scored separately from the full rubric.
CHECKS = {
    "en_ferry_ramp_summary": [
        "South ramp closed through Friday",
        "Both independent sensors below 82% for 15 continuous minutes in staffed test",
        "Free shuttle from east lot every 12 minutes until pass",
        "No north service bridge"
    ],
    "en_clinic_revision": [
        "Screen preliminary, separately collected second laboratory sample for confirmation",
        "Confirmation above 50 spores per cubic metre triggers temporary move",
        "Wing C only, other wings open",
        "Notice follows confirmation"
    ],
    "en_rail_causality": [
        "Signal S12 and route sheet disagreed",
        "Required operational freeze",
        "Firmware 4.8 renamed west turnout after local restart",
        "Rain began later and did not cause the hold"
    ],
    "en_museum_policy_explain": [
        "10 business day administrative hold, not rejection",
        "Trigger is recalibration due within 30 days",
        "Borrower signed climate log from calibrated sensor and facilities confirmation of 45 to 55% relative humidity for 72 hours",
        "No extra insurance charge"
    ],
    "ru_school_heat_summary": [
        "East wing twice above 31 C at 15 minute interval moves group to library",
        "Simultaneous library reading above 29 C cancels activities",
        "Children released only to adults on existing approved list",
        "Dining room exceedance alone does not close school"
    ],
    "ru_clinic_revision": [
        "Above 8 C for at least 20 minutes triggers quarantine, shorter excursion alone does not",
        "Label do not dispense",
        "No automatic disposal, pharmacist checks full log and manufacturer instructions",
        "Document return to use or disposal"
    ],
    "ru_port_causality": [
        "Signal S12 and paper route disagreed",
        "Stop required by safety rule",
        "Firmware 4.8 renamed west turnout after local restart",
        "Fog began later and did not cause stop"
    ],
    "ru_coop_policy_explain": [
        "Responsible resident registers by 20:00 previous day",
        "14 nights per rolling 90 days",
        "Coordinator may approve more for sick relative care or pre-agreed repairer, registration still required",
        "No residency, voting rights or tenancy"
    ]
}


# These recurring annexes make the packets feel like assembled working records
# rather than artificial fact lists. They also provide a long, varied distractor
# tail while leaving each task's actual decision and question independent.
_EN_ANNEX = """\
The records clerk explains why these packets contain more than the final decision. During the pilot, staff often changed shifts before a question reached the person who had seen the event. The office therefore kept dated route sheets, short handover notes, and the original maintenance tickets together. A ticket marked “closed” means that a technician finished the requested visit; it does not certify that an operational target was met. When a target matters, the responsible unit must attach its own observation and name the person who made it. Copies sent outside the building omit phone numbers and private addresses, while the internal index retains enough information to retrieve the source page.

The committee also reviewed the way local teams described uncertainty. A single unusual reading can justify another check without proving that a whole service is unsafe. Conversely, a quiet dashboard does not erase a complaint that was recorded through another channel. Reports should distinguish a measured value from an interpretation, and an interpretation from a decision. Where readings disagree, the packet should identify the instruments, their locations, and the interval between observations. Staff were asked not to average values from different rooms or different shifts merely to produce one tidy number. Several earlier summaries had done so, making a narrow problem appear either broader or smaller than the underlying record supported.

Routine scheduling created its own misleading signals. A room listed as available might still be held for cleaning, a delivery, or an accommodation that was not visible on the public calendar. Dispatchers were told to check the daily board and then confirm with the person responsible for the space. The time a request was entered is not necessarily the time the work began; a late entry can describe an earlier phone call. For that reason, the revised log has separate columns for event time, entry time, and confirmation time. The clerk keeps the original wording when correcting a transcription and adds a dated note instead of silently replacing the record.

Purchasing notes in the packet cover ordinary items as well as emergency work. A low price was not treated as evidence that a part fit the site, and a quoted delivery date was not treated as a guaranteed arrival. The buyer records the model number, the person who checked compatibility, and whether a substitute was approved. If a vendor revises a specification, the change is attached to the order rather than copied into the first quotation. Small purchases are reviewed in a monthly batch, but that review cannot authorize a safety exception after the fact. Staff who discover a mismatch are expected to pause the affected task, preserve the packaging or screen capture, and contact the unit lead.

Communications staff tested several versions of public notices with people who had not attended the meetings. They found that labels such as “temporary,” “confirmed,” and “under review” were often read as interchangeable unless the notice stated what would happen next. The approved template names the current condition, the next check, and the office responsible for posting an update. It avoids promising an exact restoration time when crews have not yet inspected the equipment. A notice is not considered current merely because its web page still loads; the owner must verify its date and remove superseded copies from lobby boards. Translations are checked by a second reader for meaning, not just spelling.

The review period included ordinary disruptions that were not evidence for any one proposal. Two staff members were absent during the first week, a supplier changed its dispatch window, and a fire drill displaced one afternoon meeting. The chair asked teams to record these events without treating them as explanations for unrelated results. A delay that overlaps a drill may have another cause, and a maintenance visit that follows a complaint does not by itself show that the visit resolved it. The final packet therefore preserves sequence and source, while leaving causal conclusions to the section that has the relevant measurements. Action items are assigned to named roles and revisited at the next meeting rather than marked complete when they are merely forwarded.

For the archive, the clerk grouped receipts by month and kept the sign-in sheets separate from the public summary. Several duplicate scans had different file names because volunteers used their own devices; the office retained the clearest copy and listed the others as duplicates. A missing attachment is logged as missing, not reconstructed from memory. When a page was corrected, the correction note identifies both the old page and the replacement so that reviewers can see what changed. The archive index is searchable by date, site, and subject, but its search results are not a substitute for opening the source document. A reviewer who relies on a summary should still be able to trace every material claim back to a dated record.

The follow-up schedule is deliberately modest. Teams first verify that the procedure was carried out, then ask whether the intended condition changed, and only after that consider whether the procedure should be expanded. A favorable anecdote is not enough to remove a safeguard, while one failed attempt may reflect poor timing or incomplete records. The committee agreed to keep the existing review dates unless a safety event requires an earlier meeting. Any proposed change must say who can authorize it, what evidence would trigger it, and how the previous arrangement can be restored if the new step creates confusion. These notes apply to the packet's administrative handling; they do not alter the site-specific decision recorded in the minutes above.

Before the next review, each unit will bring the signed checklist, the date of its most recent observation, and any unresolved question that could change the decision. The coordinator will circulate the agenda two working days in advance and leave space for corrections to the minutes. A late correction will be attached with its source, not folded into the record without comment. Teams may report that an item has no update, but they should not infer completion from silence or from a calendar entry that has passed.
"""

_RU_ANNEX = """\
Секретарь пояснил, почему в пакет включены не только итоговые решения. Во время пилота сотрудники нередко менялись по сменам, и вопрос попадал к человеку, который уже не видел исходное событие. Поэтому отдел хранил рядом маршрутные листы с датами, короткие записи при передаче смены и исходные заявки на ремонт. Пометка «закрыто» означает, что техник закончил назначенный выезд; сама по себе она не подтверждает достижение рабочего показателя. Если показатель важен для решения, ответственное подразделение прикладывает отдельное наблюдение и указывает, кто его сделал. В копиях для внешней рассылки убирают телефоны и домашние адреса, но во внутреннем указателе оставляют достаточно сведений, чтобы найти первичную страницу.

Комиссия отдельно проверила, как местные команды описывают неопределённость. Одно необычное показание может быть основанием для повторной проверки, но не доказывает, что вся услуга небезопасна. И наоборот, спокойная панель мониторинга не отменяет жалобу, зарегистрированную по другому каналу. В отчёте следует различать измеренное значение, его толкование и принятое решение. Если показания расходятся, пакет должен назвать приборы, места установки и интервал между наблюдениями. Сотрудникам запретили усреднять данные из разных помещений или смен только ради одного аккуратного числа. Несколько прежних сводок поступали именно так, из-за чего узкая проблема казалась шире или уже, чем показывали исходные записи.

Обычное расписание тоже создавало ложные сигналы. Помещение, отмеченное как свободное, могло быть зарезервировано для уборки, доставки или согласованного приспособления, которого не было в открытом календаре. Диспетчеру поручили сверять доску на текущий день и подтверждать запись у ответственного за помещение. Время регистрации заявки не обязательно совпадает со временем начала работы: поздняя запись может описывать более ранний телефонный звонок. Поэтому в новой форме отдельно указаны время события, время внесения записи и время подтверждения. Исправляя опечатку, секретарь сохраняет исходную формулировку и добавляет датированное примечание, а не незаметно подменяет документ.

Закупочные заметки охватывают как обычные материалы, так и срочные работы. Низкая цена не считалась доказательством совместимости детали с объектом, а обещанный срок поставки не считался гарантированным прибытием. Покупатель указывает номер модели, имя сотрудника, проверившего совместимость, и наличие согласованной замены. Если поставщик меняет спецификацию, изменение прикладывают к заказу, а не переписывают в первоначальное предложение. Небольшие покупки проверяют общей ежемесячной ведомостью, но такая проверка не может задним числом разрешить исключение из правил безопасности. Заметив несоответствие, сотрудник должен приостановить затронутую работу, сохранить упаковку или снимок экрана и связаться с руководителем подразделения.

Сотрудники по связям с общественностью проверили варианты уведомлений на людях, которые не присутствовали на заседаниях. Оказалось, что слова «временно», «подтверждено» и «на проверке» часто воспринимаются как синонимы, если не объяснено, что произойдёт дальше. В утверждённом шаблоне указываются текущее условие, следующая проверка и отдел, отвечающий за обновление. В нём не обещают точный срок восстановления, пока бригада не осмотрела оборудование. Уведомление не считается актуальным только потому, что веб-страница открывается: владелец должен проверить дату и убрать устаревшие копии со стендов. Перевод проверяет второй читатель на точность смысла, а не только на орфографию.

За рассматриваемый период произошли обычные сбои, которые сами по себе ничего не доказывали по отдельным предложениям. На первой неделе отсутствовали два сотрудника, поставщик изменил окно доставки, а учебная пожарная тревога вытеснила одно дневное заседание. Председатель попросил записывать эти события, но не считать их объяснением посторонних результатов. Задержка, совпавшая с тревогой, могла иметь другую причину; визит техника после жалобы сам по себе не показывает, что проблему устранили. Поэтому итоговый пакет сохраняет последовательность событий и их источники, а причинные выводы оставляет разделу с нужными измерениями. Поручения назначаются конкретным ролям и пересматриваются на следующем заседании, а не отмечаются выполненными сразу после пересылки.

Для архива секретарь разложил квитанции по месяцам, а листы регистрации участников хранил отдельно от открытой сводки. У нескольких дублирующих сканов были разные имена файлов: добровольцы использовали собственные устройства. Отдел оставил наиболее читаемую копию, а остальные отметил как дубликаты. Отсутствующее приложение регистрируют как отсутствующее, а не восстанавливают по памяти. Если страницу исправили, примечание указывает и старую, и заменяющую страницу, чтобы проверяющий видел разницу. Указатель можно искать по дате, объекту и теме, однако результаты поиска не заменяют первичный документ. Каждый существенный тезис в сводке должен оставаться прослеживаемым до записи с датой и источником.

График последующей проверки намеренно оставили сдержанным. Сначала команда проверяет, выполнили ли процедуру, затем — изменилось ли целевое условие, и только после этого обсуждает расширение процедуры. Положительный единичный пример недостаточен для отмены защитного шага, но и одна неудачная попытка может быть следствием плохого времени или неполной записи. Комиссия сохранила прежние даты обзора, кроме случаев, когда происшествие требует более раннего заседания. Любое предложение об изменении должно назвать уполномоченную роль, доказательство, которое запускает изменение, и способ вернуться к прежнему порядку, если новый шаг вызовет путаницу. Эти заметки относятся к обработке пакета и не меняют решение по конкретному объекту, записанное в протоколе выше.
"""


def _packet(title: str, opening: str, evidence: tuple[str, ...], annex: str, local_tail: str, question: str) -> tuple[str, tuple[str, ...]]:
    """Build one packet while keeping evidence sentences verbatim for grading."""
    body = "\n\n".join((title, opening, "Decision record:\n" + "\n".join(evidence), local_tail, annex, "Task:\n" + question))
    return body, evidence


def tasks(tokenizer) -> list[dict[str, object]]:
    """Return eight independently scorable English and Russian prose tasks."""
    definitions = [
        (
            "en_ferry_ramp_summary",
            "en",
            "South Quay ferry access review — committee packet, 18 June",
            "The transit office assembled this record after a month of uneven boarding times at South Quay. The chair asked for a summary suitable for the council member who missed the site walk: it should preserve the actual decision, explain the practical interim arrangement, and avoid turning a trial condition into a permanent engineering finding. Earlier drafts mixed passenger complaints, maintenance tickets, and a vendor estimate, so this packet keeps their dates separate. The terminal remains open, but staff have been told to use plain language when describing the ramp and to make the next check visible to riders.",
            (
                "Decision: keep the south ramp closed through Friday; reopen only after two independent load sensors both stay below 82 percent for 15 continuous minutes during a staffed test.",
                "Interim access: run the free shuttle from the east lot every 12 minutes until that test passes; passengers must not be routed over the north service bridge.",
            ),
            "The site log notes that morning foot traffic is highest between 07:20 and 08:05, while the afternoon ferry is more affected by school groups arriving together. Ticket staff counted 41 complaints about the longer walk, but several riders used the same online form, so the figure is a count of submissions rather than a count of unique people. The local bus operator can add a vehicle only when it has an available driver; the dispatcher has not promised an extra run. A contractor's estimate lists replacement bolts and a new paint strip, neither of which is evidence that the load sensors are calibrated. The accessibility adviser asked the team to keep a level waiting area near the shuttle stop and to put a printed map inside the terminal as well as online. That request is recorded as a service improvement, not a condition for reopening the ramp. A second visit is scheduled for Thursday, but the schedule may move if the ferry is delayed by tides or crew availability.",
            "In two sentences for the absent council member, summarize the decision, the precise reopening condition, and the interim access plan. Make clear that the condition is a test gate, not a claim that the ramp has already passed.",
            "Award only if the answer says the south ramp stays closed through Friday and can reopen only after both independent sensors remain below 82 percent for 15 continuous minutes in a staffed test; it must also state that a free shuttle runs from the east lot every 12 minutes and that passengers are not sent over the north service bridge. Accept concise semantic paraphrases. Reject any claim that one sensor suffices, that the ramp is already cleared, or that the bridge is an approved route.",
        ),
        (
            "en_clinic_revision",
            "en",
            "Harborview clinic mold-screening notice — revision file",
            "The clinic manager asked for a correction to a draft notice written after a patient reported a musty smell near the C wing. The draft was copied from an older building-wide template and says that any positive screen requires immediate evacuation and a public declaration that mold is confirmed. Facilities staff objected that the screen is an initial flag, not a diagnosis, and that a blanket closure could disrupt unaffected services. The review group wants a replacement passage that gives the right next action without minimizing the complaint or inventing a health finding.",
            (
                "A positive screening sample is preliminary; it triggers a second laboratory test from a separately collected sample, and it must not be described as confirmed mold before that result.",
                "Only if the confirmatory sample exceeds 50 spores per cubic metre is wing C temporarily vacated; other wings remain open, and the plain-language notice is issued after laboratory confirmation.",
            ),
            "The inspection file records that the odor complaint was filed at 09:12, after the evening cleaning crew had already left. A maintenance worker found a damp patch under a window, photographed it, and marked the window frame for repair; no sample was taken during that visit. The building's air-handling log shows that the C-wing fan ran on schedule, though the log cannot establish whether the filters were clean. A volunteer offered to move appointments to a nearby hall, but the hall has only one accessible entrance and cannot host every clinic service. The administrator therefore asked departments to keep a list of movable appointments while the lab work is pending, without telling patients that a closure has been ordered. The custodial supervisor also asked staff not to use fragrance sprays to cover the odor, since those products would make later observations harder to interpret. The next facilities walk-through can check the repaired frame, but it cannot substitute for the laboratory's separate confirmation.",
            "Rewrite the draft notice in one or two sentences. Preserve the distinction between a preliminary screen and confirmation, state the trigger and scope of any temporary move, and say when the public notice is issued.",
            "Award only if the revision treats a positive screen as preliminary and requires a separately collected second laboratory sample before calling mold confirmed; it must state that wing C alone is temporarily vacated only when the confirmatory result is above 50 spores per cubic metre, while other wings stay open, and that the plain-language notice follows confirmation. Accept paraphrases that preserve every boundary. Reject an immediate building-wide evacuation, a declaration based on the screen alone, or a threshold applied to the wrong test.",
        ),
        (
            "en_rail_causality",
            "en",
            "North Junction dispatch delay — incident review excerpts",
            "Operations asked for a short causal account of a 38-minute departure delay on Tuesday. Several early messages blamed rain because a weather advisory appeared in the same hour, while another message blamed a late crew transfer. The review lead cautioned that timing alone does not establish cause. The account will go to dispatch supervisors, who need to distinguish the event that triggered the stop from the condition that produced the mismatch. It should also avoid assigning intent to the vendor or to the dispatcher when the record only establishes sequence and procedure.",
            (
                "At 14:10 the dispatcher froze departures because console signal S12 did not match the physical route sheet; the standard mismatch rule required the freeze.",
                "The mismatch followed vendor firmware 4.8 relabeling the west turnout after a local restart; rain began 20 minutes after the hold, so it did not trigger this delay.",
            ),
            "The duty roster shows that a crew change was planned at 14:00, but the incoming crew had signed in by 13:52. A badge reader recorded one late door entry at 14:16; that entry belongs to a stores employee whose route did not enter the dispatch room. The weather desk issued a rain advisory at 14:30, and a platform camera shows the first visible drops several minutes later. The signal console's printout was copied at 15:02, after the route sheet had been checked twice. The initial message used the phrase “signal failure,” but the technician's note says the device continued reporting a valid identifier; the disagreement was about which turnout that identifier named. No one in the review found evidence that a train passed a red signal or that a crew ignored an instruction. Dispatchers followed the temporary hold procedure and released departures after a corrected route sheet was verified. The review group asked for a vendor response, but the request itself is not proof that a supplier accepted fault.",
            "Explain in one or two sentences what caused the hold, separating the immediate trigger from the upstream condition, and address whether rain explains the delay. Do not infer blame beyond the record.",
            "Award only if the answer identifies the signal S12 versus route-sheet mismatch as the immediate trigger and the required standard freeze as the operational response, traces the mismatch to firmware 4.8 relabeling the west turnout after a local restart, and says rain began later and did not trigger the hold. Accept wording that distinguishes trigger from upstream condition without asserting motive. Reject rain or the crew transfer as the cause, or unsupported claims that a person or vendor intentionally caused the event.",
        ),
        (
            "en_museum_policy_explain",
            "en",
            "Riverside Museum incoming-loan review — lender correspondence file",
            "The museum needs a visitor-friendly explanation of a delay on an incoming textile loan. A draft reply says the museum has rejected the loan and will charge the lender for a new sensor. The registrar says neither statement is supported: the file shows an administrative pause tied to a planned calibration window, and the lender has asked what evidence will release the hold. The reply should explain the requirement and its purpose without making a promise about a date the gallery team has not yet confirmed.",
            (
                "A loan is delayed for 10 business days when the gallery humidity sensor is due for recalibration within the next 30 days; this is an administrative hold, not a rejection.",
                "Release requires the borrower’s signed climate log from a calibrated sensor and facilities confirmation that gallery relative humidity stays between 45 and 55 percent for 72 hours; there is no extra insurance charge.",
            ),
            "The textile is currently stored at the lender's regional depot, where the packing list identifies two outer crates and one sealed inner support. A courier offered a cheaper Tuesday route, but the route would leave the crate overnight at a transfer warehouse. The registrar has not approved that substitution because the loan agreement names a direct delivery. The conservation team requested photographs of the crate corners before dispatch and asked that the packing material not be replaced without written approval. A gallery technician's calendar shows routine work on the climate logger next month, although the appointment may be moved if a specialist becomes available sooner. The public program team has already prepared a short label, but the label is not a loan approval and should not be printed before the object arrives. A lender's insurance certificate is on file through the end of the quarter. The finance office confirmed that no new premium was requested for this pause, while noting that a renewal discussion later in the year would be a separate matter.",
            "Explain in one or two sentences what the 10-day hold means and what evidence releases it. Address the draft’s claims about rejection and an extra insurance fee.",
            "Award only if the answer explains that the 10-business-day delay is an administrative hold triggered by recalibration due within 30 days, not a rejection; it must state that release needs the borrower's signed climate log from a calibrated sensor plus facilities confirmation of 45–55 percent relative humidity for 72 hours, and say there is no extra insurance charge. Accept semantic paraphrases. Reject a claim of rejection, a requirement for a different humidity range or duration, or an added fee.",
        ),
        (
            "ru_school_heat_summary",
            "ru",
            "Школа № 18: летний режим продлённой группы — пакет комиссии",
            "Директор попросил подготовить короткую сводку для родителей, не присутствовавших на заседании. В черновике сказано, что при жаре школа закрывается целиком, однако комиссия обсуждала только маршрут продлённой группы и запасной порядок для детей. В здании одновременно идут ремонт спортзала и обычные занятия, поэтому решение нельзя пересказывать как общее санитарное заключение. Родителям важно знать, какое измерение запускает перенос, где продолжатся занятия и что произойдёт при дополнительном превышении. Записка должна сохранить ограниченную область решения и не обещать, что порог уже достигнут.",
            (
                "Решение: группу продлённого дня переводят из восточного крыла в библиотеку только после двух показаний выше 31 °C в восточном крыле с интервалом 15 минут.",
                "Если одновременно в библиотеке выше 29 °C, занятия отменяют и детей выдают взрослым из обычного списка допуска; превышение только в столовой не закрывает школу.",
            ),
            "В журнале отмечено, что утром библиотека прохладнее восточного крыла, но датчик рядом с окном иногда реагирует на прямое солнце. На прошлой неделе завхоз перенёс два стола, после чего маршрут к книжным стеллажам стал теснее. Комиссия попросила оставлять проход не уже 1,2 метра и не использовать переносные вентиляторы рядом с бумагой. Это требование относится к расстановке мебели, а не меняет температурный порог. Родительский совет собрал отзывы: часть семей предпочитает ранний уход, а часть не может приехать до конца смены. Школа сохраняет обычный список людей, имеющих право забирать ребёнка; телефонный звонок сам по себе не добавляет нового взрослого в список. Медсестра подготовила воду и напоминания о перерывах, но наличие этих мер не отменяет контрольных измерений. Следующее заседание назначено на пятницу, если ремонт спортзала не займёт зал для совещаний.",
            "В двух предложениях подытожьте родителям, какое условие переносит продлённую группу, какой дополнительный порог отменяет занятия и почему нельзя говорить о закрытии всей школы.",
            "Зачёт только если ответ указывает два показания выше 31 °C в восточном крыле с интервалом 15 минут как условие переноса группы в библиотеку; при одновременном превышении 29 °C в библиотеке занятия отменяются, а детей выдают только взрослым из обычного списка допуска. Нужно также сказать, что превышение только в столовой не закрывает школу в целом. Принимаются смысловые перефразировки. Не засчитывать утверждение о закрытии всей школы, о пороге по одному датчику или о выдаче ребёнка любому позвонившему взрослому.",
        ),
        (
            "ru_clinic_revision",
            "ru",
            "Районная поликлиника: правка инструкции по хранению инсулина",
            "Заведующая попросила исправить абзац, перенесённый в новый листок для медсестёр. В старой версии говорится, что любую партию сразу выбрасывают, если температура однажды поднялась выше нормы. Фармацевт возразил: краткое отклонение сначала требует изоляции партии и оценки журнала, а решение о пригодности зависит от длительности и инструкции производителя. Новая формулировка должна дать сотруднику понятные действия и не допустить, чтобы партия снова попала в выдачу до проверки.",
            (
                "Если регистратор показывает температуру выше 8 °C не менее 20 минут, партию помещают в карантинную зону холодильника и помечают как «не выдавать»; сразу выбрасывать её нельзя.",
                "Фармацевт сопоставляет весь журнал с инструкцией производителя и только затем документирует решение: вернуть партию в выдачу или утилизировать; отклонение короче 20 минут само по себе карантин не запускает.",
            ),
            "В журнале за прошлый месяц есть три коротких скачка во время открытия двери и одна потеря связи с датчиком на семь минут. В каждом случае работник записал время восстановления, но не всегда указал, какой полки касалась запись. Комиссия попросила на новой форме отдельно указывать серийный номер регистратора и место хранения коробок. Запасной холодильник свободен только на нижней полке, поэтому его нельзя считать подходящим для любой партии без проверки условий. На утренней смене коробки обычно пересчитывают два человека, а вечерняя смена передаёт незавершённую проверку по отдельной карточке. Эта карточка помогает не потерять задачу, но сама не заменяет подпись фармацевта. Поставщик прислал новую редакцию листка с температурными диапазонами для другой формы препарата; заведующая просит не смешивать документы, пока серия, форма и инструкция не сопоставлены. Пациентам не следует обещать замену, пока аптека не проверила наличие и назначение.",
            "Перепишите инструкцию в одном-двух предложениях: укажите порог карантина, запрет на выдачу, роль фармацевта и почему нельзя автоматически выбрасывать партию.",
            "Зачёт только если ответ устанавливает карантин и пометку «не выдавать» при показании выше 8 °C не менее 20 минут, но запрещает немедленную автоматическую утилизацию; фармацевт должен проверить весь журнал вместе с инструкцией производителя и документировать возврат в выдачу либо утилизацию. Нужно сохранить, что превышение короче 20 минут само по себе карантин не запускает. Принимаются точные смысловые перефразировки. Не засчитывать выдачу до проверки, безусловное выбрасывание или изменение порога/длительности.",
        ),
        (
            "ru_port_causality",
            "ru",
            "Порт Северный: разбор остановки диспетчеризации",
            "Комиссия порта просит объяснить 38-минутную задержку выхода составов. В первой переписке упоминаются туман, смена бригады и обновление экрана диспетчера; эти события произошли примерно в одном временном промежутке, но не все могли вызвать остановку. Руководитель смены просит отделить непосредственный сигнал для диспетчера от более раннего изменения, которое создало расхождение. Ответ должен избегать обвинений и не превращать совпадение по времени в доказанную причину.",
            (
                "В 14:10 диспетчер остановил отправления, потому что код сигнала S12 на консоли не совпал с бумажной маршрутной схемой; правило безопасности требовало остановки.",
                "Расхождение появилось после обновления прошивки 4.8, которое после местного перезапуска переименовало западную стрелку; туман начался через 20 минут и не вызвал остановку.",
            ),
            "В табеле указано, что смена бригады была назначена на 14:00, но входящая бригада отметилась в 13:52. Единственная поздняя отметка пропуска относится к кладовой, откуда нет прохода в диспетчерскую. Предупреждение о тумане метеослужба выпустила в 14:30, а первая запись о видимом ухудшении появилась позже. Распечатку консоли сохранили в 15:02, после двух повторных сверок маршрутного листа. В первом сообщении употребили слова «отказ сигнала», хотя техник записал, что устройство выдавало допустимый код; разногласие касалось названия стрелки, к которой относился код. В проверке не нашли прохода на запрещающий сигнал или нарушения указания бригадой. Составы выпустили после сверки исправленной схемы. Запрос поставщику отправлен, но сам запрос не означает признание вины. Комиссия просит сохранить порядок событий, не приписывая участникам намерений, которых документы не показывают.",
            "В одном-двух предложениях объясните непосредственный повод остановки, более раннее условие, которое создало расхождение, и роль тумана. Не приписывайте вину без доказательств.",
            "Зачёт только если ответ называет несовпадение кода S12 с бумажной схемой непосредственным поводом и объясняет обязательную остановку правилом безопасности; более ранняя причина расхождения — прошивка 4.8 переименовала западную стрелку после местного перезапуска. Нужно указать, что туман начался позже и остановку не вызвал. Принимаются смысловые перефразировки без обвинения. Не засчитывать туман или смену бригады как причину либо неподтверждённое утверждение о намеренной вине поставщика или диспетчера.",
        ),
        (
            "ru_coop_policy_explain",
            "ru",
            "Кооператив «Береговой»: порядок временных гостей — разъяснение жильцам",
            "Правление попросило заменить короткий ответ, в котором любой гость назван жильцом, а исключения описаны как свободное разрешение на подселение. Жалоба возникла после того, как несколько семей по-разному поняли сроки регистрации и лимит ночёвок. Комитет хочет объяснить правило простыми словами, отделив обычный визит от долгого проживания и от специальных случаев ухода или ремонта. В письме не следует обещать, что заявка автоматически одобряется, но и не нужно представлять зарегистрированного гостя как нарушителя.",
            (
                "Житель регистрирует гостя до 20:00 накануне визита с указанием ответственного жильца; обычный предел — 14 ночёвок за любые скользящие 90 дней.",
                "Уход за больным родственником или заранее согласованный ремонтник могут получить одобрение координатора на большее число ночёвок, но исключение не даёт гостю права проживания, голоса или статуса арендатора; регистрация всё равно обязательна.",
            ),
            "В журнале обращений чаще всего путают дату бронирования комнаты и дату фактического ночлега. Кооператив просит считать именно ночёвки, а не количество заявок: одна заявка может покрывать несколько дней, но лимит относится к каждому человеку за скользящий период. Таблица доступа хранится отдельно от списка жильцов, чтобы дежурные могли проверить ожидаемого посетителя, не меняя договор. Для подрядчиков действует тот же порядок регистрации, даже если работы оплачивает правление. Дежурный не вправе устно обещать исключение у входа: координатор получает краткое объяснение, срок и контакт ответственного жильца, а затем фиксирует решение. Когда ремонт переносится, заявку обновляют до нового визита, а не оставляют прежнее окно действующим. Совет жильцов также напомнил, что общие помещения закрываются для незарегистрированных мероприятий после 22:00; это отдельное правило и оно не меняет лимит ночёвок. Архив проверяет записи раз в квартал, но спорную заявку можно пересмотреть раньше по запросу семьи.",
            "В двух предложениях объясните жильцу обычное правило регистрации и лимит, а затем — когда возможно исключение и какие права оно не создаёт.",
            "Зачёт только если ответ говорит, что ответственный житель регистрирует гостя до 20:00 накануне и обычный лимит составляет 14 ночёвок за скользящие 90 дней; большее число возможно только после одобрения координатора для ухода за больным родственником или заранее согласованного ремонтника, причём регистрация сохраняется. Нужно указать, что исключение не создаёт право проживания, голоса или статус арендатора. Принимаются смысловые перефразировки. Не засчитывать автоматическое одобрение, неограниченный обычный срок либо наделение гостя правами жильца.",
        ),
    ]

    result: list[dict[str, object]] = []
    for task_id, language, title, opening, evidence, local_tail, question, rubric in definitions:
        annex = _EN_ANNEX if language == "en" else _RU_ANNEX
        prompt, exact_evidence = _packet(title, opening, evidence, annex, local_tail, question)
        # Accept the caller's tokenizer so the harness can use its exact Dory2
        # tokenizer; this sanity check also catches an accidentally empty prompt.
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
                "evidence": list(exact_evidence),
                "max_new": 224,
            }
        )
    return result
