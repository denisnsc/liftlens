package com.liftlens.app.domain.model

import java.util.Locale

enum class AppLanguage(val code: String) {
    EN("EN"),
    DE("DE"),
    RU("RU");

    companion object {
        fun fromCode(code: String?): AppLanguage =
            entries.firstOrNull { it.code.equals(code, ignoreCase = true) } ?: EN
    }
}

/**
 * Pure-Kotlin EN / DE / RU string catalog shared across UI, video HUD overlay,
 * biomechanics rule engine, Telegram sharing, and JVM unit tests.
 */
object AppStrings {

    fun liftTitle(lift: LiftType, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> when (lift) {
            LiftType.AUTO -> "Auto-detect"
            LiftType.SQUAT -> "Barbell Squat"
            LiftType.BENCH -> "Bench Press"
            LiftType.DEADLIFT -> "Deadlift"
        }
        AppLanguage.DE -> when (lift) {
            LiftType.AUTO -> "Automatisch"
            LiftType.SQUAT -> "Kniebeuge"
            LiftType.BENCH -> "Bankdrücken"
            LiftType.DEADLIFT -> "Kreuzheben"
        }
        AppLanguage.RU -> when (lift) {
            LiftType.AUTO -> "Автоопределение"
            LiftType.SQUAT -> "Присед со штангой"
            LiftType.BENCH -> "Жим лёжа"
            LiftType.DEADLIFT -> "Становая тяга"
        }
    }

    fun liftShort(lift: LiftType, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> when (lift) {
            LiftType.AUTO -> "Auto"
            LiftType.SQUAT -> "Squat"
            LiftType.BENCH -> "Bench"
            LiftType.DEADLIFT -> "Deadlift"
        }
        AppLanguage.DE -> when (lift) {
            LiftType.AUTO -> "Auto"
            LiftType.SQUAT -> "Beuge"
            LiftType.BENCH -> "Bank"
            LiftType.DEADLIFT -> "Heben"
        }
        AppLanguage.RU -> when (lift) {
            LiftType.AUTO -> "Авто"
            LiftType.SQUAT -> "Присед"
            LiftType.BENCH -> "Жим"
            LiftType.DEADLIFT -> "Тяга"
        }
    }

    fun phaseLabel(phase: MovementPhase, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> when (phase) {
            MovementPhase.IDLE -> "Setup"
            MovementPhase.ECCENTRIC -> "Descent"
            MovementPhase.BOTTOM_PAUSE -> "Pause"
            MovementPhase.CONCENTRIC -> "Ascent"
            MovementPhase.LOCKOUT -> "Lockout"
        }
        AppLanguage.DE -> when (phase) {
            MovementPhase.IDLE -> "Setup"
            MovementPhase.ECCENTRIC -> "Abwärts"
            MovementPhase.BOTTOM_PAUSE -> "Pause"
            MovementPhase.CONCENTRIC -> "Aufwärts"
            MovementPhase.LOCKOUT -> "Lockout"
        }
        AppLanguage.RU -> when (phase) {
            MovementPhase.IDLE -> "Подготовка"
            MovementPhase.ECCENTRIC -> "Опускание"
            MovementPhase.BOTTOM_PAUSE -> "Пауза"
            MovementPhase.CONCENTRIC -> "Подъём"
            MovementPhase.LOCKOUT -> "Фиксация"
        }
    }

    fun verdictTitle(verdict: Verdict, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> when (verdict) {
            Verdict.GOOD_LIFT -> "Good Lift"
            Verdict.BORDERLINE -> "Borderline / Notes"
            Verdict.NO_LIFT -> "No Lift"
            Verdict.INSUFFICIENT_DATA -> "Insufficient Data"
        }
        AppLanguage.DE -> when (verdict) {
            Verdict.GOOD_LIFT -> "Gültig"
            Verdict.BORDERLINE -> "Grenzwertig / Hinweise"
            Verdict.NO_LIFT -> "Ungültig"
            Verdict.INSUFFICIENT_DATA -> "Unzureichende Daten"
        }
        AppLanguage.RU -> when (verdict) {
            Verdict.GOOD_LIFT -> "Зачёт"
            Verdict.BORDERLINE -> "На грани / замечания"
            Verdict.NO_LIFT -> "Незачёт"
            Verdict.INSUFFICIENT_DATA -> "Недостаточно данных"
        }
    }

    fun verdictHudBadge(verdict: Verdict, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> when (verdict) {
            Verdict.GOOD_LIFT -> "GOOD LIFT"
            Verdict.BORDERLINE -> "BORDERLINE"
            Verdict.NO_LIFT -> "NO LIFT"
            Verdict.INSUFFICIENT_DATA -> "NO DATA"
        }
        AppLanguage.DE -> when (verdict) {
            Verdict.GOOD_LIFT -> "GÜLTIG"
            Verdict.BORDERLINE -> "GRENZW."
            Verdict.NO_LIFT -> "UNGÜLTIG"
            Verdict.INSUFFICIENT_DATA -> "KEINE DATEN"
        }
        AppLanguage.RU -> when (verdict) {
            Verdict.GOOD_LIFT -> "ЗАЧЁТ"
            Verdict.BORDERLINE -> "НА ГРАНИ"
            Verdict.NO_LIFT -> "НЕЗАЧЁТ"
            Verdict.INSUFFICIENT_DATA -> "НЕТ ДАННЫХ"
        }
    }

    fun unitSec(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN, AppLanguage.DE -> "s"
        AppLanguage.RU -> "с"
    }

    fun unitCm(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN, AppLanguage.DE -> "cm"
        AppLanguage.RU -> "см"
    }

    fun unitMps(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN, AppLanguage.DE -> "m/s"
        AppLanguage.RU -> "м/с"
    }

    // --- UI Strings ---
    fun appSubtitle(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Offline technique analysis • Squat / Bench / Deadlift"
        AppLanguage.DE -> "Offline-Technikanalyse • Beuge / Bank / Heben"
        AppLanguage.RU -> "Офлайн-разбор техники • Присед / Жим / Тяга"
    }

    fun pickAnotherVideoCd(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Pick another video"
        AppLanguage.DE -> "Anderes Video wählen"
        AppLanguage.RU -> "Выбрать другое видео"
    }

    fun heroTitle(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Powerlifting Technique Analysis"
        AppLanguage.DE -> "Kraftdreikampf-Technikanalyse"
        AppLanguage.RU -> "Анализ техники пауэрлифтинга"
    }

    fun heroDescription(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "100% offline on your phone — no servers or API keys.\nCounts every rep in a set, draws bar path and joint angles (depth, torso, elbows), and creates a ready-to-share report for Telegram."
        AppLanguage.DE -> "100 % offline auf dem Smartphone — ohne Server oder API.\nErkennt alle Wiederholungen im Satz, zeichnet Hantelpfad und Winkel (Tiefe, Rücken, Ellbogen) und erstellt einen Bericht für Telegram."
        AppLanguage.RU -> "100% офлайн на телефоне — без серверов и API.\nСчитает все повторы в подходе, рисует траекторию штанги, углы (досед, спина, локти) и формирует разбор для Telegram."
    }

    fun pickVideoButton(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Select Lift Video"
        AppLanguage.DE -> "Video auswählen"
        AppLanguage.RU -> "Выбрать видео подхода"
    }

    fun telegramTipTitle(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Quick workflow with Telegram"
        AppLanguage.DE -> "Schneller Workflow mit Telegram"
        AppLanguage.RU -> "Как быстро кидать видео из Telegram?"
    }

    fun telegramTipBody(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "1. Open a lift video in any Telegram chat\n2. Tap Share → LiftLens\n3. Seconds later, send the annotated video and breakdown right back to the chat!"
        AppLanguage.DE -> "1. Öffne ein Trainingsvideo im Telegram-Chat\n2. Tippe auf Teilen → LiftLens\n3. Wenige Sekunden später sendest du das analysierte Video samt Auswertung zurück in den Chat!"
        AppLanguage.RU -> "1. Открой видео подхода в чате Telegram\n2. Нажми «Поделиться» → выбери LiftLens\n3. Через несколько секунд отправь готовое видео с разбором обратно в чат!"
    }

    fun receivedFromShareBanner(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Video received via Share — check settings and tap Analyze"
        AppLanguage.DE -> "Video über Teilen empfangen — Einstellungen prüfen und starten"
        AppLanguage.RU -> "Видео получено через «Поделиться» — проверь настройки и жми старт"
    }

    fun exerciseSectionTitle(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Exercise"
        AppLanguage.DE -> "Übung"
        AppLanguage.RU -> "Упражнение"
    }

    fun strictIpfTitle(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Strict IPF Judge"
        AppLanguage.DE -> "Strenger IPF-Kampfrichter"
        AppLanguage.RU -> "Строгий судья IPF"
    }

    fun strictIpfSubtitle(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Competition squat depth below parallel & bench chest pause"
        AppLanguage.DE -> "Wettkampftiefe unter Parallel & klare Pause beim Bankdrücken"
        AppLanguage.RU -> "Жёсткий досед ниже параллели и пауза в жиме"
    }

    fun lifterHeightLabel(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Lifter height (for cm & m/s scale)"
        AppLanguage.DE -> "Körpergröße (für cm- & m/s-Skala)"
        AppLanguage.RU -> "Рост атлета (для масштаба см и м/с)"
    }

    fun overlayOptionsLabel(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Video overlays"
        AppLanguage.DE -> "Video-Overlays"
        AppLanguage.RU -> "Что рисовать на видео"
    }

    fun chipBarPath(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Bar Path"
        AppLanguage.DE -> "Hantelpfad"
        AppLanguage.RU -> "Траектория"
    }

    fun chipSkeleton(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Skeleton"
        AppLanguage.DE -> "Skelett"
        AppLanguage.RU -> "Скелет"
    }

    fun chipAngles(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Angles"
        AppLanguage.DE -> "Winkel"
        AppLanguage.RU -> "Углы"
    }

    fun analyzeButton(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Analyze Set (Offline)"
        AppLanguage.DE -> "Satz analysieren (Offline)"
        AppLanguage.RU -> "Анализировать подход (офлайн)"
    }

    fun chooseDifferentVideo(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Choose another video"
        AppLanguage.DE -> "Anderes Video wählen"
        AppLanguage.RU -> "Выбрать другое видео"
    }

    fun processingOnDevice(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Processing video on device…"
        AppLanguage.DE -> "Video wird lokal verarbeitet…"
        AppLanguage.RU -> "Обработка видео на устройстве…"
    }

    fun processingHint(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Everything runs locally on your phone's GPU/CPU"
        AppLanguage.DE -> "Alles läuft lokal auf GPU/CPU deines Smartphones"
        AppLanguage.RU -> "Всё считается локально на GPU/CPU телефона"
    }

    fun cancelButton(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Cancel"
        AppLanguage.DE -> "Abbrechen"
        AppLanguage.RU -> "Отмена"
    }

    fun tabAnalyzed(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Analyzed"
        AppLanguage.DE -> "Analyse"
        AppLanguage.RU -> "Разбор"
    }

    fun tabOriginal(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Original"
        AppLanguage.DE -> "Original"
        AppLanguage.RU -> "Оригинал"
    }

    fun repsShortCount(count: Int, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> if (count == 1) "1 rep" else "$count reps"
        AppLanguage.DE -> "$count Wdh."
        AppLanguage.RU -> "$count повт."
    }

    fun sendToTelegramButton(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Send Video & Report to Telegram"
        AppLanguage.DE -> "Video & Bericht an Telegram senden"
        AppLanguage.RU -> "Отправить видео и разбор в Telegram"
    }

    fun btnText(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Text"
        AppLanguage.DE -> "Text"
        AppLanguage.RU -> "Текст"
    }

    fun btnGallery(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Gallery"
        AppLanguage.DE -> "Galerie"
        AppLanguage.RU -> "Галерея"
    }

    fun btnMore(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "More"
        AppLanguage.DE -> "Mehr"
        AppLanguage.RU -> "Ещё"
    }

    fun overallVerdictLine(verdict: Verdict, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Overall verdict: ${verdictTitle(verdict, lang)}"
        AppLanguage.DE -> "Gesamturteil: ${verdictTitle(verdict, lang)}"
        AppLanguage.RU -> "Общий вердикт: ${verdictTitle(verdict, lang)}"
    }

    fun repsSummaryHint(total: Int, clean: Int, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Detected reps: $total (clean: $clean) • Tap a rep to jump in video"
        AppLanguage.DE -> "Erkannte Wdh.: $total (gültig: $clean) • Tippe auf eine Wdh. zum Springen"
        AppLanguage.RU -> "Обнаружено повторов: $total (чистых: $clean) • Нажми на повтор, чтобы перемотать видео"
    }

    fun reportPreviewTitle(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Chat breakdown text"
        AppLanguage.DE -> "Berichtstext für den Chat"
        AppLanguage.RU -> "Текст разбора для чата"
    }

    fun copyLabel(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Copy"
        AppLanguage.DE -> "Kopieren"
        AppLanguage.RU -> "Копировать"
    }

    fun reanalyzeButton(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Re-analyze"
        AppLanguage.DE -> "Neu analysieren"
        AppLanguage.RU -> "Пересчитать"
    }

    fun newVideoButton(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "New Video"
        AppLanguage.DE -> "Neues Video"
        AppLanguage.RU -> "Новое видео"
    }

    fun repCardHeader(repNumber: Int, startSec: Float, endSec: Float, lang: AppLanguage): String {
        val s = String.format(Locale.US, "%.1f", startSec)
        val e = String.format(Locale.US, "%.1f", endSec)
        val u = unitSec(lang)
        return when (lang) {
            AppLanguage.EN -> "Rep #$repNumber  ($s–$e$u)"
            AppLanguage.DE -> "Wdh. #$repNumber  ($s–$e$u)"
            AppLanguage.RU -> "Повтор #$repNumber  ($s–$e$u)"
        }
    }

    fun tileParallel(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Depth"
        AppLanguage.DE -> "Tiefe"
        AppLanguage.RU -> "Параллель"
    }

    fun tileTorso(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Torso"
        AppLanguage.DE -> "Oberkörper"
        AppLanguage.RU -> "Корпус"
    }

    fun tilePause(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Pause"
        AppLanguage.DE -> "Pause"
        AppLanguage.RU -> "Пауза"
    }

    fun tileLockout(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Lockout"
        AppLanguage.DE -> "Lockout"
        AppLanguage.RU -> "Локаут"
    }

    fun tileBackStart(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Start Back"
        AppLanguage.DE -> "Rücken Start"
        AppLanguage.RU -> "Спина старт"
    }

    fun tileHipLockout(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Hip Lock"
        AppLanguage.DE -> "Hüfte Lock"
        AppLanguage.RU -> "Локаут таз"
    }

    fun tileDrift(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Drift"
        AppLanguage.DE -> "Abweichung"
        AppLanguage.RU -> "Разброс"
    }

    fun tileSpeed(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Speed"
        AppLanguage.DE -> "Tempo"
        AppLanguage.RU -> "Скорость"
    }

    // --- Pipeline Progress & Errors ---
    fun stagePreparing(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Preparing…"
        AppLanguage.DE -> "Vorbereitung…"
        AppLanguage.RU -> "Подготовка…"
    }

    fun stageReadingMetadata(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Reading video metadata…"
        AppLanguage.DE -> "Lese Videometadaten…"
        AppLanguage.RU -> "Читаем метаданные видео…"
    }

    fun stageDetectingPose(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Detecting skeleton & barbell (offline)…"
        AppLanguage.DE -> "Erkenne Skelett & Hantel (offline)…"
        AppLanguage.RU -> "Распознаём скелет и штангу (офлайн)…"
    }

    fun stageAnalyzingPosePct(pct: Int, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Analyzing pose & bar path ($pct%)…"
        AppLanguage.DE -> "Analysiere Pose & Hantelpfad ($pct %)…"
        AppLanguage.RU -> "Анализ позы и траектории ($pct%)…"
    }

    fun stageComputingMetrics(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Computing reps, angles & tempo…"
        AppLanguage.DE -> "Berechne Wdh., Winkel & Tempo…"
        AppLanguage.RU -> "Считаем повторы, углы и темп…"
    }

    fun stageRenderingOverlay(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Rendering bar path & HUD overlay…"
        AppLanguage.DE -> "Rendere Hantelpfad & HUD-Overlay…"
        AppLanguage.RU -> "Рендерим видео с траекторией и HUD…"
    }

    fun stageEncodingPct(pct: Int, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Encoding MP4 for Telegram ($pct%)…"
        AppLanguage.DE -> "Kodiere MP4 für Telegram ($pct %)…"
        AppLanguage.RU -> "Кодируем MP4 для Telegram ($pct%)…"
    }

    fun stageDone(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Done!"
        AppLanguage.DE -> "Fertig!"
        AppLanguage.RU -> "Готово!"
    }

    fun analysisErrorPrefix(msg: String, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Video analysis error: $msg"
        AppLanguage.DE -> "Fehler bei der Videoanalyse: $msg"
        AppLanguage.RU -> "Ошибка анализа видео: $msg"
    }

    // --- Video HUD ---
    fun hudRepLine(repNumber: Int?, totalReps: Int, phase: MovementPhase, lang: AppLanguage): String {
        val p = phaseLabel(phase, lang)
        return when (lang) {
            AppLanguage.EN -> if (repNumber != null) "Rep $repNumber/$totalReps • $p" else "Reps: $totalReps • $p"
            AppLanguage.DE -> if (repNumber != null) "Wdh. $repNumber/$totalReps • $p" else "Wdh.: $totalReps • $p"
            AppLanguage.RU -> if (repNumber != null) "Повтор $repNumber/$totalReps • $p" else "Повторов: $totalReps • $p"
        }
    }

    fun hudDriftLine(driftCm: Float, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> String.format(Locale.US, "Drift: %+.1f cm", driftCm)
        AppLanguage.DE -> String.format(Locale.US, "Drift: %+.1f cm", driftCm)
        AppLanguage.RU -> String.format(Locale.US, "Смещение: %+.1f см", driftCm)
    }

    fun hudBottomSquat(d: String, t: String, k: String, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Parallel: $d   |   Torso: $t   |   Knee: $k"
        AppLanguage.DE -> "Tiefe: $d   |   Rücken: $t   |   Knie: $k"
        AppLanguage.RU -> "Параллель: $d   |   Корпус: $t   |   Колено: $k"
    }

    fun hudBottomBench(e: String, f: String, v: String, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Elbow: $e   |   Forearm: $f   |   V: $v"
        AppLanguage.DE -> "Ellbogen: $e   |   Unterarm: $f   |   V: $v"
        AppLanguage.RU -> "Локоть: $e   |   Предплечье: $f   |   V: $v"
    }

    fun hudBottomDeadlift(b: String, h: String, k: String, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Back: $b   |   Hip: $h   |   Knee: $k"
        AppLanguage.DE -> "Rücken: $b   |   Hüfte: $h   |   Knie: $k"
        AppLanguage.RU -> "Спина: $b   |   Таз: $h   |   Колено: $k"
    }

    // --- Share / Gallery Toasts ---
    fun toastCopied(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Report copied to clipboard"
        AppLanguage.DE -> "Bericht in die Zwischenablage kopiert"
        AppLanguage.RU -> "Разбор скопирован в буфер обмена"
    }

    fun toastOpeningTelegram(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Opening Telegram (report also copied to clipboard)"
        AppLanguage.DE -> "Öffne Telegram (Bericht auch in Zwischenablage kopiert)"
        AppLanguage.RU -> "Открываем Telegram (текст разбора также скопирован в буфер)"
    }

    fun shareChooserTitle(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Share lift analysis"
        AppLanguage.DE -> "Analyse teilen"
        AppLanguage.RU -> "Поделиться разбором подхода"
    }

    fun toastSavedGallery(lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Saved to Gallery (Movies/LiftLens)"
        AppLanguage.DE -> "In Galerie gespeichert (Movies/LiftLens)"
        AppLanguage.RU -> "Сохранено в Галерею (Movies/LiftLens)"
    }

    fun toastSaveFailed(err: String?, lang: AppLanguage): String = when (lang) {
        AppLanguage.EN -> "Could not save video: $err"
        AppLanguage.DE -> "Speichern fehlgeschlagen: $err"
        AppLanguage.RU -> "Не удалось сохранить: $err"
    }
}
