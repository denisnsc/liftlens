package com.liftlens.app.domain.model

enum class AppLanguage(val code: String, val tag: String) {
    EN("EN", "en"),
    DE("DE", "de"),
    RU("RU", "ru");

    companion object {
        fun fromCode(code: String?): AppLanguage =
            entries.firstOrNull {
                it.code.equals(code, ignoreCase = true) || it.tag.equals(code, ignoreCase = true)
            } ?: EN
    }
}
