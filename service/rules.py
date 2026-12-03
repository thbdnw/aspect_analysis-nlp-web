"""Словарные правила аспектного анализа. Базовая версия сервиса.

Точность на test_set_20.csv: micro acc 0.667 (ru 0.60 / en 0.75), coverage 0.815.
Модель не используется: сервис работает без обучения и без GPU.
"""
import re

ASPECTS = ["навигация", "персонал", "чистота", "инфраструктура"]

ASPECT_LEXICON = {
    "навигация": ["map", "sign", "signage", "exit", "entrance", "direction", "navigate",
                  "navigation", "locate", "wayfinding", "указател", "карт", "вход", "выход",
                  "навигац", "ориентир", "табличк", "плутал", "заблуд"],
    "персонал": ["staff", "guide", "employee", "cashier", "worker", "service", "экскурсовод",
                 "кассир", "сотрудник", "персонал", "гид", "охрана", "администратор", "обслуж"],
    "чистота": ["clean", "dirty", "trash", "litter", "spotless", "tidy", "rubbish", "гряз",
                "чист", "мусор", "уборк", "соринк", "пыль", "поднос"],
    "инфраструктура": ["toilet", "bench", "lift", "elevator", "wifi", "cafe", "parking", "ramp",
                       "stroller", "cloakroom", "fountain", "туалет", "скамейк", "лифт", "кафе",
                       "парковк", "пандус", "гардероб", "фонтан", "касс"],
}

POS_WORDS = {"хорош", "отличн", "прекрасн", "чист", "вежлив", "приветлив", "удобн", "интересн",
             "понрав", "помог", "быстро", "бесплатн", "ухожен", "легко", "спасибо",
             "good", "great", "excellent", "clean", "friendly", "helpful", "nice", "easy",
             "beautiful", "free", "organized", "spotless", "well"}

NEG_WORDS = {"плох", "ужасн", "гряз", "груб", "невежлив", "долго", "очеред", "сломан", "закрыт",
             "шумн", "дорог", "неудобн", "плутал", "заблуд", "непонятн", "разбирал", "липк",
             "bad", "awful", "terrible", "rude", "dirty", "slow", "broken", "closed", "busy",
             "outdated", "overflow", "litter", "ignored", "mess", "no"}

NEGATORS = {"не", "ни", "нет", "без", "no", "not", "never", "without"}

LANGUAGE_BARRIER_RE = re.compile(
    r"английск|переводчик|перевод[а-я]*|не понимал|не понял|иностранц|"
    r"english|translator|translation|no english|didn.t understand|languages?",
    re.IGNORECASE,
)


def _tokens(text):
    return re.findall(r"[а-яёa-z\-]+", text.lower())


def _aspect_spans(text):
    """Позиции слов-триггеров аспектов в исходном тексте (для fragment)."""
    spans = {}
    for match in re.finditer(r"[A-Za-zА-Яа-яЁё\-]+", text):
        word = match.group().lower()
        for aspect, keys in ASPECT_LEXICON.items():
            if any(k in word for k in keys):
                spans.setdefault(aspect, match.start())
    return spans


def analyze(text: str) -> dict:
    tokens = _tokens(text)
    aspects = []
    scores = {}

    for aspect, keys in ASPECT_LEXICON.items():
        positions = [i for i, t in enumerate(tokens) if any(k in t for k in keys)]
        if not positions:
            continue
        score = 0
        for i in positions:
            window = tokens[max(0, i - 4): i + 5]
            for j, word in enumerate(window):
                val = 0
                if any(word.startswith(p) for p in POS_WORDS):
                    val = 1
                elif any(word.startswith(n) for n in NEG_WORDS):
                    val = -1
                if val and j > 0 and window[j - 1] in NEGATORS:
                    val = -val
                score += val
        if score == 0:
            sentiment = "нейтральная"
        elif score > 0:
            sentiment = "положительная"
        else:
            sentiment = "негативная"
        scores[aspect] = score
        aspects.append({"aspect": aspect, "sentiment": sentiment, "score": score})

    # общая оценка
    sentiments = {a["sentiment"] for a in aspects}
    if not aspects:
        overall = "нейтральная"
    elif sentiments == {"положительная"}:
        overall = "положительная"
    elif sentiments == {"негативная"}:
        overall = "негативная"
    elif sentiments == {"нейтральная"}:
        overall = "нейтральная"
    else:
        overall = "смешанная"

    starts = _aspect_spans(text)
    result = []
    for a in aspects:
        raw = scores[a["aspect"]]
        # для правил score — не калиброванная вероятность, а грубая уверенность
        confidence = round(min(0.9, 0.5 + 0.1 * abs(raw)), 2)
        start = starts.get(a["aspect"], 0)
        fragment = text[max(0, start - 40): start + 80].strip()[:120]
        result.append({
            "aspect": a["aspect"],
            "sentiment": a["sentiment"],
            "fragment": fragment,
            "score": confidence,
        })

    return {
        "overall": overall,
        "aspects": result,
        "language_barrier_mentioned": bool(LANGUAGE_BARRIER_RE.search(text)),
    }
