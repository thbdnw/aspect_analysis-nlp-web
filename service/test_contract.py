"""Проверка сервиса по контракту 1.0."""
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def check(name, cond):
    print(("OK   " if cond else "FAIL ") + name)
    assert cond, name


# 1. Успешный разбор
TEXT = ("Указатели есть только у главного входа, дальше мы "
        "плутали минут двадцать. Зато туалеты чистые.")
r = client.post("/analyze", json={"text": TEXT, "lang": "ru"})
body = r.json()
check("200 на валидный запрос", r.status_code == 200)
check("есть overall", body.get("overall") in {"положительная", "негативная", "смешанная", "нейтральная"})
check("aspects — список", isinstance(body.get("aspects"), list))
check("поля аспекта на месте",
      all(set(a) == {"aspect", "sentiment", "fragment", "score"} for a in body["aspects"]))
check("fragment — подстрока текста",
      all(a["fragment"] in TEXT for a in body["aspects"]))
check("fragment не длиннее 120 символов",
      all(len(a["fragment"]) <= 120 for a in body["aspects"]))
check("score в диапазоне 0..1", all(0 <= a["score"] <= 1 for a in body["aspects"]))
check("language_barrier_mentioned — bool", isinstance(body.get("language_barrier_mentioned"), bool))

# 2. Пустой текст
r = client.post("/analyze", json={"text": "   "})
check("400 на пустой текст", r.status_code == 400)
check("код empty_text", r.json()["detail"]["error"] == "empty_text")

# 3. Слишком длинный текст
r = client.post("/analyze", json={"text": "а" * 5001})
check("400 на длинный текст", r.status_code == 400)
check("код text_too_long", r.json()["detail"]["error"] == "text_too_long")

# 4. Неподдерживаемый язык
r = client.post("/analyze", json={"text": "Sehr schöner Ort.", "lang": "de"})
check("422 на неподдерживаемый язык", r.status_code == 422)
check("код unsupported_lang", r.json()["detail"]["error"] == "unsupported_lang")

# 5. Отзыв без оценённых аспектов
r = client.post("/analyze", json={"text": "Музей находится в центре города."})
check("200 без аспектов", r.status_code == 200 and r.json()["aspects"] == [])
check("overall нейтральная", r.json()["overall"] == "нейтральная")

# 6. Языковой барьер
r = client.post("/analyze", json={"text": "No English signage anywhere, we used a translator app."})
check("language_barrier = True", r.json()["language_barrier_mentioned"] is True)

print("\nвсе проверки пройдены")
