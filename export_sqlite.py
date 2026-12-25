import json
import sqlite3


def fmt_dt(val):
    if not val:
        return None
    s = str(val).replace(" ", "T")
    if s.endswith("Z") or "+" in s[10:] or "-" in s[10:]:
        return s
    return s + "Z"


conn = sqlite3.connect("db.sqlite3")
conn.row_factory = sqlite3.Row
cur = conn.cursor()

fixture = []

users = cur.execute("SELECT * FROM auth_user").fetchall()
for row in users:
    r = dict(row)
    fixture.append({
        "model": "auth.user",
        "pk": r["id"],
        "fields": {
            "password": r["password"],
            "last_login": fmt_dt(r["last_login"]),
            "is_superuser": bool(r["is_superuser"]),
            "username": r["username"],
            "first_name": r["first_name"],
            "last_name": r["last_name"],
            "email": r["email"],
            "is_staff": bool(r["is_staff"]),
            "is_active": bool(r["is_active"]),
            "date_joined": fmt_dt(r["date_joined"]),
        },
    })

recs = cur.execute("SELECT * FROM predictor_predictionrecord").fetchall()
for row in recs:
    r = dict(row)
    fixture.append({
        "model": "predictor.predictionrecord",
        "pk": r["id"],
        "fields": {
            "user": r["user_id"],
            "crop": r["crop"],
            "crop_year": r["crop_year"],
            "season": r["season"],
            "state": r["state"],
            "area": r["area"],
            "annual_rainfall": r["annual_rainfall"],
            "fertilizer": r["fertilizer"],
            "pesticide": r["pesticide"],
            "predicted_yield": r["predicted_yield"],
            "estimated_production": r["estimated_production"],
            "model_name": r["model_name"],
            "notes": r.get("notes") or "",
            "is_favorite": bool(r.get("is_favorite", False)),
            "created_at": fmt_dt(r["created_at"]),
        },
    })

conn.close()

with open("sqlite_backup.json", "w", encoding="utf-8") as f:
    json.dump(fixture, f, indent=2, ensure_ascii=False)

print(f"Exported {len(users)} user(s) and {len(recs)} prediction(s) to sqlite_backup.json")