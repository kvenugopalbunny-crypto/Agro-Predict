import json
import os
import re
import urllib.error
import urllib.request

CROP_TIPS = {
    "rice": "Maintain shallow standing water during vegetative growth and split nitrogen into 3 doses (basal, tillering, panicle initiation).",
    "wheat": "Cool nights aid grain filling. Irrigate at Crown Root Initiation (21 days) and avoid late sowing after mid-December.",
    "sugarcane": "Needs 1,100–1,700 mm water and bright sun. Trash mulching conserves soil moisture and reduces weeds.",
    "cotton": "Well-drained black cotton soil and dry weather during boll opening maximize fiber quality and yield.",
    "maize": "Avoid waterlogging at the seedling stage; earthing up and timely irrigation at tasseling boost cob size.",
    "groundnut": "Gypsum application at flowering strengthens pod filling in sandy-loam soils.",
    "banana": "High potassium demand and steady drip irrigation significantly lift bunch weight.",
    "potato": "Cool temperatures and loose, aerated soil prevent tuber rot and improve size uniformity.",
    "onion": "Stop heavy irrigation 2–3 weeks before harvest so bulbs cure properly and store longer.",
    "soyabean": "Use Rhizobium seed treatment and ensure drainage during heavy Kharif rains.",
    "jowar": "Drought-tolerant cereal that performs reliably in semi-arid Deccan districts.",
    "bajra": "Thrives in light, dry soils with minimal water; ideal for low-rainfall Kharif windows.",
    "ragi": "Highly resilient millet well suited for rainfed red soils in southern India.",
    "tomato": "Staking, balanced calcium/boron, and drip watering cut blossom-end rot and blight risk.",
}

CROP_ALIASES = {
    "paddy": "rice",
    "corn": "maize",
    "millet": "bajra",
    "sorghum": "jowar",
    "finger millet": "ragi",
    "peanut": "groundnut",
    "soybean": "soyabean",
}

DEFAULT_SUGGESTIONS = [
    "Benchmark Rice yield",
    "Which season is Kharif?",
    "Check my latest prediction",
    "Login or account help",
]


def _word_match(text, keywords):
    return any(re.search(rf"\b{re.escape(k)}\b", text) for k in keywords)


def _find_crop(text, crops):
    for alias, target in CROP_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", text):
            for c in crops:
                if c.lower() == target:
                    return c
    for crop in sorted(crops, key=len, reverse=True):
        if len(crop) >= 3 and re.search(rf"\b{re.escape(crop.lower())}\b", text):
            return crop
    return None


def _find_location(text, state_districts):
    for state in sorted(state_districts.keys(), key=len, reverse=True):
        if state.lower() in text:
            return state, None, state_districts[state]
    for state, districts in state_districts.items():
        for dist in sorted(districts, key=len, reverse=True):
            if len(dist) >= 4 and re.search(rf"\b{re.escape(dist.lower())}\b", text):
                return state, dist, districts
    return None, None, []


def _try_gemini_reply(message, metadata, user, recent_predictions):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    categories = metadata.get("categories", {}) if metadata else {}
    best_model = metadata.get("best_model", "HistGradientBoosting") if metadata else "HistGradientBoosting"
    rows_total = metadata.get("rows_total", 90000) if metadata else 90000

    recent_summary = "None yet."
    if recent_predictions:
        lines = [
            f"- {r.crop} in {r.district + ', ' if r.district else ''}{r.state} ({r.season} {r.crop_year}): "
            f"{r.predicted_yield:.2f} t/ha, total {r.estimated_production:.2f} tonnes on {r.area:.2f} ha"
            for r in recent_predictions[:3]
        ]
        recent_summary = "\n".join(lines)

    system_text = (
        "You are AgroBot, the friendly AI assistant built into AgroPredict — a Django crop yield "
        f"prediction platform trained on {rows_total:,} Indian district records covering "
        f"{len(categories.get('Crop', []))} crops and {len(categories.get('District', []))} districts "
        f"using {best_model}. Yields are always reported in Tonnes / Hectare (t/ha). "
        "Keep answers concise (2–5 short sentences), practical, and honest. "
        "For bugs, account lockouts, or missing crops, guide users to /support/. "
        f"Signed-in user: {user.first_name or user.username if user and user.is_authenticated else 'Guest'}. "
        f"User recent predictions:\n{recent_summary}"
    )

    payload = {
        "system_instruction": {"parts": [{"text": system_text}]},
        "contents": [{"role": "user", "parts": [{"text": message}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 280},
    }
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        return text if text else None
    except (urllib.error.URLError, KeyError, IndexError, ValueError, TimeoutError):
        return None


def generate_reply(message, user=None, metadata=None, recent_predictions=None):
    clean_msg = (message or "").strip()
    text = clean_msg.lower()

    if not text:
        return {
            "reply": "Ask me anything about crops, Indian seasons, your saved predictions, or using AgroPredict!",
            "suggestions": DEFAULT_SUGGESTIONS,
            "source": "AgroBot",
        }

    # Optional live Gemini upgrade when GEMINI_API_KEY is configured in environment
    llm_reply = _try_gemini_reply(clean_msg, metadata, user, recent_predictions)
    if llm_reply:
        return {
            "reply": llm_reply,
            "suggestions": [
                "How is yield calculated?",
                "Compare Kharif vs Rabi",
                "Open Support Desk",
            ],
            "source": "AgroBot AI",
        }

    categories = metadata.get("categories", {}) if metadata else {}
    crops = categories.get("Crop", [])
    districts_map = metadata.get("state_districts", {}) if metadata else {}
    benchmarks = metadata.get("crop_benchmarks", {}) if metadata else {}
    metrics = metadata.get("metrics", []) if metadata else []
    best_model = metadata.get("best_model", "HistGradientBoosting") if metadata else "HistGradientBoosting"
    rows_total = metadata.get("rows_total", 90000) if metadata else 90000

    # 1. Greetings
    if _word_match(text, ["hi", "hello", "hey", "namaste", "good morning", "good evening", "good afternoon"]):
        name = user.first_name or user.username if user and user.is_authenticated else "there"
        return {
            "reply": (
                f"Hi {name}! I'm AgroBot, your AgroPredict assistant. I can share historical crop "
                "benchmarks (t/ha), explain Kharif/Rabi/Whole Year seasons, review your saved "
                "predictions, or help with login and support questions."
            ),
            "suggestions": DEFAULT_SUGGESTIONS,
            "source": "AgroBot",
        }

    # 2. User's own predictions / history
    if _word_match(text, ["my prediction", "my predictions", "latest", "last prediction", "my yield", "my history", "my forecast", "my best"]):
        if not user or not user.is_authenticated:
            return {
                "reply": (
                    "Sign in first so I can read your saved forecasts. On the Login page you can use "
                    "either your username or your email address."
                ),
                "suggestions": ["How do I sign up?", "Benchmark Rice yield", "Open Support Desk"],
                "source": "AgroBot",
            }
        if not recent_predictions:
            return {
                "reply": (
                    "You haven't saved any predictions yet. Open the Predict page, pick a crop, state, "
                    "district, season, and area in hectares, and your forecast will appear here right away."
                ),
                "suggestions": ["Benchmark Rice yield", "Which season is Kharif?", "How accurate is the model?"],
                "source": "AgroBot",
            }
        latest = recent_predictions[0]
        best = max(recent_predictions, key=lambda r: r.predicted_yield)
        loc = f"{latest.district}, {latest.state}" if latest.district else latest.state
        reply = (
            f"Your latest forecast is {latest.crop} in {loc} ({latest.season} {latest.crop_year}): "
            f"{latest.predicted_yield:.2f} t/ha, or {latest.estimated_production:,.2f} tonnes across "
            f"{latest.area:g} ha."
        )
        if best.pk != latest.pk:
            reply += (
                f" Among your recent {len(recent_predictions)} runs, your highest yield was "
                f"{best.crop} at {best.predicted_yield:.2f} t/ha."
            )
        return {
            "reply": reply,
            "suggestions": ["How can I improve yield?", "How to export CSV?", "Compare predictions"],
            "source": "AgroBot",
        }

    # 3. Specific crop lookup
    matched_crop = _find_crop(text, crops)
    if matched_crop:
        bench = benchmarks.get(matched_crop, {})
        parts = []
        if bench:
            mean_v = bench.get("mean")
            med_v = bench.get("median")
            p75_v = bench.get("p75")
            cnt = bench.get("count")
            seasons_list = ", ".join(bench.get("seasons", []))
            if mean_v is not None:
                parts.append(
                    f"{matched_crop} historical benchmark across {cnt:,} Indian records: "
                    f"average {mean_v:.2f} t/ha (median {med_v:.2f} t/ha, top quartile ≥ {p75_v:.2f} t/ha)."
                )
            if seasons_list:
                parts.append(f"Typical recorded season(s): {seasons_list}.")
        else:
            parts.append(f"{matched_crop} is supported on the Predict page.")
        tip = CROP_TIPS.get(matched_crop.lower())
        if tip:
            parts.append(f"Tip: {tip}")
        parts.append(f"Select {matched_crop} on /predict/ to get a district-level estimate.")
        return {
            "reply": " ".join(parts),
            "suggestions": ["Which season is Kharif?", "How can I improve yield?", "Check my latest prediction"],
            "source": "AgroBot",
        }

    # 4. State or District lookup
    state, district, state_dists = _find_location(text, districts_map)
    if district:
        return {
            "reply": (
                f"Yes! {district} ({state}) is included in our training dataset. Go to /predict/, "
                f"select State = {state}, then pick District = {district} for a tailored yield forecast."
            ),
            "suggestions": ["Benchmark Rice yield", "Benchmark Groundnut yield", "How accurate is the model?"],
            "source": "AgroBot",
        }
    if state:
        sample = ", ".join(state_dists[:5])
        return {
            "reply": (
                f"{state} is covered with {len(state_dists)} districts (including {sample}"
                f"{'...' if len(state_dists) > 5 else ''}). Pick {state} in the Predict form to filter its districts automatically."
            ),
            "suggestions": ["Check my latest prediction", "Which season is Kharif?", "How accurate is the model?"],
            "source": "AgroBot",
        }

    # 5. Auth / Account / Login / Support
    if _word_match(text, ["login", "log in", "sign in", "sign up", "signup", "register", "password", "forgot", "locked", "account"]):
        return {
            "reply": (
                "Having trouble signing in? You can log in with either your username or your email "
                "address (not case-sensitive). Use the eye icon to reveal your password. "
                "If you forgot your password or see an account error, open the Support Desk (/support/) "
                "and raise a ticket—our admin can reset it safely."
            ),
            "suggestions": ["Open Support Desk", "Why does the site load slowly?", "Benchmark Rice yield"],
            "source": "AgroBot",
        }

    if _word_match(text, ["support", "ticket", "help desk", "helpdesk", "bug", "error", "contact", "issue", "502", "problem"]):
        return {
            "reply": (
                "Visit the Help Desk at /support/ to search FAQs, submit a support ticket (you'll get "
                "a tracking code like AG-0001), or check admin replies. "
                "If the site briefly shows a loading pause or 502 after being idle, wait 30–60 seconds "
                "and refresh—it runs on a free cloud instance that sleeps when idle."
            ),
            "suggestions": ["Why does the site load slowly?", "Login or account help", "How accurate is the model?"],
            "source": "AgroBot",
        }

    if _word_match(text, ["slow", "sleep", "loading", "wake", "render"]):
        return {
            "reply": (
                "AgroPredict is hosted on Render's free tier, which pauses after ~15 minutes of inactivity. "
                "The first request after a break takes 30–60 seconds to wake up; once awake, pages and "
                "predictions run fast."
            ),
            "suggestions": ["How accurate is the model?", "Check my latest prediction", "Open Support Desk"],
            "source": "AgroBot",
        }

    # 6. Model, dataset, units, accuracy
    if _word_match(text, ["model", "accuracy", "r2", "mae", "rmse", "dataset", "how does", "algorithm", "unit", "tonnes", "hectare", "feature"]):
        best_row = next((r for r in metrics if r.get("model") == best_model), None)
        score_text = ""
        if best_row and best_row.get("r2") is not None:
            score_text = f" achieving R² = {best_row['r2']:.4f}"
            if best_row.get("mae") is not None:
                score_text += f" and MAE = {best_row['mae']:.2f} t/ha"
        return {
            "reply": (
                f"AgroPredict runs {best_model} trained on {rows_total:,} real Indian district records "
                f"across {len(crops)} crops{score_text}. Yield is always predicted in Tonnes / Hectare "
                f"(t/ha), and Estimated Production = Yield × Area (hectares). Check /feature-importance/ "
                "or the Home page benchmarks for full metrics."
            ),
            "suggestions": ["Benchmark Rice yield", "Benchmark Wheat yield", "How can I improve yield?"],
            "source": "AgroBot",
        }

    # 7. Indian crop seasons
    if _word_match(text, ["kharif", "rabi", "zaid", "season", "seasons", "monsoon", "summer", "winter", "autumn"]):
        return {
            "reply": (
                "India's main cropping seasons: Kharif (June–October, monsoon crops like Rice, Cotton, "
                "Maize, Groundnut, Soyabean); Rabi (November–March, cool-season crops like Wheat, Gram, "
                "Mustard, Onion); Summer/Zaid (March–June); and Whole Year (Sugarcane, Banana, Coconut). "
                "Always pick the season that matches your crop's real sowing window for reliable forecasts."
            ),
            "suggestions": ["Benchmark Rice yield", "Benchmark Wheat yield", "Benchmark Sugarcane yield"],
            "source": "AgroBot",
        }

    # 8. Yield improvement / agronomy advice
    if _word_match(text, ["improve", "increase", "boost", "fertilizer", "npk", "urea", "soil", "irrigation", "water", "rain", "pest", "yield", "tip", "advice"]):
        return {
            "reply": (
                "To lift real-world crop yield: (1) Test soil NPK & pH before applying fertilizer so you "
                "avoid over-using urea; (2) Use certified, disease-resistant seeds suited to your district; "
                "(3) Schedule irrigation at critical growth stages (flowering/grain fill); and "
                "(4) Compare two seasons or nearby districts using the Compare page (/compare/) inside AgroPredict."
            ),
            "suggestions": ["Benchmark Rice yield", "Benchmark Cotton yield", "Compare predictions"],
            "source": "AgroBot",
        }

    # 9. App navigation (compare, export, favorites, clone)
    if _word_match(text, ["compare", "export", "csv", "json", "download", "favorite", "clone", "duplicate"]):
        return {
            "reply": (
                "In History (/history/), you can star favorite forecasts, clone any run back into the "
                "Predict form to test a different year/area, search or filter by crop/season, and export "
                "filtered records as CSV or JSON. To compare two scenarios side-by-side, open Compare (/compare/)."
            ),
            "suggestions": ["Check my latest prediction", "How accurate is the model?", "Open Support Desk"],
            "source": "AgroBot",
        }

    # 10. Friendly fallback
    return {
        "reply": (
            "I didn't fully catch that! Try asking about a specific crop (e.g., \"Rice\", \"Wheat\", "
            "\"Cotton\"), a district/state (e.g., \"Chittoor\" or \"Andhra Pradesh\"), cropping seasons, "
            "your saved predictions, or login/support help."
        ),
        "suggestions": DEFAULT_SUGGESTIONS,
        "source": "AgroBot",
    }