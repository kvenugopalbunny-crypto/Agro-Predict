import csv
import json
import logging
import re
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import login, logout, update_session_auth_hash
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.db import IntegrityError
from django.db.models import Avg, Count, Q, Sum
from django.http import FileResponse, Http404, HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.http import require_POST

from .assistant import generate_reply
from .forms import (
    LoginForm,
    ProfileUpdateForm,
    RegisterForm,
    StyledPasswordChangeForm,
    SupportTicketForm,
)
from .models import PredictionRecord, SupportTicket

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(settings.BASE_DIR) / "artifacts"
_MODEL = None
_METADATA = None

SUPPORT_FAQS = [
    {
        "category": "Account & Login",
        "question": "Can I log in with my email address instead of my username?",
        "answer": "Yes! The login box accepts either your username or your registered email address, and neither is case-sensitive. Use the eye icon inside the password field to check for typos.",
    },
    {
        "category": "Account & Login",
        "question": "I forgot my password. How do I reset it?",
        "answer": "Submit a Help Desk ticket below with category 'Account & Login' using your registered email address. The admin can securely set a temporary password for you.",
    },
    {
        "category": "Performance",
        "question": "Why does the first page load sometimes take 30–60 seconds?",
        "answer": "AgroPredict runs on Render's free cloud tier, which pauses after about 15 minutes of inactivity. Wait 30–60 seconds and refresh once—after waking up, pages respond normally.",
    },
    {
        "category": "Predictions",
        "question": "What unit are crop yield predictions reported in?",
        "answer": "Yield is always predicted in Tonnes / Hectare (t/ha). Estimated Production is calculated automatically as Predicted Yield × Area (hectares).",
    },
    {
        "category": "Predictions",
        "question": "What if my crop or district isn't listed in the dropdown?",
        "answer": "The model covers the districts and crops present in the 2014–2020 Indian agricultural dataset. Pick the nearest district in your state, or raise a 'Missing Crop / District' ticket below.",
    },
    {
        "category": "Privacy & Data",
        "question": "Can anyone else see my password or saved predictions?",
        "answer": "No. Django hashes every password with one-way encryption so not even the admin can read it. Your prediction history is private to your account.",
    },
    {
        "category": "Tools",
        "question": "How do I download or compare my past predictions?",
        "answer": "Open History to filter, star favorites, clone a scenario, or export CSV/JSON. Open Compare to evaluate two saved runs side-by-side.",
    },
]


def _fmt_num(val):
    return str(int(val)) if float(val).is_integer() else f"{val:.2f}".rstrip("0").rstrip(".")


def _db_label():
    engine = settings.DATABASES["default"]["ENGINE"].split(".")[-1].lower()
    if "postgres" in engine:
        return "PostgreSQL"
    if "mysql" in engine:
        return "MySQL"
    if "sqlite" in engine:
        return "SQLite"
    return engine.upper()


def load_metadata():
    """Lightweight JSON-only loader (never imports pandas/scikit-learn)."""
    global _METADATA
    meta_path = ARTIFACTS_DIR / "metadata.json"
    if not meta_path.exists():
        return None
    if _METADATA is None:
        with open(meta_path, "r", encoding="utf-8") as f:
            _METADATA = json.load(f)
    return _METADATA


def load_model():
    """Lazy-loads joblib and best_model.joblib only when running a prediction."""
    global _MODEL
    model_path = ARTIFACTS_DIR / "best_model.joblib"
    if not model_path.exists():
        return None
    if _MODEL is None:
        import joblib

        _MODEL = joblib.load(model_path)
    return _MODEL


def model_files_exist():
    return (ARTIFACTS_DIR / "best_model.joblib").exists() and (
        ARTIFACTS_DIR / "metadata.json"
    ).exists()


def health_check_view(request):
    return JsonResponse({"status": "ok", "service": "AgroPredict"})


def _apply_history_filters(records, request):
    q = request.GET.get("q", "").strip()
    crop = request.GET.get("crop", "").strip()
    season = request.GET.get("season", "").strip()
    fav = request.GET.get("fav", "").strip()
    sort = request.GET.get("sort", "newest").strip()

    if q:
        records = records.filter(
            Q(crop__icontains=q)
            | Q(state__icontains=q)
            | Q(district__icontains=q)
            | Q(season__icontains=q)
            | Q(notes__icontains=q)
        )
    if crop:
        records = records.filter(crop=crop)
    if season:
        records = records.filter(season=season)
    if fav == "1":
        records = records.filter(is_favorite=True)

    sort_map = {
        "newest": "-created_at",
        "oldest": "created_at",
        "yield_desc": "-predicted_yield",
        "yield_asc": "predicted_yield",
        "prod_desc": "-estimated_production",
        "area_desc": "-area",
    }
    records = records.order_by(sort_map.get(sort, "-created_at"))
    return records, {"q": q, "crop": crop, "season": season, "fav": fav, "sort": sort}


def _build_benchmark_diagnostics(predicted_yield, crop, season, metadata, user_crop_avg):
    crop_benchmarks = metadata.get("crop_benchmarks", {}) if metadata else {}
    bench = crop_benchmarks.get(crop, {})

    mean_val = bench.get("mean")
    median_val = bench.get("median")
    p75_val = bench.get("p75")
    sample_count = bench.get("count")
    valid_seasons = bench.get("seasons", [])

    vs_mean_pct = ((predicted_yield - mean_val) / mean_val) * 100 if mean_val and mean_val > 0 else None
    vs_user_avg_pct = (
        ((predicted_yield - user_crop_avg) / user_crop_avg) * 100
        if user_crop_avg is not None and user_crop_avg > 0
        else None
    )

    if p75_val is not None and predicted_yield >= p75_val:
        band_label = "Top Quartile (≥ P75)"
        band_tone = "good"
    elif mean_val is not None and predicted_yield >= mean_val:
        band_label = "Above National Mean"
        band_tone = "good"
    elif median_val is not None and predicted_yield >= median_val:
        band_label = "Typical Range"
        band_tone = "good"
    else:
        band_label = "Below Median"
        band_tone = "warn"

    advisories = []
    if valid_seasons and season not in valid_seasons:
        advisories.append(
            f"Unusual season for {crop}: 2014–2020 dataset records primarily appear in {', '.join(valid_seasons)}."
        )
    elif valid_seasons:
        advisories.append(f"{season} matches historical growing records for {crop} across India.")

    if p75_val is not None and predicted_yield >= p75_val:
        advisories.append(
            f"Strong outlook: forecast sits in the top 25% of Indian {crop} records (≥ {p75_val:.2f} t/ha)."
        )
    elif mean_val is not None and predicted_yield < mean_val:
        advisories.append(
            f"Forecast trails the 2014–2020 national average ({mean_val:.2f} t/ha). Review irrigation, variety, or clone a nearby district to compare."
        )
    elif mean_val is not None:
        advisories.append(
            f"Forecast beats the 2014–2020 national average ({mean_val:.2f} t/ha) for {crop}."
        )

    if sample_count:
        advisories.append(f"Benchmarked against {sample_count:,} real Hectare/Tonnes records of {crop}.")

    return {
        "bench_mean": mean_val,
        "bench_median": median_val,
        "bench_p75": p75_val,
        "bench_count": sample_count,
        "valid_seasons": valid_seasons,
        "vs_mean_pct": vs_mean_pct,
        "vs_user_avg_pct": vs_user_avg_pct,
        "band_label": band_label,
        "band_tone": band_tone,
        "advisories": advisories,
    }


def home(request):
    metadata = load_metadata()
    artifacts_ready = model_files_exist() and metadata is not None
    categories = metadata.get("categories", {}) if metadata else {}
    metrics = metadata.get("metrics", []) if metadata else []
    best_model = metadata.get("best_model") if metadata else None
    best_r2 = next((r.get("r2") for r in metrics if r.get("model") == best_model), None)

    showcase_crops = [
        {
            "name": "Rice",
            "season": "Kharif",
            "rainfall": "1,000 – 1,800 mm",
            "theme": "rice",
            "tip": "Flooded or canal-irrigated alluvial plains deliver peak yields.",
        },
        {
            "name": "Wheat",
            "season": "Rabi",
            "rainfall": "450 – 850 mm",
            "theme": "wheat",
            "tip": "Cool winters and balanced nitrogen splits maximize grain fill.",
        },
        {
            "name": "Sugarcane",
            "season": "Whole Year",
            "rainfall": "1,100 – 1,700 mm",
            "theme": "sugarcane",
            "tip": "Long sunshine hours and high soil moisture drive sucrose output.",
        },
        {
            "name": "Cotton",
            "season": "Kharif",
            "rainfall": "550 – 1,000 mm",
            "theme": "cotton",
            "tip": "Black cotton soil and dry boll-opening periods prevent loss.",
        },
    ]

    context = {
        "artifacts_ready": artifacts_ready,
        "best_model": best_model,
        "best_r2": best_r2,
        "metrics": metrics,
        "has_chart": (ARTIFACTS_DIR / "feature_importance.png").exists(),
        "crop_count": len(categories.get("Crop", [])),
        "state_count": len(categories.get("State", [])),
        "district_count": len(categories.get("District", [])),
        "rows_total": metadata.get("rows_total", 90000) if metadata else 0,
        "total_predictions": PredictionRecord.objects.count(),
        "total_users": User.objects.count(),
        "showcase_crops": showcase_crops,
    }
    return render(request, "predictor/home.html", context)


def api_stats_view(request):
    metadata = load_metadata()
    categories = metadata.get("categories", {}) if metadata else {}
    metrics = metadata.get("metrics", []) if metadata else []
    best_model = metadata.get("best_model") if metadata else None
    best_r2 = next((r.get("r2") for r in metrics if r.get("model") == best_model), None)

    payload = {
        "platform": "AgroPredict",
        "database_engine": _db_label(),
        "dataset": metadata.get("dataset_name") if metadata else None,
        "dataset_rows": metadata.get("rows_total") if metadata else None,
        "year_range": f"{metadata.get('year_min')}–{metadata.get('year_max')}" if metadata else None,
        "target_unit": metadata.get("target_unit", "Tonnes / Hectare") if metadata else "Tonnes / Hectare",
        "best_model": best_model,
        "best_r2": best_r2,
        "supported_crops": len(categories.get("Crop", [])),
        "supported_states": len(categories.get("State", [])),
        "supported_districts": len(categories.get("District", [])),
        "total_predictions": PredictionRecord.objects.count(),
        "total_users": User.objects.count(),
    }
    if request.user.is_authenticated:
        payload["my_predictions"] = PredictionRecord.objects.filter(user=request.user).count()
    return JsonResponse(payload)


@require_POST
def assistant_chat_view(request):
    message = ""
    if request.content_type and "application/json" in request.content_type:
        try:
            body = json.loads(request.body.decode("utf-8"))
            message = str(body.get("message", ""))
        except (ValueError, UnicodeDecodeError):
            return JsonResponse({"error": "Invalid JSON payload."}, status=400)
    else:
        message = str(request.POST.get("message", ""))

    message = message.strip()[:500]
    if not message:
        return JsonResponse({"error": "Please enter a message."}, status=400)

    metadata = load_metadata()
    recent_preds = None
    if request.user.is_authenticated:
        recent_preds = list(PredictionRecord.objects.filter(user=request.user)[:5])

    result = generate_reply(
        message=message,
        user=request.user,
        metadata=metadata,
        recent_predictions=recent_preds,
    )
    return JsonResponse(result)


def register_view(request):
    if request.user.is_authenticated:
        return redirect("dashboard")

    if request.method == "POST":
        form = RegisterForm(request.POST)
        if form.is_valid():
            try:
                user = form.save()
            except IntegrityError:
                form.add_error(
                    None,
                    "An account with that username or email already exists. Please sign in or try another.",
                )
            else:
                login(request, user, backend="django.contrib.auth.backends.ModelBackend")
                messages.success(
                    request,
                    f"Welcome, {user.first_name or user.username}! Your AgroPredict account is ready.",
                )
                return redirect("dashboard")
    else:
        form = RegisterForm()

    return render(request, "predictor/register.html", {"form": form})


def login_view(request):
    if request.user.is_authenticated:
        return redirect("dashboard")

    next_url = request.GET.get("next") or request.POST.get("next") or ""

    if request.method == "POST":
        form = LoginForm(request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user, backend="django.contrib.auth.backends.ModelBackend")
            messages.success(request, f"Welcome back, {user.first_name or user.username}!")
            if next_url and url_has_allowed_host_and_scheme(
                next_url,
                allowed_hosts={request.get_host()},
                require_https=request.is_secure(),
            ):
                return redirect(next_url)
            return redirect("dashboard")
    else:
        form = LoginForm(request)

    return render(request, "predictor/login.html", {"form": form, "next": next_url})


@require_POST
def logout_view(request):
    logout(request)
    messages.info(request, "You have been signed out safely.")
    return redirect("home")


@login_required
def dashboard_view(request):
    metadata = load_metadata()
    artifacts_ready = model_files_exist() and metadata is not None
    metrics = metadata.get("metrics", []) if metadata else []
    best_model = metadata.get("best_model") if metadata else None
    best_r2 = next((r.get("r2") for r in metrics if r.get("model") == best_model), None)

    records = PredictionRecord.objects.filter(user=request.user)
    total_count = records.count()
    favorites_count = records.filter(is_favorite=True).count()
    agg = records.aggregate(
        avg_yield=Avg("predicted_yield"),
        total_production=Sum("estimated_production"),
        total_area=Sum("area"),
    )

    def build_breakdown(field_name, limit=6):
        rows = list(
            records.values(field_name)
            .annotate(total=Count("id"), avg_yield=Avg("predicted_yield"))
            .order_by("-total", field_name)[:limit]
        )
        max_total = max((r["total"] for r in rows), default=1)
        return [
            {
                "name": r[field_name],
                "total": r["total"],
                "avg_yield": r["avg_yield"] or 0.0,
                "percent": int(round((r["total"] / max_total) * 100)),
            }
            for r in rows
        ]

    crop_breakdown = build_breakdown("crop", 6)
    season_breakdown = build_breakdown("season", 6)
    state_breakdown = build_breakdown("state", 5)

    trend_records = list(records[:10])[::-1]
    chart_crop_labels = [item["name"] for item in crop_breakdown]
    chart_crop_yields = [round(float(item["avg_yield"]), 2) for item in crop_breakdown]
    chart_season_labels = [item["name"] for item in season_breakdown]
    chart_season_counts = [item["total"] for item in season_breakdown]
    chart_trend_labels = [f"{r.crop[:10]} ({r.created_at.strftime('%d %b')})" for r in trend_records]
    chart_trend_values = [round(float(r.predicted_yield), 2) for r in trend_records]

    context = {
        "artifacts_ready": artifacts_ready,
        "best_model": best_model,
        "best_r2": best_r2,
        "metrics": metrics,
        "has_chart": (ARTIFACTS_DIR / "feature_importance.png").exists(),
        "total_count": total_count,
        "favorites_count": favorites_count,
        "avg_yield": agg["avg_yield"] or 0.0,
        "total_production": agg["total_production"] or 0.0,
        "total_area": agg["total_area"] or 0.0,
        "unique_crops": records.values("crop").distinct().count(),
        "unique_states": records.values("state").distinct().count(),
        "top_crop": crop_breakdown[0]["name"] if crop_breakdown else "-",
        "latest_record": records.first(),
        "best_record": records.order_by("-predicted_yield").first(),
        "recent_predictions": records[:5],
        "crop_breakdown": crop_breakdown,
        "season_breakdown": season_breakdown,
        "state_breakdown": state_breakdown,
        "chart_crop_labels": chart_crop_labels,
        "chart_crop_yields": chart_crop_yields,
        "chart_season_labels": chart_season_labels,
        "chart_season_counts": chart_season_counts,
        "chart_trend_labels": chart_trend_labels,
        "chart_trend_values": chart_trend_values,
        "db_engine": _db_label(),
        "open_tickets_count": SupportTicket.objects.filter(
            Q(user=request.user)
            | (Q(email__iexact=request.user.email) if request.user.email else Q(pk__in=[]))
        )
        .exclude(status__in=("resolved", "closed"))
        .count(),
    }
    return render(request, "predictor/dashboard.html", context)


@login_required
def predict_view(request):
    metadata = load_metadata()
    artifacts_ready = model_files_exist() and metadata is not None
    categories = metadata.get("categories", {}) if metadata else {}
    state_districts = metadata.get("state_districts", {}) if metadata else {}
    crop_benchmarks = metadata.get("crop_benchmarks", {}) if metadata else {}

    form_values = {
        "crop": "",
        "state": "",
        "district": "",
        "season": "",
        "crop_year": "2020",
        "area": "",
        "notes": "",
    }
    duplicated_from = None
    duplicate_id = request.GET.get("duplicate", "").strip()
    if request.method == "GET" and duplicate_id.isdigit():
        src = PredictionRecord.objects.filter(pk=int(duplicate_id), user=request.user).first()
        if src:
            duplicated_from = src
            form_values = {
                "crop": src.crop,
                "state": src.state,
                "district": src.district or "",
                "season": src.season,
                "crop_year": str(src.crop_year),
                "area": _fmt_num(src.area),
                "notes": src.notes or "",
            }

    prediction = None
    diagnostics = None
    error = None

    if request.method == "POST":
        form_values = {
            "crop": request.POST.get("crop", "").strip(),
            "state": request.POST.get("state", "").strip(),
            "district": request.POST.get("district", "").strip(),
            "season": request.POST.get("season", "").strip(),
            "crop_year": request.POST.get("crop_year", "2020").strip(),
            "area": request.POST.get("area", "").strip(),
            "notes": request.POST.get("notes", "").strip()[:500],
        }
        is_favorite = request.POST.get("is_favorite") == "1"

        if not artifacts_ready:
            error = "Model artifacts not found. Run python ml\\train_model.py first."
        elif (
            not form_values["crop"]
            or not form_values["state"]
            or not form_values["district"]
            or not form_values["season"]
        ):
            error = "Please select a crop, state, district, and season."
        else:
            try:
                crop_year = int(form_values["crop_year"])
                area = float(form_values["area"])
            except ValueError:
                error = "Please enter valid numbers for crop year and area."
            else:
                if crop_year < 1990 or crop_year > 2035:
                    error = "Enter a crop year between 1990 and 2035."
                elif area <= 0:
                    error = "Area must be greater than 0 hectares."
                else:
                    try:
                        import pandas as pd

                        model = load_model()
                        if model is None:
                            raise FileNotFoundError("best_model.joblib missing")

                        user_crop_avg = (
                            PredictionRecord.objects.filter(
                                user=request.user, crop=form_values["crop"]
                            ).aggregate(avg=Avg("predicted_yield"))["avg"]
                        )

                        input_df = pd.DataFrame(
                            [
                                {
                                    "State": form_values["state"],
                                    "District": form_values["district"],
                                    "Crop": form_values["crop"],
                                    "Season": form_values["season"],
                                    "Crop_State": f"{form_values['crop']}|{form_values['state']}",
                                    "Crop_District": f"{form_values['crop']}|{form_values['district']}",
                                    "Crop_Year": crop_year,
                                    "Area": area,
                                }
                            ]
                        )

                        predicted_yield = max(0.0, float(model.predict(input_df)[0]))
                        estimated_production = predicted_yield * area
                        model_name = metadata.get("best_model", "ExtraTrees")

                        saved = PredictionRecord.objects.create(
                            user=request.user,
                            crop=form_values["crop"],
                            crop_year=crop_year,
                            season=form_values["season"],
                            state=form_values["state"],
                            district=form_values["district"],
                            area=area,
                            annual_rainfall=0.0,
                            fertilizer=0.0,
                            pesticide=0.0,
                            predicted_yield=predicted_yield,
                            estimated_production=estimated_production,
                            model_name=model_name,
                            notes=form_values["notes"],
                            is_favorite=is_favorite,
                        )

                        diagnostics = _build_benchmark_diagnostics(
                            predicted_yield,
                            form_values["crop"],
                            form_values["season"],
                            metadata,
                            user_crop_avg,
                        )

                        prediction = {
                            "id": saved.pk,
                            "yield": predicted_yield,
                            "production": estimated_production,
                            "crop": form_values["crop"],
                            "state": form_values["state"],
                            "district": form_values["district"],
                            "season": form_values["season"],
                            "crop_year": crop_year,
                            "area": area,
                            "model_name": model_name,
                            "notes": form_values["notes"],
                            "is_favorite": saved.is_favorite,
                        }
                        messages.success(
                            request, "Forecast generated, benchmarked, and saved to your account."
                        )
                    except Exception:
                        logger.exception("Prediction failed")
                        error = "Could not run the prediction right now. Please try again in a moment or contact Support."

    context = {
        "artifacts_ready": artifacts_ready,
        "crops": categories.get("Crop", []),
        "seasons": categories.get("Season", []),
        "states": categories.get("State", []),
        "district_count": len(categories.get("District", [])),
        "state_districts": state_districts,
        "crop_benchmarks": crop_benchmarks,
        "best_model": metadata.get("best_model") if metadata else None,
        "rows_total": metadata.get("rows_total", 90000) if metadata else 0,
        "form_values": form_values,
        "duplicated_from": duplicated_from,
        "prediction": prediction,
        "diagnostics": diagnostics,
        "error": error,
        "recent_predictions": PredictionRecord.objects.filter(user=request.user)[:5],
    }
    return render(request, "predictor/predict.html", context)


def support_view(request):
    initial = {}
    if request.user.is_authenticated:
        full_name = f"{request.user.first_name} {request.user.last_name}".strip()
        initial = {
            "name": full_name or request.user.username,
            "email": request.user.email or "",
        }

    ticket_form = SupportTicketForm(initial=initial)
    created_ticket = None

    if request.method == "POST":
        ticket_form = SupportTicketForm(request.POST)
        if ticket_form.is_valid():
            ticket = ticket_form.save(commit=False)
            if request.user.is_authenticated:
                ticket.user = request.user
            ticket.email = ticket.email.strip().lower()
            ticket.save()
            created_ticket = ticket
            messages.success(
                request,
                f"Support ticket {ticket.ticket_code} submitted! Check back here anytime for updates.",
            )
            ticket_form = SupportTicketForm(initial=initial)

    faq_query = request.GET.get("faq", "").strip()
    filtered_faqs = SUPPORT_FAQS
    if faq_query:
        ql = faq_query.lower()
        filtered_faqs = [
            item
            for item in SUPPORT_FAQS
            if ql in item["question"].lower()
            or ql in item["answer"].lower()
            or ql in item["category"].lower()
        ]

    tracked_ticket = None
    track_error = None
    track_code = request.GET.get("track_code", "").strip().upper()
    track_email = request.GET.get("track_email", "").strip().lower()

    if track_code or track_email:
        match = re.match(r"^(?:AG-)?0*(\d+)$", track_code)
        if not match or not track_email:
            track_error = "Enter both a valid ticket code (e.g., AG-0001) and the email used to submit it."
        else:
            tracked_ticket = SupportTicket.objects.filter(
                pk=int(match.group(1)), email__iexact=track_email
            ).first()
            if not tracked_ticket:
                track_error = "No ticket matched that code and email address."

    my_tickets = []
    if request.user.is_authenticated:
        query = Q(user=request.user)
        if request.user.email:
            query |= Q(email__iexact=request.user.email)
        my_tickets = SupportTicket.objects.filter(query).distinct()[:15]

    context = {
        "ticket_form": ticket_form,
        "created_ticket": created_ticket,
        "my_tickets": my_tickets,
        "tracked_ticket": tracked_ticket,
        "track_error": track_error,
        "track_code": track_code,
        "track_email": track_email,
        "faqs": filtered_faqs,
        "faq_query": faq_query,
    }
    return render(request, "predictor/support.html", context)


@login_required
def history_view(request):
    all_records = PredictionRecord.objects.filter(user=request.user)
    filtered_records, filters = _apply_history_filters(all_records, request)

    stats = filtered_records.aggregate(
        avg_yield=Avg("predicted_yield"),
        total_production=Sum("estimated_production"),
    )
    top_crop_row = (
        filtered_records.values("crop").annotate(total=Count("id")).order_by("-total").first()
    )

    crop_options = sorted(all_records.values_list("crop", flat=True).distinct())
    season_options = sorted(all_records.values_list("season", flat=True).distinct())

    context = {
        "records": filtered_records,
        "total_count": filtered_records.count(),
        "unfiltered_count": all_records.count(),
        "favorites_count": all_records.filter(is_favorite=True).count(),
        "avg_yield": stats["avg_yield"] or 0.0,
        "total_production": stats["total_production"] or 0.0,
        "top_crop": top_crop_row["crop"] if top_crop_row else "-",
        "filters": filters,
        "crop_options": crop_options,
        "season_options": season_options,
    }
    return render(request, "predictor/history.html", context)


@login_required
def export_history_csv(request):
    all_records = PredictionRecord.objects.filter(user=request.user)
    records, _ = _apply_history_filters(all_records, request)

    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="my_predictions.csv"'
    writer = csv.writer(response)
    writer.writerow(
        [
            "Date", "Crop", "State", "District", "Season", "Year", "Area (ha)",
            "Predicted Yield (t/ha)", "Estimated Production (Tonnes)",
            "Favorite", "Notes", "Model",
        ]
    )
    for rec in records:
        writer.writerow(
            [
                rec.created_at.strftime("%Y-%m-%d %H:%M"),
                rec.crop, rec.state, rec.district, rec.season, rec.crop_year, rec.area,
                round(rec.predicted_yield, 2), round(rec.estimated_production, 2),
                "Yes" if rec.is_favorite else "No", rec.notes, rec.model_name,
            ]
        )
    return response


@login_required
def export_history_json(request):
    all_records = PredictionRecord.objects.filter(user=request.user)
    records, _ = _apply_history_filters(all_records, request)

    data = [
        {
            "id": rec.pk,
            "created_at": rec.created_at.isoformat(),
            "crop": rec.crop,
            "state": rec.state,
            "district": rec.district,
            "season": rec.season,
            "crop_year": rec.crop_year,
            "area_ha": rec.area,
            "predicted_yield_t_ha": round(rec.predicted_yield, 4),
            "estimated_production_tonnes": round(rec.estimated_production, 4),
            "is_favorite": rec.is_favorite,
            "notes": rec.notes,
            "model_name": rec.model_name,
        }
        for rec in records
    ]
    response = HttpResponse(
        json.dumps({"count": len(data), "records": data}, indent=2),
        content_type="application/json",
    )
    response["Content-Disposition"] = 'attachment; filename="my_predictions.json"'
    return response


@login_required
@require_POST
def toggle_favorite_view(request, pk):
    record = get_object_or_404(PredictionRecord, pk=pk, user=request.user)
    record.is_favorite = not record.is_favorite
    record.save(update_fields=["is_favorite"])
    label = "added to" if record.is_favorite else "removed from"
    messages.info(request, f"{record.crop} ({record.state}) {label} Favorites.")

    next_url = request.POST.get("next") or request.META.get("HTTP_REFERER") or ""
    if next_url and url_has_allowed_host_and_scheme(
        next_url, allowed_hosts={request.get_host()}, require_https=request.is_secure()
    ):
        return redirect(next_url)
    return redirect("history")


@login_required
@require_POST
def delete_prediction_view(request, pk):
    record = get_object_or_404(PredictionRecord, pk=pk, user=request.user)
    record.delete()
    messages.info(request, "Prediction record deleted from your history.")
    return redirect("history")


@login_required
@require_POST
def clear_history_view(request):
    deleted_count, _ = PredictionRecord.objects.filter(user=request.user).delete()
    messages.info(request, f"Cleared {deleted_count} saved prediction record(s).")
    return redirect("history")


@login_required
def compare_view(request):
    user_records = list(PredictionRecord.objects.filter(user=request.user))
    record_a = None
    record_b = None
    selected_a = None
    selected_b = None
    deltas = None

    raw_a = request.GET.get("a", "").strip()
    raw_b = request.GET.get("b", "").strip()

    if raw_a.isdigit():
        selected_a = int(raw_a)
        record_a = next((r for r in user_records if r.pk == selected_a), None)
    elif len(user_records) >= 1:
        record_a = user_records[0]
        selected_a = record_a.pk

    if raw_b.isdigit():
        selected_b = int(raw_b)
        record_b = next((r for r in user_records if r.pk == selected_b), None)
    elif len(user_records) >= 2:
        record_b = user_records[1]
        selected_b = record_b.pk

    if record_a and record_b:
        yield_diff = record_b.predicted_yield - record_a.predicted_yield
        yield_pct = (
            (yield_diff / record_a.predicted_yield) * 100
            if record_a.predicted_yield > 0
            else None
        )
        winner = (
            "B"
            if record_b.predicted_yield > record_a.predicted_yield
            else ("A" if record_a.predicted_yield > record_b.predicted_yield else "Tie")
        )
        deltas = {
            "yield_diff": yield_diff,
            "yield_pct": yield_pct,
            "prod_diff": record_b.estimated_production - record_a.estimated_production,
            "area_diff": record_b.area - record_a.area,
            "rainfall_diff": (record_b.annual_rainfall or 0.0) - (record_a.annual_rainfall or 0.0),
            "fertilizer_diff": (record_b.fertilizer or 0.0) - (record_a.fertilizer or 0.0),
            "pesticide_diff": (record_b.pesticide or 0.0) - (record_a.pesticide or 0.0),
            "winner": winner,
        }

    context = {
        "records": user_records,
        "selected_a": selected_a,
        "selected_b": selected_b,
        "record_a": record_a,
        "record_b": record_b,
        "deltas": deltas,
    }
    return render(request, "predictor/compare.html", context)


@login_required
def profile_view(request):
    profile_form = ProfileUpdateForm(instance=request.user)
    password_form = StyledPasswordChangeForm(user=request.user)

    if request.method == "POST":
        action = request.POST.get("action")
        if action == "update_profile":
            profile_form = ProfileUpdateForm(request.POST, instance=request.user)
            if profile_form.is_valid():
                profile_form.save()
                messages.success(request, "Profile details updated successfully.")
                return redirect("profile")
        elif action == "change_password":
            password_form = StyledPasswordChangeForm(user=request.user, data=request.POST)
            if password_form.is_valid():
                user = password_form.save()
                update_session_auth_hash(request, user)
                messages.success(request, "Password changed successfully.")
                return redirect("profile")

    records = PredictionRecord.objects.filter(user=request.user)
    context = {
        "profile_form": profile_form,
        "password_form": password_form,
        "total_count": records.count(),
        "favorites_count": records.filter(is_favorite=True).count(),
        "db_engine": _db_label(),
    }
    return render(request, "predictor/profile.html", context)


def feature_importance(request):
    image_path = ARTIFACTS_DIR / "feature_importance.png"
    if not image_path.exists():
        raise Http404("Feature importance chart not found.")
    return FileResponse(open(image_path, "rb"), content_type="image/png")