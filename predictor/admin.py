from django.contrib import admin
from .models import PredictionRecord


@admin.register(PredictionRecord)
class PredictionRecordAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "crop",
        "state",
        "season",
        "crop_year",
        "predicted_yield",
        "estimated_production",
        "is_favorite",
        "model_name",
        "created_at",
    )
    list_filter = ("crop", "state", "season", "is_favorite", "model_name")
    search_fields = ("user__username", "crop", "state", "notes")