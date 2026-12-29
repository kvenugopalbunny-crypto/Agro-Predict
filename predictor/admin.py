from django.contrib import admin
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin
from django.contrib.auth.models import User
from django.db.models import Count

from .models import PredictionRecord, SupportTicket

admin.site.site_header = "AgroPredict Control Panel"
admin.site.site_title = "AgroPredict Admin"
admin.site.index_title = "Users, Forecasts & Help Desk"

admin.site.unregister(User)


@admin.register(User)
class UserAdmin(BaseUserAdmin):
    list_display = (
        "username",
        "email",
        "first_name",
        "last_name",
        "date_joined",
        "last_login",
        "prediction_count",
        "is_staff",
    )
    ordering = ("-date_joined",)

    def get_queryset(self, request):
        return super().get_queryset(request).annotate(_pred_count=Count("predictions"))

    @admin.display(description="Predictions", ordering="_pred_count")
    def prediction_count(self, obj):
        return obj._pred_count


@admin.register(PredictionRecord)
class PredictionRecordAdmin(admin.ModelAdmin):
    list_display = (
        "user",
        "crop",
        "district",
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
    search_fields = ("user__username", "crop", "district", "state", "notes")
    list_select_related = ("user",)
    date_hierarchy = "created_at"


@admin.register(SupportTicket)
class SupportTicketAdmin(admin.ModelAdmin):
    list_display = (
        "ticket_code",
        "subject",
        "name",
        "email",
        "category",
        "priority",
        "status",
        "created_at",
    )
    list_display_links = ("ticket_code", "subject")
    list_editable = ("status",)
    list_filter = ("status", "priority", "category", "created_at")
    search_fields = ("subject", "message", "name", "email", "user__username")
    readonly_fields = ("ticket_code", "created_at", "updated_at")
    fieldsets = (
        (
            "Ticket Details",
            {
                "fields": (
                    "ticket_code",
                    "user",
                    "name",
                    "email",
                    "category",
                    "priority",
                    "subject",
                    "message",
                    "created_at",
                    "updated_at",
                )
            },
        ),
        (
            "Help Desk Response",
            {"fields": ("status", "admin_reply")},
        ),
    )