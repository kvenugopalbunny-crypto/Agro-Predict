from django.contrib.auth.models import User
from django.db import models


class PredictionRecord(models.Model):
    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name="predictions",
        null=True,
        blank=True,
    )
    crop = models.CharField(max_length=100)
    crop_year = models.IntegerField()
    season = models.CharField(max_length=50)
    state = models.CharField(max_length=100)
    district = models.CharField(max_length=120, blank=True, default="")
    area = models.FloatField()
    annual_rainfall = models.FloatField(default=0.0, blank=True)
    fertilizer = models.FloatField(default=0.0, blank=True)
    pesticide = models.FloatField(default=0.0, blank=True)
    predicted_yield = models.FloatField()
    estimated_production = models.FloatField()
    model_name = models.CharField(max_length=100, default="ExtraTrees")
    notes = models.CharField(max_length=500, blank=True, default="")
    is_favorite = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        username = self.user.username if self.user else "Anonymous"
        loc = f"{self.district}, {self.state}" if self.district else self.state
        return f"{username} - {self.crop} ({loc}, {self.crop_year})"


class SupportTicket(models.Model):
    CATEGORY_CHOICES = [
        ("account", "Account & Login"),
        ("prediction", "Prediction & Model"),
        ("data", "Missing Crop / District"),
        ("bug", "Bug Report"),
        ("feature", "Feature Request"),
        ("other", "General Question"),
    ]
    PRIORITY_CHOICES = [
        ("low", "Low"),
        ("medium", "Medium"),
        ("high", "High"),
    ]
    STATUS_CHOICES = [
        ("open", "Open"),
        ("in_progress", "In Progress"),
        ("resolved", "Resolved"),
        ("closed", "Closed"),
    ]

    user = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        related_name="support_tickets",
        null=True,
        blank=True,
    )
    name = models.CharField(max_length=100)
    email = models.EmailField()
    category = models.CharField(max_length=30, choices=CATEGORY_CHOICES, default="other")
    priority = models.CharField(max_length=15, choices=PRIORITY_CHOICES, default="medium")
    subject = models.CharField(max_length=160)
    message = models.TextField()
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="open")
    admin_reply = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]

    @property
    def ticket_code(self):
        return f"AG-{self.pk:04d}" if self.pk else "AG-NEW"

    def __str__(self):
        return f"{self.ticket_code} - {self.subject}"