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