from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("health/", views.health_check_view, name="health_check"),
    path("api/stats/", views.api_stats_view, name="api_stats"),
    path("api/assistant/", views.assistant_chat_view, name="assistant_chat"),
    path("register/", views.register_view, name="register"),
    path("login/", views.login_view, name="login"),
    path("logout/", views.logout_view, name="logout"),
    path("dashboard/", views.dashboard_view, name="dashboard"),
    path("predict/", views.predict_view, name="predict"),
    path("history/", views.history_view, name="history"),
    path("history/export/", views.export_history_csv, name="export_history_csv"),
    path("history/export-json/", views.export_history_json, name="export_history_json"),
    path("history/clear/", views.clear_history_view, name="clear_history"),
    path("history/delete/<int:pk>/", views.delete_prediction_view, name="delete_prediction"),
    path("history/favorite/<int:pk>/", views.toggle_favorite_view, name="toggle_favorite"),
    path("compare/", views.compare_view, name="compare"),
    path("profile/", views.profile_view, name="profile"),
    path("support/", views.support_view, name="support"),
    path("feature-importance/", views.feature_importance, name="feature_importance"),
]