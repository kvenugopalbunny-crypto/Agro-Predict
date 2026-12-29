from django import forms
from django.contrib.auth import authenticate
from django.contrib.auth.forms import AuthenticationForm, PasswordChangeForm, UserCreationForm
from django.contrib.auth.models import User
from django.core.exceptions import ValidationError

from .models import SupportTicket


class RegisterForm(UserCreationForm):
    first_name = forms.CharField(max_length=50, required=True, strip=True)
    last_name = forms.CharField(max_length=50, required=True, strip=True)
    email = forms.EmailField(required=True)

    class Meta:
        model = User
        fields = ("first_name", "last_name", "username", "email", "password1", "password2")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        placeholders = {
            "first_name": "First name",
            "last_name": "Last name",
            "username": "e.g., venugopal",
            "email": "you@example.com",
            "password1": "At least 8 characters",
            "password2": "Re-enter your password",
        }
        autocomplete_map = {
            "first_name": "given-name",
            "last_name": "family-name",
            "username": "username",
            "email": "email",
            "password1": "new-password",
            "password2": "new-password",
        }
        for name, field in self.fields.items():
            attrs = {
                "class": "form-input",
                "placeholder": placeholders.get(name, ""),
                "autocomplete": autocomplete_map.get(name, "off"),
            }
            if name in ("username", "email"):
                attrs["autocapitalize"] = "none"
                attrs["spellcheck"] = "false"
            field.widget.attrs.update(attrs)

    def clean_username(self):
        username = (self.cleaned_data.get("username") or "").strip()
        if User.objects.filter(username__iexact=username).exists():
            raise forms.ValidationError("That username is already taken. Try another one.")
        return username

    def clean_email(self):
        email = (self.cleaned_data.get("email") or "").strip().lower()
        if User.objects.filter(email__iexact=email).exists():
            raise forms.ValidationError("An account with this email already exists. Try signing in.")
        return email

    def save(self, commit=True):
        user = super().save(commit=False)
        user.first_name = self.cleaned_data["first_name"].strip()
        user.last_name = self.cleaned_data["last_name"].strip()
        user.email = self.cleaned_data["email"].strip().lower()
        if commit:
            user.save()
        return user


class LoginForm(AuthenticationForm):
    error_messages = {
        "invalid_login": "Invalid username/email or password. Please double-check and try again.",
        "inactive": "This account is inactive. Please contact our Help Desk for support.",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["username"].label = "Username or Email"
        self.fields["username"].widget.attrs.update(
            {
                "class": "form-input",
                "placeholder": "Enter username or email",
                "autocomplete": "username",
                "autocapitalize": "none",
                "spellcheck": "false",
            }
        )
        self.fields["password"].widget.attrs.update(
            {
                "class": "form-input",
                "placeholder": "Enter your password",
                "autocomplete": "current-password",
            }
        )

    def clean(self):
        identifier = (self.cleaned_data.get("username") or "").strip()
        password = self.cleaned_data.get("password")

        if identifier and password:
            if "@" in identifier:
                candidates = list(
                    User.objects.filter(email__iexact=identifier).values_list("username", flat=True)[:5]
                )
            else:
                matched = (
                    User.objects.filter(username__iexact=identifier)
                    .values_list("username", flat=True)
                    .first()
                )
                candidates = [matched] if matched else []

            if not candidates:
                candidates = [identifier]

            user = None
            for uname in candidates:
                user = authenticate(self.request, username=uname, password=password)
                if user is not None:
                    break

            if user is None:
                raise ValidationError(
                    self.error_messages["invalid_login"],
                    code="invalid_login",
                    params={"username": self.username_field.verbose_name},
                )

            self.confirm_login_allowed(user)
            self.user_cache = user

        return self.cleaned_data


class ProfileUpdateForm(forms.ModelForm):
    first_name = forms.CharField(max_length=50, required=True, strip=True)
    last_name = forms.CharField(max_length=50, required=True, strip=True)
    email = forms.EmailField(required=True)

    class Meta:
        model = User
        fields = ("first_name", "last_name", "email")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for name, field in self.fields.items():
            attrs = {"class": "form-input"}
            if name == "email":
                attrs.update({"autocapitalize": "none", "spellcheck": "false"})
            field.widget.attrs.update(attrs)

    def clean_email(self):
        email = (self.cleaned_data.get("email") or "").strip().lower()
        qs = User.objects.filter(email__iexact=email).exclude(pk=self.instance.pk)
        if qs.exists():
            raise forms.ValidationError("Another account is already using this email address.")
        return email


class StyledPasswordChangeForm(PasswordChangeForm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        placeholders = {
            "old_password": "Current password",
            "new_password1": "New strong password (min 8 chars)",
            "new_password2": "Confirm new password",
        }
        autocomplete_map = {
            "old_password": "current-password",
            "new_password1": "new-password",
            "new_password2": "new-password",
        }
        for name, field in self.fields.items():
            field.widget.attrs.update(
                {
                    "class": "form-input",
                    "placeholder": placeholders.get(name, ""),
                    "autocomplete": autocomplete_map.get(name, "off"),
                }
            )


class SupportTicketForm(forms.ModelForm):
    class Meta:
        model = SupportTicket
        fields = ("name", "email", "category", "priority", "subject", "message")
        widgets = {
            "name": forms.TextInput(attrs={"class": "form-input", "placeholder": "Your full name"}),
            "email": forms.EmailInput(
                attrs={
                    "class": "form-input",
                    "placeholder": "you@example.com",
                    "autocapitalize": "none",
                }
            ),
            "category": forms.Select(attrs={"class": "form-select"}),
            "priority": forms.Select(attrs={"class": "form-select"}),
            "subject": forms.TextInput(
                attrs={"class": "form-input", "placeholder": "Short summary of your issue"}
            ),
            "message": forms.Textarea(
                attrs={
                    "class": "form-input form-textarea",
                    "rows": 4,
                    "placeholder": "Tell us what happened, which crop/page you used, and any error message you saw...",
                }
            ),
        }