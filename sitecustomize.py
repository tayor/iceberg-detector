"""Compatibility shim for datetime.UTC on Python < 3.11."""

from datetime import timezone
import datetime as _datetime


if not hasattr(_datetime, "UTC"):
    _datetime.UTC = timezone.utc
