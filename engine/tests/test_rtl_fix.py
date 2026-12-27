"""Tests for visually-reversed Persian/Arabic PDF text repair."""

from __future__ import annotations

from lkde.infrastructure.text.rtl import (
    fix_visually_reversed_text,
    is_garbled_persian_text,
    is_visually_reversed_persian,
)


def test_detects_and_repairs_visually_reversed_persian() -> None:
    reversed_text = (
        "ادخ مان هب\n"
        "نیشام یریگدای\n"
        "مود یرس نیرمت\n"
        "1405 زییاپ\n"
        ".تسا یتاعلاطم و یزاسهدایپ ،یروئت شخب هس یاراد نیرمت نیا\n"
        "Diseased و Healthy سلک ود هب هنومن کی قلعت لامتحا یارب : 2 لاؤس"
    )
    assert is_visually_reversed_persian(reversed_text) is True

    fixed = fix_visually_reversed_text(reversed_text)
    assert "به نام خدا" in fixed
    assert "یادگیری ماشین" in fixed
    assert "تمرین سری دوم" in fixed
    assert "پاییز 1405" in fixed
    assert "این تمرین دارای سه بخش" in fixed
    assert "Healthy و Diseased" in fixed
    assert "سؤال 2" in fixed


def test_leaves_normal_logical_persian_untouched() -> None:
    logical_text = (
        "به نام خدا\n"
        "این تمرین دارای سه بخش تئوری، پیاده سازی و مطالعاتی است.\n"
        "برای تشخیص بیماری از مدل طبقه بندی استفاده می شود."
    )
    assert is_visually_reversed_persian(logical_text) is False


def test_detects_garbled_persian_tounicode_encoding() -> None:
    garbled = (
        "یحارط و هدایپ یااس یدسیس صیخدت ذوفن هکبش "
        "صیلحت صحاادت هکبش یحاس هیایانط رالمح "
        "هحوهپ یاااذط هکبش یاس راویپفصحس صحت "
    ) * 6
    assert is_garbled_persian_text(garbled) is True

    healthy = (
        "این تمرین دارای سه بخش تئوری و پیاده سازی است که برای تشخیص بیماری "
        "در مدل طبقه بندی با استفاده از داده های آموزشی انجام می شود "
    ) * 6
    assert is_garbled_persian_text(healthy) is False

    # Too few Persian words (e.g., mostly English paper with a tiny citation) -> never flagged
    assert is_garbled_persian_text("صیخدت ذوفن هکبش") is False
