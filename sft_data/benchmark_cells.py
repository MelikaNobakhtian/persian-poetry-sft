"""
The benchmark's prompt machinery, copied verbatim from the code cells of the
generation notebook used for the Qwen3-8B runs (cells 3, 4, 6, 8, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 25, 27, 28, 29, 30).

Do not edit by hand: these are the exact prompts the model was trained and
evaluated with. Only the file-path lines were changed (marked "# path").
Import `prompts` rather than this module; it silences the notebook's
validation printouts.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from config import WORK_DIR, REGISTRY_DIR

# ======================================================================
# notebook cell 3
# ======================================================================
# === 3. Imports ===============================================================
import re
import json
import time
import glob
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

# ======================================================================
# notebook cell 4
# ======================================================================
# === 4. Global configuration ==================================================
#OUTPUT_DIR = "/content/drive/MyDrive/new_poem/final_output"
OUTPUT_DIR = str(WORK_DIR / "poem_output")  # path

#EXAMPLES_PATH = "/content/drive/MyDrive/new_poem/examples.json"
EXAMPLES_PATH = str(REGISTRY_DIR / "examples.json")  # path

@dataclass(frozen=True)
class GenerationConfig:
    temperature: float = 1.0
    max_tokens: int = 4096

GEN_CONFIG = GenerationConfig()

print("Output dir:", OUTPUT_DIR)
print("Examples path:", EXAMPLES_PATH)
print("Generation config:", asdict(GEN_CONFIG))

# ======================================================================
# notebook cell 6
# ======================================================================
# === Poem-form grid (new, reduced) ==========================================
# 8 forms x 16 poems = 128 poems per (model, strategy).
POEM_FORMS: Dict[str, Dict[str, Any]] = {

    "ghazal": {
        "name_fa": "غزل",
        "lengths": [(5, 7), (8, 10)],
        "meters": ["فعلاتن فعلاتن فعلاتن فعلن", "مفاعلن فعلاتن مفاعلن فعلن"],
        "themes": ["عشق و دلتنگی", "عرفان و معنویت", "غم و اندوه", "توصیف معشوق"],
        "fixed_lines": None,
        "repeats": 1,
    },

    "qasideh": {
        "name_fa": "قصیده",
        "lengths": [(20, 25), (25, 30)],
        "meters": ["مفاعلن فعلاتن مفاعلن فعلن", "فعلاتن مفاعلن فعلن"],
        "themes": ["وصف طبیعت و فصل‌ها", "پند و اخلاق", "مدح و ستایش", "انتقاد از شرایط جامعه"],
        "fixed_lines": None,
        "repeats": 1,
    },

    "masnavi": {
        "name_fa": "مثنوی",
        "lengths": [(2, 12), (12, 22)],
        "meters": ["فعولن فعولن فعولن فعل", "فاعلاتن فاعلاتن فاعلن"],
        "themes": ["داستان عاشقانه", "حکایت اخلاقی", "داستان حماسی", "آموزه‌ها و مسائل عرفانی"],
        "fixed_lines": None,
        "repeats": 1,
    },

    "rubai": {
        "name_fa": "رباعی",
        "lengths": None,
        "meters": ["مفعول مفاعیل مفاعیل فعل"],
        "themes": ["عشق و شور", "فلسفه و هستی", "مرگ و فنا", "مسائل عرفانی"],
        "fixed_lines": 2,
        "repeats": 4,   # 1 meter * 4 themes * 4 repeats = 16
    },

    "dobayti": {
        "name_fa": "دوبیتی",
        "lengths": None,
        "meters": ["مفاعیلن مفاعیلن فعولن"],
        "themes": ["عشق و دلتنگی", "بی‌وفایی و سنگدلی معشوق", "سرور و شادی", "مسائل عرفانی"],
        "fixed_lines": 2,
        "repeats": 4,   # 1 meter * 4 themes * 4 repeats = 16
    },

    "sher_no": {
        "name_fa": "شعر نو (نیمایی/سپید)",
        "lengths": [(3, 6), (7, 10), (11, 14), (15, 18)],
        "meters": None,
        "themes": ["عشق و دلتنگی", "مشکلات اجتماعی", "بی‌وفایی و سنگدلی معشوق", "عرفان و معنویت"],
        "fixed_lines": None,
        "repeats": 1,   # 4 lengths * 4 themes = 16
    },

    "qeteh": {
        "name_fa": "قطعه",
        "lengths": [(2, 6), (7, 11)],
        "meters": ["مفعول فاعلات مفاعیل فاعلن", "مفاعلن فعلاتن مفاعلن فعلن"],
        "themes": ["پند و اخلاق", "دوستی و وفاداری", "حکایت اخلاقی", "مناظره و نامه‌نگاری"],
        "fixed_lines": None,
        "repeats": 1,
    },

    "takbeyt": {
        "name_fa": "تک‌ بیت",
        "lengths": None,
        "meters": [
            "فعلاتن فعلاتن فعلاتن فعلن", "مفاعلن فعلاتن مفاعلن فعلن",
            "مفاعیلن مفاعیلن فعولن", "فعلاتن مفاعلن فعلن",
        ],
        "themes": ["عشق و دلتنگی", "عرفان و معنویت", "وصف طبیعت و فصل‌ها", "انتقاد از شرایط جامعه"],
        "fixed_lines": 1,
        "repeats": 1,   # 4 meters * 4 themes = 16
    },
}

# ======================================================================
# notebook cell 8
# ======================================================================
# === Combinations builder (model/strategy-agnostic) =========================
def build_combinations(forms: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Expand every form into its full list of generation specs."""
    combos: List[Dict[str, Any]] = []
    global_idx = 0
    for form_key, cfg in forms.items():
        lengths = cfg.get("lengths") or [None]
        meters = cfg.get("meters") or [None]
        themes = cfg["themes"]
        fixed = cfg.get("fixed_lines")
        repeats = int(cfg.get("repeats", 1))

        per_form_idx = 0
        for length in lengths:
            for meter in meters:
                for theme in themes:
                    for _ in range(repeats):
                        global_idx += 1
                        per_form_idx += 1
                        spec: Dict[str, Any] = {
                            "form_key": form_key,
                            "form_name": cfg["name_fa"],
                            "theme": theme,
                            "meter": meter if meter is not None else "بدون وزن",
                        }
                        if fixed is not None:
                            spec["length_type"] = "fixed"
                            spec["length_low"] = fixed
                            spec["length_high"] = fixed
                        elif length is not None:
                            spec["length_type"] = "range"
                            spec["length_low"], spec["length_high"] = length
                        else:
                            raise ValueError(
                                f"Form '{form_key}' needs either 'lengths' or 'fixed_lines'."
                            )
                        spec["poem_id"] = f"{form_key}_{per_form_idx:04d}"
                        spec["global_idx"] = global_idx
                        combos.append(spec)
    return combos


# --- sanity check: 16 per form, 128 total ------------------------------------
_combos = build_combinations(POEM_FORMS)
from collections import Counter as _Counter
_counts = _Counter(c["form_key"] for c in _combos)
for k, cfg in POEM_FORMS.items():
    print(f"{cfg['name_fa']:<22} {_counts[k]:>3} poems")
print("-" * 32)
print(f"{'TOTAL':<22} {len(_combos):>3} poems")

# ======================================================================
# notebook cell 10
# ======================================================================
# === Zero-shot prompts (verbatim from Prompt_formats.ipynb) =================
DEFAULT_SYSTEM = (
    "شما یک شاعر چیره‌دست فارسی هستید. "
    "بر پایهٔ قالب، موضوع و مشخصاتِ داده‌شده، شعری اصیل و تازه بسرایید."
)
SHER_NO_SYSTEM = (
    "شما یک شاعر نوگرای فارسی هستید. "
    "بر پایهٔ موضوع و مشخصاتِ داده‌شده، شعری نو و تازه بسرایید."
)

# Reusable user-prompt templates (task only — no persona).
_TPL_BAYT = """یک {form_fa} با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: {form_fa}
- وزن: {meter}
- تعداد ابیات: دقیقاً بین {length_low} تا {length_high} بیت

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود.
فقط متن شعر را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_FIXED = """یک {form_fa} با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: {form_fa}
- وزن: {meter}
- تعداد ابیات: دقیقاً ۲ بیت ({form_fa})

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود.
فقط متن شعر را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_SHER_NO = """یک شعر نو (نیمایی/سپید) با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: شعر نو (بدون وزن عروضی اجباری)
- تعداد مصرع‌ها: دقیقاً بین {length_low} تا {length_high} مصرع

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود.
فقط متن شعر را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_TAKBEYT = """یک تک‌ بیت ناب با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: تک‌ بیت (فقط یک بیت)
- وزن: {meter}

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود.
فقط متن تک‌ بیت را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

# ======================================================================
# notebook cell 12
# ======================================================================
# === One-shot prompts (verbatim from Prompt_formats.ipynb) ==================
_ONE_SHOT_SYSTEM_SUFFIX = (
    " برای مشخصاتِ داده‌شده، یک نمونه شعرِ هم‌وزن و هم‌قالب نیز به شما داده می‌شود؛ "
    "تنها از قالب، وزن و شیوهٔ قافیهٔ آن الگو بگیرید، نه از موضوع، و آن را رونویسی نکنید."
)

DEFAULT_SYSTEM_1S = DEFAULT_SYSTEM + _ONE_SHOT_SYSTEM_SUFFIX
SHER_NO_SYSTEM_1S = SHER_NO_SYSTEM + _ONE_SHOT_SYSTEM_SUFFIX

# One-shot user templates — same structure as zero-shot + an example block.
# Extra placeholder: {example}

_TPL_BAYT_1S = """نمونهٔ زیر یک {form_fa} هم‌وزن و هم‌قالب با مشخصاتِ خواسته‌شده است (تنها برای الگوگیری از قالب، وزن و قافیه؛ نه موضوع):

«««
{example}
»»»

یک {form_fa} با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: {form_fa}
- وزن: {meter}
- تعداد ابیات: دقیقاً بین {length_low} تا {length_high} بیت

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود؛ و از واژگان، قافیه، ردیف و محتوای نمونه رونویسی نکنید.
فقط متن شعر را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_FIXED_1S = """نمونهٔ زیر یک {form_fa} هم‌وزن و هم‌قالب با مشخصاتِ خواسته‌شده است (تنها برای الگوگیری از قالب، وزن و قافیه؛ نه موضوع):

«««
{example}
»»»

یک {form_fa} با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: {form_fa}
- وزن: {meter}
- تعداد ابیات: دقیقاً ۲ بیت ({form_fa})

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود؛ و از واژگان، قافیه، ردیف و محتوای نمونه رونویسی نکنید.
فقط متن شعر را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_SHER_NO_1S = """نمونهٔ زیر یک شعر نو هم‌قالب با مشخصاتِ خواسته‌شده است (تنها برای الگوگیری از زبان، لحن و ساختار سطربندی؛ نه موضوع):

«««
{example}
»»»

یک شعر نو (نیمایی/سپید) با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: شعر نو (بدون وزن عروضی اجباری)
- تعداد مصرع‌ها: دقیقاً بین {length_low} تا {length_high} مصرع

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود؛ و از واژگان و محتوای نمونه رونویسی نکنید.
فقط متن شعر را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_TAKBEYT_1S = """نمونهٔ زیر یک تک‌ بیت هم‌وزن با مشخصاتِ خواسته‌شده است (تنها برای الگوگیری از وزن و قافیه؛ نه موضوع):

«««
{example}
»»»

یک تک‌ بیت ناب با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: تک‌ بیت (فقط یک بیت)
- وزن: {meter}

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود؛ و از واژگان، قافیه و محتوای نمونه رونویسی نکنید.
فقط متن تک‌ بیت را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

# ======================================================================
# notebook cell 13
# ======================================================================
# === One-shot example registry: load, index, lookup, validate ===============
_NEUTRAL_METERS = {None, "", "بدون وزن", "آزاد"}


def _norm_meter(m: Optional[str]) -> Optional[str]:
    if m is None:
        return None
    m = re.sub(r"\s+", " ", str(m)).strip()
    return None if m in _NEUTRAL_METERS else m


def load_example_registry(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        registry = json.load(f)
    print(f"Loaded {len(registry)} examples from {path}")
    return registry


def build_example_index(registry: List[Dict[str, Any]]
                        ) -> Dict[Tuple[str, Optional[str]], Dict[str, Any]]:
    """Map (form_key, normalized_meter) -> example. Later entries override earlier."""
    index: Dict[Tuple[str, Optional[str]], Dict[str, Any]] = {}
    for ex in registry:
        if not str(ex.get("poem", "")).strip():
            continue  # unfilled slot -> not indexed
        index[(ex["form_key"], _norm_meter(ex.get("meter")))] = ex
    return index


def lookup_example(spec: Dict[str, Any], index, strict: bool = True) -> Optional[Dict[str, Any]]:
    fk = spec["form_key"]
    key = (fk, _norm_meter(spec.get("meter")))
    if key in index:
        return index[key]
    form_level = [v for (f, _m), v in index.items() if f == fk]
    if form_level:
        if strict and key[1] is not None:
            raise KeyError(
                f"No example for form='{fk}', meter='{spec.get('meter')}'. "
                f"Available meters for this form: {[m for (f, m) in index if f == fk]}"
            )
        return form_level[0]
    if strict:
        raise KeyError(f"No example registered for form='{fk}'. Fill the registry.")
    return None


def validate_example_registry(forms: Dict[str, Any], registry: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Check every (form, meter) cell needed by the generation grid is covered."""
    index = build_example_index(registry)
    needed = set()
    for fk, cfg in forms.items():
        meters = cfg.get("meters") or [None]
        for m in meters:
            needed.add((fk, _norm_meter(m)))
    missing = sorted(needed - set(index.keys()))
    extra = sorted(set(index.keys()) - needed)

    print(f"cells needed: {len(needed)} | covered: {len(needed) - len(missing)} | missing: {len(missing)}")
    if missing:
        print("MISSING examples for:")
        for fk, m in missing:
            print(f"   - form={fk}  meter={m}")
    if extra:
        print("Unused examples in registry (not needed by current grid):")
        for fk, m in extra:
            print(f"   - form={fk}  meter={m}")
    if not missing:
        print("OK: full coverage for the current POEM_FORMS grid.")
    return {"missing": missing, "extra": extra, "index": index}

# ======================================================================
# notebook cell 14
# ======================================================================
# === Load & validate the one-shot example registry ===========================
EXAMPLE_REGISTRY = load_example_registry(EXAMPLES_PATH)
_registry_report = validate_example_registry(POEM_FORMS, EXAMPLE_REGISTRY)
EXAMPLE_INDEX = _registry_report["index"]

# ======================================================================
# notebook cell 15
# ======================================================================
# === Prompt-builder dispatch tables (zero-shot & one-shot) ===================
_ZS_TPL_BY_FORM: Dict[str, str] = {
    "ghazal": _TPL_BAYT, "qasideh": _TPL_BAYT, "masnavi": _TPL_BAYT, "qeteh": _TPL_BAYT,
    "rubai": _TPL_FIXED, "dobayti": _TPL_FIXED,
    "sher_no": _TPL_SHER_NO,
    "takbeyt": _TPL_TAKBEYT,
}
_OS_TPL_BY_FORM: Dict[str, str] = {
    "ghazal": _TPL_BAYT_1S, "qasideh": _TPL_BAYT_1S, "masnavi": _TPL_BAYT_1S, "qeteh": _TPL_BAYT_1S,
    "rubai": _TPL_FIXED_1S, "dobayti": _TPL_FIXED_1S,
    "sher_no": _TPL_SHER_NO_1S,
    "takbeyt": _TPL_TAKBEYT_1S,
}
_SYS_ZS_BY_FORM: Dict[str, str] = {fk: (SHER_NO_SYSTEM if fk == "sher_no" else DEFAULT_SYSTEM)
                                  for fk in POEM_FORMS}
_SYS_OS_BY_FORM: Dict[str, str] = {fk: (SHER_NO_SYSTEM_1S if fk == "sher_no" else DEFAULT_SYSTEM_1S)
                                   for fk in POEM_FORMS}


def _fmt_kwargs(spec: Dict[str, Any], forms: Dict[str, Any]) -> Dict[str, Any]:
    cfg = forms[spec["form_key"]]
    meter = spec["meter"]
    return dict(
        form_fa=cfg["name_fa"],
        theme=spec["theme"],
        meter="آزاد" if meter == "بدون وزن" else meter,
        length_low=spec.get("length_low", ""),
        length_high=spec.get("length_high", ""),
    )


def build_zero_shot_prompt(spec: Dict[str, Any], forms: Dict[str, Any]) -> Tuple[str, str]:
    """(system_prompt, user_prompt) for the zero-shot strategy."""
    fk = spec["form_key"]
    system_prompt = _SYS_ZS_BY_FORM[fk]
    user_prompt = _ZS_TPL_BY_FORM[fk].format(**_fmt_kwargs(spec, forms))
    return system_prompt, user_prompt


def build_one_shot_prompt(spec: Dict[str, Any], forms: Dict[str, Any],
                          example_index: Dict[Tuple[str, Optional[str]], Dict[str, Any]],
                          strict: bool = True) -> Tuple[str, str]:
    """(system_prompt, user_prompt) for the one-shot strategy.

    Looks up the fixed example for (form_key, meter) and injects it into the
    same task block used in zero-shot. Annotates `spec` in place with
    example_id/example_source so run_generation logs them.
    """
    fk = spec["form_key"]
    system_prompt = _SYS_OS_BY_FORM[fk]
    ex = lookup_example(spec, example_index, strict=strict)

    if ex is None:  # only reachable when strict=False
        spec["example_id"] = None
        spec["example_source"] = None
        return build_zero_shot_prompt(spec, forms)  # degrade to zero-shot

    spec["example_id"] = ex.get("example_id")
    spec["example_source"] = ex.get("source")

    kwargs = _fmt_kwargs(spec, forms)
    kwargs["example"] = str(ex["poem"]).strip()
    user_prompt = _OS_TPL_BY_FORM[fk].format(**kwargs)
    return system_prompt, user_prompt

# ======================================================================
# notebook cell 17
# ======================================================================
# === Meter info: taf'ilat -> per-foot syllable-weight pattern ================
# Convention matches the classical scansion table (— = long, U = short) rather
# than a single flattened multi-foot string -- each taf'ila keeps its own
# pattern on one line, so there is no cross-string positional alignment to
# get wrong (and nothing for a bidi renderer to visually scramble).
# Verified against the user's own per-foot and per-meter syllable counts.
_FOOT_PATTERN: Dict[str, str] = {
    "فعولن": "U — —",       "فعل": "— —",
    "مفاعیلن": "U — — —",   "مفاعلن": "U — U —",
    "فعلاتن": "U U — —",    "فعلن": "— —",
    "مفعول": "— — U",       "فاعلات": "— U — U",
    "مفاعیل": "U — — U",    "فاعلن": "— U —",
    "فاعلاتن": "— U — —",
}
_FOOT_SYLL: Dict[str, int] = {k: len(v.split()) for k, v in _FOOT_PATTERN.items()}

METER_INFO: Dict[str, Dict[str, Any]] = {}
for _cfg in POEM_FORMS.values():
    for _m in (_cfg.get("meters") or []):
        if _m and _m not in METER_INFO:
            _feet = _m.split()
            _per_foot = [(f, _FOOT_PATTERN[f], _FOOT_SYLL[f]) for f in _feet]
            METER_INFO[_m] = {
                "per_foot": _per_foot,
                "syllable_count": sum(c for _, _, c in _per_foot),
            }

for _m, _info in METER_INFO.items():
    print(f"{_m:35s} | total {_info['syllable_count']:2d} syll")
    for _f, _p, _c in _info["per_foot"]:
        print(f"    {_f:10s} -> {_p}   ({_c})")

# ======================================================================
# notebook cell 18
# ======================================================================
# === Per-form structural descriptions (from the instruction-mode doc table) ===
FORM_STRUCTURE_DESC: Dict[str, str] = {
    "ghazal": "غزل در اصطلاح شعری به قالبی مشخص از شعر، متشکل از چند بیت متحدالوزن اطلاق می‌شود که مصراع اول بیت نخست آن با مصراع‌های زوج هم‌قافیه است.",
    "qasideh": "در قالب شعری قصیده مصراع اول با مصراع‌های زوج هم‌قافیه است.",
    "masnavi": "در قالب مثنوی هر بیت دارای قافیه‌ای جداگانه است و به همین دلیل به آن مثنوی (دو تا دو تا) گفته می‌شود.",
    "rubai": "رباعی نوعی شعر است دارای دو بیت است که در چهار مصراع که جز مصراع سوم دیگر مصراع‌ها هم قافیه هستند.",
    "dobayti": "دوبیتی شعری یازده هجایی مرکب از چهار مصراع است که همه بر یک قافیه (جز مصرعِ سوّم که آوردن قافیه در آن اختیاری است) است.",
    "qeteh": "قطعه شعری است فقط مصراع‌های دوم بیت‌ها با هم هم‌قافیه هستند. به این معنا که در بیت اول، تنها مصراع دوم قافیه دارد و مصراع اول بی‌قافیه است.",
    "takbeyt": "تک بیت شعری است که یک بیت دارد و معنای آن مستقل است. در تک‌بیت دو مصراع می‌توانند هم‌قافیه باشند یا نباشند.",
    "sher_no": "شعر نو، شعری است که از قالب‌های اشعار کهن فارسی مانند غزل، مثنوی، قطعه و... فاصله گرفته است. در شعر نو، شاعر مانند شاعران کلاسیک، ناچار به رعایت قواعد محدود و خاصِ وزن عروضی و قافیه نیست و دست بازتری دارد.",
}

# ======================================================================
# notebook cell 19
# ======================================================================
# === Instruction-mode system prompts (base + suffix, matching one-shot pattern) ====
_INSTRUCTION_SYSTEM_SUFFIX = (
    " برای مشخصاتِ داده‌شده، توضیح دقیق ساختار قالب و وزن "
    "(به‌صورت ارکان عروضی و الگوی هجایی هر رکن) نیز داده می‌شود؛ "
    "شعر باید کاملاً منطبق با این قواعد باشد."
)
_INSTRUCTION_SHER_NO_SUFFIX = (
    " برای مشخصاتِ داده‌شده، توضیح ساختار قالب نیز داده می‌شود."
)

INSTRUCTION_SYSTEM = DEFAULT_SYSTEM + _INSTRUCTION_SYSTEM_SUFFIX
INSTRUCTION_SHER_NO_SYSTEM = SHER_NO_SYSTEM + _INSTRUCTION_SHER_NO_SUFFIX


# === Instruction-mode user templates ===============================================
# Extra placeholders beyond zero-shot: {structure_desc}, {feet_block}, {syllable_count}
# `feet_block` pairs each taf'ila with its OWN pattern on one line -- no separate
# multi-foot string to align by position (see rationale: RTL/LTR readability +
# removes any implicit foot/pattern correspondence ambiguity).
# By design: no example poem, no example mesra, no real lexical syllables --
# purely symbolic rules, to keep this strategy a clean contrast to one-shot.

_TPL_INSTRUCTION_BAYT = """[قالب]
قالب: {form_fa}
توضیح ساختار: {structure_desc}
تعداد ابیات: دقیقاً بین {length_low} تا {length_high} بیت (هر بیت شامل دو مصراع)

[وزن]
وزن: {meter}
ارکان و الگوی هجایی هر رکن (— = هجای بلند، U = هجای کوتاه):
{feet_block}
تعداد کل هجا در هر مصراع: دقیقاً {syllable_count} هجا
همهٔ مصراع‌های شعر باید دقیقاً همین توالی ارکان و هجاها را داشته باشند.
قافیه و ردیف را خودتان متناسب با ساختار بالا انتخاب کنید و در سراسر شعر یکدست حفظ کنید.

[موضوع]
{theme}

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود.
فقط متن شعر را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_INSTRUCTION_FIXED = """[قالب]
قالب: {form_fa}
توضیح ساختار: {structure_desc}
تعداد ابیات: دقیقاً ۲ بیت ({form_fa})

[وزن]
وزن: {meter}
ارکان و الگوی هجایی هر رکن (— = هجای بلند، U = هجای کوتاه):
{feet_block}
تعداد کل هجا در هر مصراع: دقیقاً {syllable_count} هجا
همهٔ مصراع‌های شعر باید دقیقاً همین توالی ارکان و هجاها را داشته باشند.
قافیه و ردیف را خودتان متناسب با ساختار بالا انتخاب کنید و در سراسر شعر یکدست حفظ کنید.

[موضوع]
{theme}

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود.
فقط متن شعر را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_INSTRUCTION_TAKBEYT = """[قالب]
قالب: تک‌ بیت (فقط یک بیت)
توضیح ساختار: {structure_desc}

[وزن]
وزن: {meter}
ارکان و الگوی هجایی هر رکن (— = هجای بلند، U = هجای کوتاه):
{feet_block}
تعداد کل هجا در هر مصراع: دقیقاً {syllable_count} هجا
هر دو مصراع باید دقیقاً همین توالی ارکان و هجاها را داشته باشند.

[موضوع]
{theme}

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود.
فقط متن تک‌ بیت را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_INSTRUCTION_SHER_NO = """[قالب]
قالب: شعر نو (نیمایی/سپید)
توضیح ساختار: {structure_desc}
تعداد مصرع‌ها: دقیقاً بین {length_low} تا {length_high} مصرع

[موضوع]
{theme}

لطفاً شعری نو و بدیع بسرایید، نه شعری از پیش موجود.
فقط متن شعر را بنویسید، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

# ======================================================================
# notebook cell 20
# ======================================================================
# === Instruction-mode prompt builder (same interface as build_zero_shot_prompt) ====
_INSTR_TPL_BY_FORM: Dict[str, str] = {
    "ghazal": _TPL_INSTRUCTION_BAYT, "qasideh": _TPL_INSTRUCTION_BAYT,
    "masnavi": _TPL_INSTRUCTION_BAYT, "qeteh": _TPL_INSTRUCTION_BAYT,
    "rubai": _TPL_INSTRUCTION_FIXED, "dobayti": _TPL_INSTRUCTION_FIXED,
    "sher_no": _TPL_INSTRUCTION_SHER_NO,
    "takbeyt": _TPL_INSTRUCTION_TAKBEYT,
}
_INSTR_SYS_BY_FORM: Dict[str, str] = {
    fk: (INSTRUCTION_SHER_NO_SYSTEM if fk == "sher_no" else INSTRUCTION_SYSTEM)
    for fk in POEM_FORMS
}


def _render_feet_block(per_foot: List[Tuple[str, str, int]]) -> str:
    """One line per taf'ila: name -> its own pattern (syllable count). No
    positional alignment across a long combined string is required."""
    lines = []
    for i, (foot, pattern, count) in enumerate(per_foot, 1):
        lines.append(f"  {i}. {foot} → {pattern}   ({count} هجا)")
    return "\n".join(lines)


def build_instruction_prompt(spec: Dict[str, Any], forms: Dict[str, Any]) -> Tuple[str, str]:
    """(system_prompt, user_prompt) for the instruction strategy.

    Gives explicit structural rules (FORM_STRUCTURE_DESC) and, where the form
    has a meter, each taf'ila paired one-per-line with its own syllable-weight
    pattern (METER_INFO) -- no example poem, no example mesra, no lexical
    syllables (see design rationale in the markdown cell above).
    """
    fk = spec["form_key"]
    cfg = forms[fk]
    system_prompt = _INSTR_SYS_BY_FORM[fk]
    meter = spec["meter"]

    kwargs = dict(
        form_fa=cfg["name_fa"],
        theme=spec["theme"],
        meter=meter,
        length_low=spec.get("length_low", ""),
        length_high=spec.get("length_high", ""),
        structure_desc=FORM_STRUCTURE_DESC[fk],
    )
    if meter != "بدون وزن":
        info = METER_INFO[meter]
        kwargs["feet_block"] = _render_feet_block(info["per_foot"])
        kwargs["syllable_count"] = info["syllable_count"]

    user_prompt = _INSTR_TPL_BY_FORM[fk].format(**kwargs)
    return system_prompt, user_prompt


# --- sanity check: every combo in the grid must resolve without error --------
_instr_combos = build_combinations(POEM_FORMS)
for _spec in _instr_combos:
    build_instruction_prompt(dict(_spec), POEM_FORMS)
print(f"instruction prompts resolved for all {len(_instr_combos)} combinations.")

# ======================================================================
# notebook cell 22
# ======================================================================
# === CoT system prompts (base + suffix) ======================================
_COT_SYSTEM_SUFFIX = (
    " پیش از سرودن، باید شعر را از نظر وزن، قافیه و ردیف، ساختار قالب، و نیز "
    "معنا و زیبایی‌شناسی و آرایه‌های ادبی تحلیل کنید و سپس بر پایهٔ همان تحلیل شعر را بسرایید. "
    "تحلیل و شعر را در همان قالبِ خروجیِ داده‌شده در انتهای پرامپت برگردانید."
)
_COT_SHER_NO_SUFFIX = (
    " پیش از سرودن، باید شعر را از نظر ساختار و سطربندی، و نیز معنا و زیبایی‌شناسی و "
    "آرایه‌های ادبی تحلیل کنید و سپس بر پایهٔ همان تحلیل شعر را بسرایید. "
    "تحلیل و شعر را در همان قالبِ خروجیِ داده‌شده در انتهای پرامپت برگردانید."
)
COT_SYSTEM = DEFAULT_SYSTEM + _COT_SYSTEM_SUFFIX
COT_SHER_NO_SYSTEM = SHER_NO_SYSTEM + _COT_SHER_NO_SUFFIX

# Output shape shown ONLY here (at the end of the user prompt), as an example
# object -- the system prompt only refers to "the given output format".
_JSON_SHAPE = (
    "قالب خروجی دقیقاً به این شکل باشد (و هیچ متن دیگری بیرون از آن نوشته نشود):\n"
    "{{\n"
    '  "analysis": "تحلیل وزن، قافیه/ردیف، ساختار، و نیز معنا، زیبایی‌شناسی و آرایه‌های ادبی در چند جمله",\n'
    '  "poem": "متن کامل شعر؛ هر مصراع در یک خط جدا با \\n"\n'
    "}}"
)

_TPL_COT_BAYT = """یک {form_fa} با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: {form_fa}
- وزن: {meter}
- تعداد ابیات: دقیقاً بین {length_low} تا {length_high} بیت

ابتدا وزن ({meter})، الگوی قافیه و ردیف، و ساختار کلی شعر را تحلیل کنید، و همچنین به معنا، زیبایی‌شناسی و آرایه‌های ادبی (مانند تشبیه، استعاره، ایهام و جز آن) بپردازید؛ سپس بر پایهٔ همان تحلیل، شعری نو و بدیع بسرایید (نه شعری از پیش موجود).

""" + _JSON_SHAPE

_TPL_COT_FIXED = """یک {form_fa} با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: {form_fa}
- وزن: {meter}
- تعداد ابیات: دقیقاً ۲ بیت ({form_fa})

ابتدا وزن ({meter})، الگوی قافیه (مصراع‌های ۱، ۲ و ۴ هم‌قافیه؛ مصراع ۳ اختیاری) و ساختار شعر را تحلیل کنید، و همچنین به معنا، زیبایی‌شناسی و آرایه‌های ادبی بپردازید؛ سپس بر پایهٔ همان تحلیل، شعری نو و بدیع بسرایید (نه شعری از پیش موجود).

""" + _JSON_SHAPE

_TPL_COT_TAKBEYT = """یک تک‌ بیت ناب با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: تک‌ بیت (فقط یک بیت)
- وزن: {meter}

ابتدا وزن ({meter}) و وضعیت قافیهٔ دو مصراع را تحلیل کنید، و همچنین به معنا، زیبایی‌شناسی و آرایه‌های ادبی بپردازید؛ سپس بر پایهٔ همان تحلیل، تک‌بیتی نو و بدیع بسرایید (نه شعری از پیش موجود).

""" + _JSON_SHAPE

_TPL_COT_SHER_NO = """یک شعر نو (نیمایی/سپید) با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: شعر نو (بدون وزن عروضی اجباری)
- تعداد مصرع‌ها: دقیقاً بین {length_low} تا {length_high} مصرع

ابتدا لحن و زبانِ مناسب موضوع و ساختار سطربندی شعر نو را تحلیل کنید، و همچنین به معنا، زیبایی‌شناسی و آرایه‌های ادبی بپردازید؛ سپس بر پایهٔ همان تحلیل، شعری نو و بدیع بسرایید (نه شعری از پیش موجود).

""" + _JSON_SHAPE

# ======================================================================
# notebook cell 23
# ======================================================================
# === CoT prompt builder + robust JSON response parser =======================
_COT_TPL_BY_FORM: Dict[str, str] = {
    "ghazal": _TPL_COT_BAYT, "qasideh": _TPL_COT_BAYT,
    "masnavi": _TPL_COT_BAYT, "qeteh": _TPL_COT_BAYT,
    "rubai": _TPL_COT_FIXED, "dobayti": _TPL_COT_FIXED,
    "sher_no": _TPL_COT_SHER_NO,
    "takbeyt": _TPL_COT_TAKBEYT,
}
_COT_SYS_BY_FORM: Dict[str, str] = {
    fk: (COT_SHER_NO_SYSTEM if fk == "sher_no" else COT_SYSTEM) for fk in POEM_FORMS
}


def build_cot_prompt(spec: Dict[str, Any], forms: Dict[str, Any]) -> Tuple[str, str]:
    fk = spec["form_key"]
    cfg = forms[fk]
    system_prompt = _COT_SYS_BY_FORM[fk]
    meter = spec["meter"]
    kwargs = dict(
        form_fa=cfg["name_fa"], theme=spec["theme"],
        meter="آزاد" if meter == "بدون وزن" else meter,
        length_low=spec.get("length_low", ""), length_high=spec.get("length_high", ""),
    )
    user_prompt = _COT_TPL_BY_FORM[fk].format(**kwargs)
    return system_prompt, user_prompt


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_KV_FALLBACK_RE = re.compile(
    r'"(?P<key>analysis|poem)"\s*:\s*"(?P<val>(?:[^"\\]|\\.)*)"', re.DOTALL
)


def parse_cot_response(raw_text: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    """Parse a CoT response into {"poem", "analysis", "cot_json_ok"}.

    Tries strict JSON first (after stripping markdown fences), then a
    regex key-value fallback, then finally falls back to treating the
    entire raw text as the poem (analysis=None) so a malformed response
    never silently loses the poem -- it just gets flagged as unparsed.
    """
    text = (raw_text or "").strip()
    stripped = _FENCE_RE.sub("", text).strip()

    # attempt 1: direct JSON parse
    for candidate in (stripped, text):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict) and "poem" in obj:
                return {"poem": obj.get("poem"), "analysis": obj.get("analysis"),
                        "cot_json_ok": True}
        except Exception:
            pass

    # attempt 2: find the first {...} block and parse that
    m = _JSON_OBJ_RE.search(stripped)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "poem" in obj:
                return {"poem": obj.get("poem"), "analysis": obj.get("analysis"),
                        "cot_json_ok": True}
        except Exception:
            pass

    # attempt 3: regex key-value fallback (handles minor JSON malformation)
    kv = {mm.group("key"): mm.group("val") for mm in _KV_FALLBACK_RE.finditer(stripped)}
    if "poem" in kv:
        poem = kv["poem"].encode().decode("unicode_escape") if "\\n" in kv["poem"] else kv["poem"]
        analysis = kv.get("analysis")
        return {"poem": poem, "analysis": analysis, "cot_json_ok": False}

    # attempt 4: give up on structure, keep the raw text as the poem
    return {"poem": text, "analysis": None, "cot_json_ok": False}

# ======================================================================
# notebook cell 25
# ======================================================================
# === CoT-specific generation config (higher max_tokens: analysis + poem) =====
COT_GEN_CONFIG = GenerationConfig(
    temperature=GEN_CONFIG.temperature,   # same temperature as every other strategy
    max_tokens=GEN_CONFIG.max_tokens * 2, # room for "analysis" + "poem" together
)
print("COT_GEN_CONFIG:", COT_GEN_CONFIG)

# ======================================================================
# notebook cell 27
# ======================================================================
# === Completion seed data path ===============================================
#COMPLETION_SEEDS_PATH = "/content/drive/MyDrive/new_poem/completion_seeds.json"
COMPLETION_SEEDS_PATH = str(REGISTRY_DIR / "completion_seeds.json")  # path

# === Completion system prompt (base + suffix) ================================
_COMPLETION_SYSTEM_SUFFIX = (
    " بخش آغازینِ شعر (بیت یا مصراع نخست) به شما داده می‌شود؛ شما ادامهٔ آن را می‌سرایید."
)
COMPLETION_SYSTEM = DEFAULT_SYSTEM + _COMPLETION_SYSTEM_SUFFIX
COMPLETION_SHER_NO_SYSTEM = SHER_NO_SYSTEM + _COMPLETION_SYSTEM_SUFFIX

# === Completion user templates ===============================================
# Same info block as zero-shot, then: "the opening is given, continue it."
# {seed} = the given opening (beyt / mesra / line).

_TPL_COMPLETION_BAYT = """یک {form_fa} با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: {form_fa}
- وزن: {meter}
- تعداد ابیات: دقیقاً بین {length_low} تا {length_high} بیت

بیت نخستِ این شعر داده شده است:

«««
{seed}
»»»

بر پایهٔ همین بیت نخست و مشخصات بالا، بقیهٔ شعر را بسرایید. شعر باید نو و بدیع باشد.
فقط ادامهٔ شعر را بنویسید (بیت نخستِ داده‌شده را دوباره ننویسید)، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_COMPLETION_FIXED = """یک {form_fa} با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: {form_fa}
- وزن: {meter}
- تعداد ابیات: دقیقاً ۲ بیت ({form_fa})

بیت نخستِ این شعر داده شده است:

«««
{seed}
»»»

بر پایهٔ همین بیت نخست و مشخصات بالا، بقیهٔ شعر را بسرایید. شعر باید نو و بدیع باشد.
فقط ادامهٔ شعر را بنویسید (بیت نخستِ داده‌شده را دوباره ننویسید)، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_COMPLETION_TAKBEYT = """یک تک‌ بیت ناب با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: تک‌ بیت (فقط یک بیت)
- وزن: {meter}

مصراع نخستِ این تک‌بیت داده شده است:

«««
{seed}
»»»

بر پایهٔ همین مصراع نخست و مشخصات بالا، مصراع دوم را بسرایید. شعر باید نو و بدیع باشد.
فقط مصراع دوم را بنویسید (مصراع نخستِ داده‌شده را دوباره ننویسید)، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

_TPL_COMPLETION_SHER_NO = """یک شعر نو (نیمایی/سپید) با مشخصات زیر بسرایید:
- موضوع: {theme}
- قالب: شعر نو (بدون وزن عروضی اجباری)
- تعداد مصرع‌ها: دقیقاً بین {length_low} تا {length_high} مصرع

سطر نخستِ این شعر داده شده است:

«««
{seed}
»»»

بر پایهٔ همین سطر نخست و مشخصات بالا، بقیهٔ شعر را بسرایید. شعر باید نو و بدیع باشد.
فقط ادامهٔ شعر را بنویسید (سطر نخستِ داده‌شده را دوباره ننویسید)، بدون هیچ توضیح، عنوان یا نشانه‌گذاری اضافی."""

# ======================================================================
# notebook cell 28
# ======================================================================
# === Completion seed registry: load, index, lookup, validate ===============
# Keyed by (form_key, meter, theme) -- EXACT theme match (unlike one-shot's
# deliberately neutral theme): a completion seed should continue on-topic.

_NEUTRAL_METERS = {None, "", "بدون وزن", "آزاد"}


def _norm_text(s):
    if s is None:
        return None
    s = str(s).replace("\u200c", "").replace("\u064a", "\u06cc")  # strip ZWNJ, normalize ye
    return re.sub(r"\s+", " ", s).strip()


def _norm_meter(m):
    m = _norm_text(m)
    return None if m in _NEUTRAL_METERS else m


def load_completion_registry(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        registry = json.load(f)
    print(f"Loaded {len(registry)} completion seeds from {path}")
    return registry


def build_completion_index(registry: List[Dict[str, Any]]
                           ) -> Dict[Tuple[str, Optional[str], str], Dict[str, Any]]:
    index = {}
    for seed in registry:
        if not str(seed.get("poem", "")).strip():
            continue
        key = (seed["form_key"], _norm_meter(seed.get("meter")), _norm_text(seed["theme"]))
        index[key] = seed
    return index


def lookup_completion_seed(spec: Dict[str, Any], index, strict: bool = True) -> Optional[Dict[str, Any]]:
    fk = spec["form_key"]
    key = (fk, _norm_meter(spec.get("meter")), _norm_text(spec["theme"]))
    if key in index:
        return index[key]
    if strict:
        raise KeyError(
            f"No completion seed for form='{fk}', meter='{spec.get('meter')}', "
            f"theme='{spec['theme']}'."
        )
    return None


def validate_completion_registry(forms: Dict[str, Any], registry: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Check every (form, meter, theme) cell needed by the generation grid is covered."""
    index = build_completion_index(registry)
    needed = set()
    for fk, cfg in forms.items():
        meters = cfg.get("meters") or [None]
        for m in meters:
            for th in cfg["themes"]:
                needed.add((fk, _norm_meter(m), _norm_text(th)))
    missing = sorted(needed - set(index.keys()))
    print(f"cells needed: {len(needed)} | covered: {len(needed) - len(missing)} | missing: {len(missing)}")
    if missing:
        print("MISSING completion seeds for:")
        for fk, m, th in missing:
            print(f"   - form={fk}  meter={m}  theme={th}")
    else:
        print("OK: full coverage for the current POEM_FORMS grid.")
    return {"missing": missing, "index": index}

# ======================================================================
# notebook cell 29
# ======================================================================
# === Load & validate the completion seed registry ============================
COMPLETION_SEED_REGISTRY = load_completion_registry(COMPLETION_SEEDS_PATH)
_completion_report = validate_completion_registry(POEM_FORMS, COMPLETION_SEED_REGISTRY)
COMPLETION_SEED_INDEX = _completion_report["index"]

# ======================================================================
# notebook cell 30
# ======================================================================
# === Completion prompt builder + response parser =============================
_COMPLETION_TPL_BY_FORM: Dict[str, str] = {
    "ghazal": _TPL_COMPLETION_BAYT, "qasideh": _TPL_COMPLETION_BAYT,
    "masnavi": _TPL_COMPLETION_BAYT, "qeteh": _TPL_COMPLETION_BAYT,
    "rubai": _TPL_COMPLETION_FIXED, "dobayti": _TPL_COMPLETION_FIXED,
    "sher_no": _TPL_COMPLETION_SHER_NO,
    "takbeyt": _TPL_COMPLETION_TAKBEYT,
}
_COMPLETION_SYS_BY_FORM: Dict[str, str] = {
    fk: (COMPLETION_SHER_NO_SYSTEM if fk == "sher_no" else COMPLETION_SYSTEM)
    for fk in POEM_FORMS
}


def build_completion_prompt(spec: Dict[str, Any], forms: Dict[str, Any],
                            seed_index) -> Tuple[str, str]:
    """(system_prompt, user_prompt) for the completion strategy.

    Same info block as zero-shot, plus the given opening (seed) that the model
    must continue. Always does a strict seed lookup -- there is no sensible
    degraded prompt for completion without a seed. Annotates `spec` with
    completion_seed_id for logging.
    """
    fk = spec["form_key"]
    cfg = forms[fk]
    system_prompt = _COMPLETION_SYS_BY_FORM[fk]
    seed = lookup_completion_seed(spec, seed_index, strict=True)
    spec["completion_seed_id"] = seed["seed_id"]

    meter = spec["meter"]
    kwargs = dict(
        seed=seed["poem"].strip(),
        form_fa=cfg["name_fa"], theme=spec["theme"],
        meter="آزاد" if meter == "بدون وزن" else meter,
        length_low=spec.get("length_low", ""), length_high=spec.get("length_high", ""),
    )
    user_prompt = _COMPLETION_TPL_BY_FORM[fk].format(**kwargs)
    return system_prompt, user_prompt


def make_completion_response_parser(seed_index):
    """Return a response_parser(raw_text, spec) -> dict for run_generation.

    Splices the fixed seed and the model's continuation into a full poem,
    and keeps the seed + continuation available separately (e.g. to exclude
    the seed from Self-BLEU/Distinct-n, or to compare the continuation
    against a known original as a memorization probe).
    """
    def parser(raw_text: str, spec: Dict[str, Any]) -> Dict[str, Any]:
        seed = lookup_completion_seed(spec, seed_index, strict=True)
        seed_text = seed["poem"].strip()
        continuation = (raw_text or "").strip()
        if continuation.startswith(seed_text):
            continuation = continuation[len(seed_text):].lstrip("\n").strip()
        full_poem = f"{seed_text}\n{continuation}".strip() if continuation else seed_text
        return {
            "poem": full_poem,
            "completion_seed": seed_text,
            "completion_continuation": continuation,
            "completion_seed_id": seed["seed_id"],
        }
    return parser


# --- sanity check: every combo in the grid must resolve without error --------
_completion_combos = build_combinations(POEM_FORMS)
for _spec in _completion_combos:
    build_completion_prompt(dict(_spec), POEM_FORMS, COMPLETION_SEED_INDEX)
print(f"completion prompts resolved for all {len(_completion_combos)} combinations.")
