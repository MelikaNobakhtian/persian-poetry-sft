"""
Prompt builders for the five benchmark strategies, plus `ensure_meter_info`,
which extends the Instruction strategy's foot table to every corpus meter.

Everything comes from `benchmark_cells.py` (verbatim notebook code), so prompts
built here are byte-identical to the ones used to train and evaluate the model.

    from sft_data import prompts
    system, user = prompts.build_prompt("zero_shot", spec)
"""
import contextlib, io, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):   # notebook cells print validation stats
    import benchmark_cells as _cells

NS = vars(_cells)

POEM_FORMS = NS["POEM_FORMS"]
GEN_CONFIG = NS["GEN_CONFIG"]
COT_GEN_CONFIG = NS["COT_GEN_CONFIG"]
build_combinations = NS["build_combinations"]
build_zero_shot_prompt = NS["build_zero_shot_prompt"]
build_one_shot_prompt = NS["build_one_shot_prompt"]
build_instruction_prompt = NS["build_instruction_prompt"]
build_completion_prompt = NS["build_completion_prompt"]
build_cot_prompt = NS["build_cot_prompt"]
parse_cot_response = NS["parse_cot_response"]
EXAMPLE_INDEX = NS["EXAMPLE_INDEX"]
COMPLETION_SEED_INDEX = NS["COMPLETION_SEED_INDEX"]
lookup_completion_seed = NS["lookup_completion_seed"]
make_completion_response_parser = NS["make_completion_response_parser"]
METER_INFO = NS["METER_INFO"]
FORM_STRUCTURE_DESC = NS["FORM_STRUCTURE_DESC"]


def ensure_meter_info(meter):
    """Populate METER_INFO for any corpus meter whose feet all appear in the
    notebook's _FOOT_PATTERN, using that same per-foot table (identical
    construction to notebook cell 17, just not limited to POEM_FORMS' meters).
    Returns True if the meter is renderable for the Instruction strategy."""
    if not meter:
        return False
    if meter in METER_INFO:
        return True
    FP, FS = NS["_FOOT_PATTERN"], NS["_FOOT_SYLL"]
    feet = meter.split()
    if not all(f in FP for f in feet):
        return False
    per_foot = [(f, FP[f], FS[f]) for f in feet]
    METER_INFO[meter] = {"per_foot": per_foot,
                         "syllable_count": sum(c for _, _, c in per_foot)}
    return True


def build_prompt(strategy, spec, forms=None):
    """Uniform dispatch across strategies. Returns (system, user)."""
    forms = forms or POEM_FORMS
    if strategy == "zero_shot":
        return build_zero_shot_prompt(spec, forms)
    if strategy == "one_shot":
        return build_one_shot_prompt(spec, forms, EXAMPLE_INDEX, strict=True)
    if strategy == "instruction":
        return build_instruction_prompt(spec, forms)
    if strategy == "completion":
        return build_completion_prompt(spec, forms, COMPLETION_SEED_INDEX)
    if strategy == "cot":
        return build_cot_prompt(spec, forms)
    raise ValueError("unknown strategy: " + str(strategy))


if __name__ == "__main__":
    from collections import Counter
    combos = build_combinations(POEM_FORMS)
    print("combinations:", len(combos))
    print(Counter(c["form_key"] for c in combos))
    print("examples in registry        :", len(EXAMPLE_INDEX))
    print("completion seeds in registry:", len(COMPLETION_SEED_INDEX))
    print("meters with foot info       :", len(METER_INFO))
