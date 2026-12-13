"""Item intermediate representation (IR).

Every generated exercise is one immutable ``Item`` record.  Parameters are
stored as exact rational *strings* (``"1/5"``) or ints — never floats — so
the oracle can re-derive answers symbolically and replay is byte-exact.

Roles (see SPEC.md §3):
  * ``structure_concept`` — the object/process being studied
  * ``lens_concept``      — the viewpoint used to compute/interpret it
  * ``constraint_concept``— a side rule restricting valid answers
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any

from . import GENERATOR_VERSION

STRUCTURES: tuple[str, ...] = (
    "markov_2state",
    "recurrence_2d",
    # --- precalculus slice -------------------------------------------------
    "rational_function",
    "exp_log_function",
    "trig_function",
    "seq_series",
    # --- calculus slice ----------------------------------------------------
    "polynomial",
    "piecewise_function",
    "area_between_curves",
    "ode_model",
    # --- algebra-rules slice (exponent / radical / logarithm laws) -------
    "exponents",
    "radicals",
    "logarithms",
    "financial_math",
    "quantities",
    "modular_function",
    "quadratic",
    "affine_function",
    "function_composition",
    "analytic_geometry",
    "plane_geometry",
    "solid_geometry",
    "counting_probability",
    "statistics",
    "fused_problem",
    "quadratic_fusion",
)

# Valid (structure -> lenses / constraints) role assignments.  Anything not
# listed here is a generator error, not a drill in disguise.
STRUCTURE_LENSES: dict[str, tuple[str, ...]] = {
    "markov_2state": ("linear_system", "eigen", "closed_form", "recurrence"),
    "recurrence_2d": ("eigen", "closed_form", "geometric", "linear_system"),
    "rational_function": ("graph", "sign_chart", "partial_fractions", "evaluation",
                          "limit_at_hole", "derivative"),
    "exp_log_function": ("graph", "equation", "inverse", "growth", "derivative", "integral"),
    "trig_function": ("graph", "evaluation", "equation", "modeling", "derivative", "integral",
                      "tangent_graph", "identity"),
    "seq_series": ("identify", "closed_form", "sum", "equation"),
    "polynomial": ("critical_points", "tangent_line", "optimization", "integral", "division"),
    "piecewise_function": ("limits", "continuity", "derivative_at_junction",
                           "parameter_continuity"),
    "area_between_curves": ("area", "average_difference", "intersections", "setup_integral"),
    "ode_model": ("solve", "slope_at_point", "long_term", "doubling_time"),
    "exponents": ("simplify", "evaluate", "missing_exponent", "equivalent", "expansion"),
    "radicals": ("simplify", "product", "quotient", "rationalize"),
    "logarithms": ("expand", "condense", "evaluate", "equation"),
    "financial_math": ("amount", "rate", "time", "compare"),
    "quantities": ("scientific_notation", "unit_conversion", "rounding_error", "number_bases"),
    "modular_function": ("graph_features", "equation", "inequality", "values"),
    "quadratic": ("vertex_graph", "roots", "optimization_interval", "equation_value"),
    "affine_function": ("slope_intercept", "parallel_perpendicular", "zero_monotonic", "table_values"),
    "function_composition": ("composition_formula", "composition_evaluate", "composition_equation"),
    "analytic_geometry": ("line_equation", "circle_equation", "distance", "intersection", "linear_system"),
    "plane_geometry": ("triangle_metrics", "similarity", "circle_metrics", "transformation", "tiling"),
    "solid_geometry": ("volume", "surface_area", "similar_solids", "inscribed", "orthogonal_views"),
    "counting_probability": ("counting", "probability", "conditional_probability"),
    "statistics": ("measures", "quartiles", "frequency_table", "sampling_method"),
    "fused_problem": ("finance_sequences", "geometry_trig_area", "analytic_radical_area",
                      "counting_probability_urn", "statistics_probability",
                      "exponents_radicals", "logs_exponents_equation",
                      "quadratic_analytic_intersection", "composition_quadratic_equation",
                      "finance_log_doubling", "similarity_scaling"),
    "quadratic_fusion": ("with_trig", "with_exponentials", "with_logarithms",
                         "with_radicals", "with_exponents", "with_modular",
                         "with_rational", "with_composition", "with_sequences",
                         "with_finance", "with_analytic", "with_geometry",
                         "with_solids", "with_counting", "with_statistics",
                         "with_piecewise", "with_recurrence"),
}

STRUCTURE_CONSTRAINTS: dict[str, tuple[str, ...]] = {
    "markov_2state": ("stochastic", "non_negative", "convergent", "invertible", "none"),
    "recurrence_2d": ("non_negative", "invertible", "convergent", "none"),
    "rational_function": ("none", "has_hole", "has_vertical_asymptote",
                          "horizontal_asymptote", "multiple_root"),
    "exp_log_function": ("none", "growing", "decaying", "vertical_shift", "has_x_intercept"),
    "trig_function": ("none", "has_phase_shift", "integer_frequency",
                      "amplitude_gt_1", "touches_x_axis"),
    "seq_series": ("none", "increasing", "decreasing", "alternating", "fractional_terms"),
    "polynomial": ("none", "multiple_critical_root", "has_local_max", "has_local_min"),
    "piecewise_function": ("none", "continuous", "differentiable_at_junction", "corner_at_junction"),
    "area_between_curves": ("none", "two_intersections", "three_intersections", "constant_lower"),
    "ode_model": ("none", "stable_equilibrium", "unstable_equilibrium", "constant_solution"),
    "exponents": ("none", "negative_exponents", "fractional_exponents", "nested_powers", "numeric_bases"),
    "radicals": ("none", "cube_roots", "perfect_power_inside", "single_radical_result", "fractional_coefficient"),
    "logarithms": ("none", "quotient_present", "power_coefficients", "fractional_result_argument", "base_not_ten"),
    "financial_math": ("none", "compound_interest", "simple_interest", "fractional_rate", "amount_decreased"),
    "quantities": ("none", "very_large", "very_small", "fractional_value"),
    "modular_function": ("none", "upward_opening", "downward_opening", "two_zeros", "fractional_slope"),
    "quadratic": ("none", "two_distinct_roots", "double_root", "no_real_roots", "downward_parabola"),
    "affine_function": ("none", "increasing", "decreasing", "fractional_slope", "through_origin"),
    "function_composition": ("none", "outer_quadratic", "outer_exponential", "inner_linear", "noncommutative"),
    "analytic_geometry": ("none", "integer_coordinates", "large_coordinates", "small_coordinates"),
    "plane_geometry": ("none", "right_triangle", "fractional_dimensions", "integer_dimensions"),
    "solid_geometry": ("none", "round_solid", "polyhedral_solid", "fractional_dimensions"),
    "counting_probability": ("none", "with_replacement", "without_replacement", "independent_events"),
    "statistics": ("none", "even_count", "repeated_values", "decimal_data"),
    "fused_problem": ("none",),
    "quadratic_fusion": ("none",),
}

DEFAULT_CONSTRAINT: dict[str, str] = {
    "markov_2state": "stochastic",
    "recurrence_2d": "none",
    "rational_function": "none",
    "exp_log_function": "none",
    "trig_function": "none",
    "seq_series": "none",
    "polynomial": "none",
    "piecewise_function": "none",
    "area_between_curves": "none",
    "ode_model": "none",
    "exponents": "none",
    "radicals": "none",
    "logarithms": "none",
    "financial_math": "none",
    "quantities": "none",
    "modular_function": "none",
    "quadratic": "none",
    "affine_function": "none",
    "function_composition": "none",
    "analytic_geometry": "none",
    "plane_geometry": "none",
    "solid_geometry": "none",
    "counting_probability": "none",
    "statistics": "none",
    "fused_problem": "none",
    "quadratic_fusion": "none",
}

ALL_LENSES: tuple[str, ...] = tuple(
    sorted({lens for lenses in STRUCTURE_LENSES.values() for lens in lenses})
)
ALL_CONSTRAINTS: tuple[str, ...] = tuple(
    sorted({c for cs in STRUCTURE_CONSTRAINTS.values() for c in cs})
)

ERROR_TYPES: tuple[str, ...] = ("cue_selection", "execution", "constraint", "other")
ATTEMPT_STATUSES: tuple[str, ...] = ("solved", "hinted", "wrong")


def all_combos() -> list[tuple[str, str, str]]:
    """Every valid (structure, lens, constraint) triple."""
    return [
        (structure, lens, constraint)
        for structure, lenses in STRUCTURE_LENSES.items()
        for lens in lenses
        for constraint in STRUCTURE_CONSTRAINTS[structure]
    ]


# FUVEST preset: only (structure, lens) pairs inside the official Vestibular
# program (see FUVEST_COVERAGE.md), grouped by its 5 competency blocks.
# Calculus/eigen/Markov lenses on otherwise-FUVEST structures are excluded.
FUVEST_BLOCKS: tuple[tuple[str, dict[str, tuple[str, ...]]], ...] = (
    ("Numbers, measures & financial math", {
        "financial_math": ("amount", "rate", "time", "compare"),
        "quantities": ("scientific_notation", "unit_conversion", "rounding_error", "number_bases"),
        "seq_series": ("identify", "closed_form", "sum", "equation"),
    }),
    ("Analytic geometry & linear systems", {
        "analytic_geometry": ("line_equation", "circle_equation", "distance",
                              "intersection", "linear_system"),
    }),
    ("Functions & algebra", {
        "rational_function": ("graph", "sign_chart", "evaluation"),
        "exp_log_function": ("graph", "equation", "inverse", "growth"),
        "trig_function": ("graph", "evaluation", "equation", "modeling",
                          "tangent_graph", "identity"),
        "exponents": ("simplify", "evaluate", "missing_exponent", "equivalent", "expansion"),
        "radicals": ("simplify", "product", "quotient", "rationalize"),
        "logarithms": ("expand", "condense", "evaluate", "equation"),
        "modular_function": ("graph_features", "equation", "inequality", "values"),
        "quadratic": ("vertex_graph", "roots", "optimization_interval", "equation_value"),
        "affine_function": ("slope_intercept", "parallel_perpendicular",
                            "zero_monotonic", "table_values"),
        "function_composition": ("composition_formula", "composition_evaluate",
                                 "composition_equation"),
        "piecewise_function": ("continuity", "parameter_continuity"),
        "polynomial": ("division",),
    }),
    ("Geometry", {
        "plane_geometry": ("triangle_metrics", "similarity", "circle_metrics",
                           "transformation", "tiling"),
        "solid_geometry": ("volume", "surface_area", "similar_solids",
                           "inscribed", "orthogonal_views"),
    }),
    ("Counting, probability & statistics", {
        "counting_probability": ("counting", "probability", "conditional_probability"),
        "statistics": ("measures", "quartiles", "frequency_table", "sampling_method"),
    }),
)


def fuvest_combos() -> list[tuple[str, str, str]]:
    """Every in-program (structure, lens, constraint) triple (361 combos)."""
    return [
        (structure, lens, constraint)
        for _block, lens_map in FUVEST_BLOCKS
        for structure, lenses in lens_map.items()
        for lens in lenses
        for constraint in STRUCTURE_CONSTRAINTS[structure]
    ]


def make_item_id(structure: str, lens: str, constraint: str, seed: int) -> str:
    return f"{structure}/{lens}/{constraint}/{seed}"


@dataclass(frozen=True)
class Item:
    """One canonical workbook item (see SPEC.md §7)."""

    seed: int
    structure_concept: str
    lens_concept: str
    constraint_concept: str
    parameters: dict[str, Any]
    statement: str
    hints: tuple[str, ...]
    solution_steps: tuple[str, ...]
    answer: str
    checks: tuple[str, ...] = ()
    tags: dict[str, Any] = field(default_factory=dict)
    generator_version: int = GENERATOR_VERSION

    @property
    def id(self) -> str:
        return make_item_id(
            self.structure_concept,
            self.lens_concept,
            self.constraint_concept,
            self.seed,
        )

    @property
    def difficulty(self) -> int:
        return int(self.tags.get("difficulty", 2))

    def validate_roles(self) -> None:
        if self.structure_concept not in STRUCTURES:
            raise ValueError(f"unknown structure_concept: {self.structure_concept!r}")
        if self.lens_concept not in STRUCTURE_LENSES[self.structure_concept]:
            raise ValueError(
                f"lens {self.lens_concept!r} is not valid for structure "
                f"{self.structure_concept!r} "
                f"(valid: {', '.join(STRUCTURE_LENSES[self.structure_concept])})"
            )
        if self.constraint_concept not in STRUCTURE_CONSTRAINTS[self.structure_concept]:
            raise ValueError(
                f"constraint {self.constraint_concept!r} is not valid for structure "
                f"{self.structure_concept!r} "
                f"(valid: {', '.join(STRUCTURE_CONSTRAINTS[self.structure_concept])})"
            )

    def __post_init__(self) -> None:
        self.validate_roles()
        if not self.statement.strip():
            raise ValueError("item statement must be non-empty")
        if not self.hints:
            raise ValueError("every item needs at least one hint")
        if not self.solution_steps:
            raise ValueError("every item needs at least one solution step")
        if not self.answer.strip():
            raise ValueError("item answer must be non-empty")
        if self.generator_version != GENERATOR_VERSION:
            raise ValueError(
                f"unsupported generator_version {self.generator_version} "
                f"(this build: {GENERATOR_VERSION})"
            )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["id"] = self.id
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Item":
        known = {
            "seed", "structure_concept", "lens_concept", "constraint_concept",
            "parameters", "statement", "hints", "solution_steps", "answer",
            "checks", "tags", "generator_version",
        }
        kwargs = {k: v for k, v in data.items() if k in known}
        kwargs["hints"] = tuple(kwargs.get("hints", ()))
        kwargs["solution_steps"] = tuple(kwargs.get("solution_steps", ()))
        kwargs["checks"] = tuple(kwargs.get("checks", ()))
        return cls(**kwargs)

    def with_checks(self, checks: tuple[str, ...]) -> "Item":
        return replace(self, checks=tuple(checks))
