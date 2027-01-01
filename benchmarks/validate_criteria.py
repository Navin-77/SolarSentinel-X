"""
Validator for benchmarks/paper_criteria_template.json.

Fails loudly (raises CriteriaValidationError / exits non-zero with
UNVERIFIED_CRITERIA) if any required tier/feature is missing or if any
required numeric threshold is still null or marked TODO_FROM_PAPER.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


DEFAULT_CRITERIA_PATH = Path(__file__).resolve().parent / "paper_criteria_template.json"
REQUIRED_TIERS = ("GOOD_NORMAL", "WARNING", "CRITICAL")
REQUIRED_ENTRY_KEYS = ("units", "lower_bound", "upper_bound", "source_citation", "status")
VALID_STATUSES = {"VERIFIED", "TODO_FROM_PAPER"}


class CriteriaValidationError(RuntimeError):
    """Raised when criteria schema is invalid or contains unverified thresholds."""


def validate_criteria(
    criteria_path: Path = DEFAULT_CRITERIA_PATH,
    require_verified: bool = True,
) -> dict:
    """Validate structure and verification status of a paper-criteria JSON file."""
    if not criteria_path.exists():
        raise CriteriaValidationError(f"Criteria file not found: {criteria_path}")

    data = json.loads(criteria_path.read_text(encoding="utf-8"))
    tiers = data.get("tiers")
    if not isinstance(tiers, dict):
        raise CriteriaValidationError("Missing or invalid 'tiers' object.")

    required_sg = data.get("required_smart_grid_features", [])
    required_ss = data.get("required_solarsentinel_features", [])

    schema_errors: list[str] = []
    unverified_items: list[str] = []

    for tier_name in REQUIRED_TIERS:
        tier_obj = tiers.get(tier_name)
        if not isinstance(tier_obj, dict):
            schema_errors.append(f"Missing tier: {tier_name}")
            continue

        for domain_key, required_features in (
            ("smart_grid", required_sg),
            ("solarsentinel_x", required_ss),
        ):
            domain_obj = tier_obj.get(domain_key)
            if not isinstance(domain_obj, dict):
                schema_errors.append(f"Missing domain '{domain_key}' in tier '{tier_name}'")
                continue

            for feat in required_features:
                if feat not in domain_obj:
                    schema_errors.append(f"Missing feature '{feat}' in {tier_name}.{domain_key}")
                    continue

                entry = domain_obj[feat]
                if not isinstance(entry, dict):
                    schema_errors.append(f"Invalid entry for {tier_name}.{domain_key}.{feat}")
                    continue

                for key in REQUIRED_ENTRY_KEYS:
                    if key not in entry:
                        schema_errors.append(
                            f"Missing key '{key}' in {tier_name}.{domain_key}.{feat}"
                        )

                status = entry.get("status")
                if status not in VALID_STATUSES:
                    schema_errors.append(
                        f"Invalid status '{status}' in {tier_name}.{domain_key}.{feat}"
                    )

                is_categorical = entry.get("type") == "categorical"
                if status == "TODO_FROM_PAPER":
                    unverified_items.append(
                        f"{tier_name}.{domain_key}.{feat}: status=TODO_FROM_PAPER"
                    )
                elif not is_categorical and (
                    entry.get("lower_bound") is None and entry.get("upper_bound") is None
                ):
                    unverified_items.append(
                        f"{tier_name}.{domain_key}.{feat}: lower_bound and upper_bound are both null"
                    )

    if schema_errors:
        raise CriteriaValidationError(
            "SCHEMA_ERROR: " + "; ".join(schema_errors)
        )

    if require_verified and unverified_items:
        raise CriteriaValidationError(
            f"UNVERIFIED_CRITERIA ({len(unverified_items)} unverified thresholds): "
            + "; ".join(unverified_items[:10])
            + (" ..." if len(unverified_items) > 10 else "")
        )

    return {
        "valid_schema": True,
        "verified": len(unverified_items) == 0,
        "unverified_count": len(unverified_items),
        "unverified_items": unverified_items,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate benchmark paper criteria JSON.")
    parser.add_argument(
        "--criteria",
        type=Path,
        default=DEFAULT_CRITERIA_PATH,
        help="Path to criteria JSON file.",
    )
    parser.add_argument(
        "--schema-only",
        action="store_true",
        help="Validate JSON schema only without failing on TODO_FROM_PAPER/null bounds.",
    )
    args = parser.parse_args()

    try:
        report = validate_criteria(
            criteria_path=args.criteria,
            require_verified=not args.schema_only,
        )
        print(json.dumps(report, indent=2))
        return 0
    except CriteriaValidationError as exc:
        print(f"[CRITERIA VALIDATION FAILED] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
