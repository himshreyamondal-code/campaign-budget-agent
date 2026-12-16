"""Evaluate sample or scored agent plans against retrieved evidence and traces.

The evaluator is deterministic: it resolves source IDs to dataset rows, checks
metric arithmetic, allocation constraints, and tool-call traces. It does not
pretend that a plan with no agent trace retrieved its cited evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from tools import CampaignData


OUTPUT_COLUMNS = [
    "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
    "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
]
JSON_COLUMNS = [
    "allocations_json", "decision_metrics_json", "creative_recommendations_json",
    "comparisons_json", "evidence_refs_json",
]
TOOL_NAMES = {"get_client_brief", "query_performance", "inspect_creative", "compare_ads", "make_plan"}
ROW_ID_FIELDS = {"case_id", "campaign_id", "scope_id", "ad_id", "delivery_id", "report_id", "limit_id", "segment_report_id", "comparison_id", "arm_id", "source_id"}


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _array(row: dict[str, Any], column: str) -> tuple[list[dict[str, Any]], str | None]:
    try:
        value = json.loads(row.get(column, ""))
    except (json.JSONDecodeError, TypeError):
        return [], f"{column} is not valid JSON"
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        return [], f"{column} must be an array of objects"
    return value, None


def _read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader), reader.fieldnames or []


def _read_traces(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    result = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                trace = json.loads(line)
            except json.JSONDecodeError:
                continue
            case_id = trace.get("case_id")
            if case_id:
                result[case_id] = trace
    return result


def _retrieved_ids(data: CampaignData, case_id: str) -> tuple[set[str], dict[str, Any], dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    request = data.request(case_id)
    ids = {case_id, request["campaign_id"]}
    for scope in data.scopes(case_id):
        ids.add(scope["scope_id"])
    performance = data.query_performance(case_id)
    placements = {(item["ad_id"], item["scope"]["scope_id"]): item for item in performance["placements"]}
    for placement in performance["placements"]:
        ids.add(placement["ad_id"])
        ids.add(placement["scope"]["scope_id"])
        if placement.get("ad_limit"):
            ids.add(placement["ad_limit"]["limit_id"])
        for delivery in placement["deliveries"]:
            ids.add(delivery["delivery_id"])
            for field in ("outcome_reports", "funnel_reports", "secondary_reports"):
                ids.update(item["report_id"] for item in delivery.get(field, []))
            ids.update(item["segment_report_id"] for item in delivery.get("video_segments", []))
    comparisons = data.compare_ads(case_id)
    for comparison in comparisons.get("comparisons", []):
        ids.add(comparison["comparison_id"])
        for arm in comparison["arms"]:
            ids.add(arm["arm_id"])
            for delivery in arm["deliveries"]:
                ids.add(delivery["delivery_id"])
                if delivery.get("ad_id"):
                    ids.add(delivery["ad_id"])
                if delivery.get("scope_id"):
                    ids.add(delivery["scope_id"])
                for field in ("outcome_reports", "funnel_reports", "secondary_reports"):
                    ids.update(item["report_id"] for item in delivery.get(field, []))
    return ids, request, placements, comparisons


def _trace_row_ids(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key in ROW_ID_FIELDS and isinstance(child, str):
                found.add(child)
            found.update(_trace_row_ids(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_trace_row_ids(child))
    return found


def _limit_pass(value: float, operator: str, limit: float) -> bool:
    return {"<=": value <= limit, "<": value < limit, ">=": value >= limit, ">": value > limit}.get(operator, False)


def _metric_claims_match(
    request: dict[str, Any],
    metric: dict[str, Any],
    placement: dict[str, Any],
) -> list[str]:
    issues = []
    primary = metric.get("primary", {})
    secondary = metric.get("secondary", {})
    expected_count = placement["primary"].get("outcome_count")
    if metric.get("qualifying_outcomes") is not None and metric.get("qualifying_outcomes") != expected_count:
        issues.append("qualifying outcome count does not match the report rows")
    claimed_spend = _number(metric.get("spend_usd"))
    if claimed_spend is not None and abs(claimed_spend - float(placement["spend_usd"])) > 0.02:
        issues.append("reported spend does not match its delivery rows")
    if request["objective"] == "cost_per_outcome":
        expected = _number(placement["primary"].get("cost_per_outcome_usd"))
        actual = _number(primary.get("value"))
        expected_status = "confirmed" if expected is not None else (
            "unavailable" if placement["primary"]["outcome_status"] == "confirmed" else placement["primary"]["outcome_status"]
        )
        if primary.get("status") != expected_status or (actual is None) != (expected is None) or (actual is not None and expected is not None and abs(actual - expected) > 0.02):
            issues.append("cost per outcome does not match delivery spend and settled outcome rows")
    elif request["objective"] == "max_confirmed_outcomes" and primary.get("status") == "confirmed":
        if _number(primary.get("value")) != _number(expected_count):
            issues.append("primary confirmed-outcome count does not match the report rows")
    elif request["objective"] == "net_value" and primary.get("status") == "confirmed":
        unit_value = _number(request.get("outcome_value_usd"))
        if unit_value is None:
            unit_value = _number(metric.get("unit_value_usd"))
        incentive = _number(request.get("incentive_cost_usd"))
        if incentive is None:
            incentive = _number(metric.get("unit_incentive_cost_usd")) or 0.0
        actual = _number(primary.get("value"))
        if unit_value is None or expected_count is None or actual is None:
            issues.append("net value claim has no checkable unit terms")
        else:
            expected = expected_count * (unit_value - incentive) - placement["spend_usd"]
            if abs(actual - expected) > 0.02:
                issues.append("net value does not match unit terms, outcomes, and spend")

    expected_secondary = _number(placement["secondary"].get("value"))
    actual_secondary = _number(secondary.get("value"))
    if secondary.get("name") != request["secondary_metric"]:
        issues.append("secondary metric name differs from the request")
    if secondary.get("status") != placement["secondary"].get("status"):
        issues.append("secondary metric status differs from its latest as-of report")
    if (actual_secondary is None) != (expected_secondary is None) or (actual_secondary is not None and expected_secondary is not None and abs(actual_secondary - expected_secondary) > 0.02):
        issues.append("secondary rate does not match its numerator and denominator rows")
    return issues


def evaluate(
    request_path: Path,
    output_path: Path,
    trace_path: Path,
    limit: int = 5,
    report_path: Path | None = None,
) -> list[dict[str, Any]]:
    request_rows, _ = _read_csv(request_path)
    output_rows, output_header = _read_csv(output_path)
    traces = _read_traces(trace_path)
    outputs: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in output_rows:
        outputs[row.get("case_id", "")].append(row)
    data = CampaignData()
    results = []

    for request_row in request_rows[:limit]:
        case_id = request_row["case_id"]
        issues: dict[str, list[str]] = {"all_tools": [], "claims_backed": [], "budget": [], "guardrail": [], "unsupported_unallocated": []}
        rows = outputs.get(case_id, [])
        if len(rows) != 1:
            for bucket in issues.values():
                bucket.append(f"expected one output row, found {len(rows)}")
        row = rows[0] if rows else {}
        arrays = {}
        for column in JSON_COLUMNS:
            values, error = _array(row, column) if row else ([], f"no output row for {case_id}")
            arrays[column] = values
            if error:
                for bucket in issues.values():
                    if column in {"allocations_json", "decision_metrics_json"}:
                        bucket.append(error)
        if output_header != OUTPUT_COLUMNS:
            for bucket in issues.values():
                bucket.append("output header does not match the published schema")

        trace = traces.get(case_id)
        calls = (trace or {}).get("tool_calls", [])
        successful_names = set()
        for call in calls:
            name = call.get("name")
            result = call.get("result", {})
            success = not result.get("error")
            if name == "make_plan":
                success = result.get("ok") is True
            if success:
                successful_names.add(name)
        if trace is None:
            issues["all_tools"].append("no agent trace available")
            issues["claims_backed"].append("cannot verify what the agent retrieved without its tool trace")
        else:
            absent = TOOL_NAMES - successful_names
            if absent:
                issues["all_tools"].append("missing successful tool calls: " + ", ".join(sorted(absent)))

        dataset_ids, request, placements, comparisons_data = _retrieved_ids(data, case_id)
        trace_ids: set[str] = set()
        for call in calls:
            if call.get("name") != "make_plan" and not call.get("result", {}).get("error"):
                trace_ids.update(_trace_row_ids(call.get("result", {})))
        ref_rows = arrays["evidence_refs_json"]
        cited_ids = {reference.get("source_id") for reference in ref_rows}
        if not ref_rows:
            issues["claims_backed"].append("no evidence references supplied")
        has_change_trigger = "what would change" in row.get("rationale", "").casefold() or any(
            comparison.get("decision_rule") for comparison in arrays["comparisons_json"]
        )
        if not row.get("rationale", "").strip() or not has_change_trigger:
            issues["claims_backed"].append("rationale/test does not state what would change the plan")
        for reference in ref_rows:
            source_id = reference.get("source_id")
            if not reference.get("detail", "").strip():
                issues["claims_backed"].append(f"citation {source_id!r} has no explanation")
            if source_id not in dataset_ids:
                issues["claims_backed"].append(f"citation {source_id!r} does not resolve to a row for this case")
            elif trace is not None and source_id not in trace_ids:
                issues["claims_backed"].append(f"citation {source_id!r} exists in the dataset but is absent from retrieved tool rows")

        metrics = {(m.get("ad_variant_id"), m.get("scope", {}).get("scope_id")): m for m in arrays["decision_metrics_json"]}
        for key, metric in metrics.items():
            placement = placements.get(key)
            if placement is None:
                issues["claims_backed"].append(f"metric for {key[0]} in {key[1]} has no matching delivered placement")
                continue
            issues["claims_backed"].extend(f"{key[0]} in {key[1]}: {problem}" for problem in _metric_claims_match(request, metric, placement))

        allocations = arrays["allocations_json"]
        budget = _number(request.get("budget_usd"))
        allocated = 0.0
        invalid_money = False
        for allocation in allocations:
            amount = _number(allocation.get("allocation_usd"))
            if amount is None or amount < 0:
                invalid_money = True
                issues["budget"].append("allocation amount is missing, negative, or nonnumeric")
            else:
                allocated += amount
        unallocated = _number(row.get("unallocated_budget_usd")) if row else None
        if budget is None or invalid_money or allocated > (budget or 0) + 0.01:
            issues["budget"].append("allocations exceed or cannot be compared with the request budget")
        if unallocated is None or budget is None or abs(allocated + unallocated - budget) > 0.02:
            issues["budget"].append("allocations plus unallocated_budget_usd do not reconcile to the request budget")

        scope_map = {scope["scope_id"]: scope for scope in data.scopes(case_id)}
        selected_keys = set()
        for allocation in allocations:
            ad_id = allocation.get("ad_variant_id")
            scope_id = allocation.get("scope", {}).get("scope_id")
            key = (ad_id, scope_id)
            selected_keys.add(key)
            placement = placements.get(key)
            metric = metrics.get(key)
            scope = scope_map.get(scope_id)
            if not placement or not scope or scope.get("eligible") != 1:
                issues["unsupported_unallocated"].append(f"{ad_id} in {scope_id} has no eligible delivered support")
                continue
            if placement.get("ad_source") != "campaign" or placement.get("campaign_id") != request["campaign_id"]:
                issues["unsupported_unallocated"].append(f"{ad_id} in {scope_id} is a peer or different-campaign ad")
            if placement["primary"]["outcome_status"] != "confirmed" or not placement["primary"].get("outcome_count"):
                issues["unsupported_unallocated"].append(f"{ad_id} in {scope_id} lacks confirmed qualifying outcomes")
            sec = placement["secondary"]
            limit = _number(request.get("secondary_limit_pct"))
            if sec["status"] != "confirmed" or sec["value"] is None or limit is None or not _limit_pass(float(sec["value"]), request["secondary_operator"], limit):
                issues["guardrail"].append(f"{ad_id} in {scope_id} has no confirmed passing guardrail")
            if not metric:
                issues["guardrail"].append(f"{ad_id} in {scope_id} has no decision metric row")
            else:
                recorded = metric.get("secondary", {})
                if recorded.get("status") != "confirmed" or recorded.get("meets_limit") is not True:
                    issues["guardrail"].append(f"reported guardrail for {ad_id} in {scope_id} is not confirmed and passing")
                recorded_value = _number(recorded.get("value"))
                if recorded_value is None or sec["value"] is None or abs(recorded_value - float(sec["value"])) > 0.02:
                    issues["guardrail"].append(f"reported guardrail for {ad_id} in {scope_id} differs from report rows")
            cap = _number(placement.get("max_additional_spend_usd"))
            amount = _number(allocation.get("allocation_usd"))
            if cap is not None and amount is not None and amount > cap + 0.01:
                issues["unsupported_unallocated"].append(f"{ad_id} in {scope_id} exceeds its ad/capacity cap")
            scope_cap = _number(scope.get("max_spend_usd"))
            if scope_cap is not None and amount is not None and amount > scope_cap + 0.01:
                issues["unsupported_unallocated"].append(f"{ad_id} in {scope_id} exceeds its scope cap")
            if key not in metrics:
                issues["claims_backed"].append(f"funded placement {ad_id} in {scope_id} has no metric claim")
            primary_ids = {report["report_id"] for delivery in placement["deliveries"] for report in delivery["outcome_reports"]}
            secondary_ids = {report["report_id"] for delivery in placement["deliveries"] for report in delivery["secondary_reports"]}
            if primary_ids and not (primary_ids & cited_ids):
                issues["claims_backed"].append(f"allocation {ad_id} in {scope_id} cites no qualifying-outcome report")
            if secondary_ids and not (secondary_ids & cited_ids):
                issues["claims_backed"].append(f"allocation {ad_id} in {scope_id} cites no secondary-metric report")

        scope_totals: dict[str, float] = defaultdict(float)
        for allocation in allocations:
            scope_totals[allocation.get("scope", {}).get("scope_id")] += _number(allocation.get("allocation_usd")) or 0.0
        for scope_id, total in scope_totals.items():
            cap = _number(scope_map.get(scope_id, {}).get("max_spend_usd"))
            if cap is not None and total > cap + 0.01:
                issues["unsupported_unallocated"].append(f"combined allocations exceed scope cap {scope_id}")

        compare_ids = {item["comparison_id"] for item in comparisons_data.get("comparisons", [])}
        compare_by_id = {item["comparison_id"]: item for item in comparisons_data.get("comparisons", [])}
        inspected_ads = {
            call.get("arguments", {}).get("ad_id")
            for call in calls if call.get("name") == "inspect_creative"
        }
        if not arrays["creative_recommendations_json"] and not any(item.get("status") == "proposed" for item in arrays["comparisons_json"]):
            issues["claims_backed"].append("plan contains neither a creative edit nor a proposed test")
        for recommendation in arrays["creative_recommendations_json"]:
            base_ad = recommendation.get("ad_variant_id")
            if base_ad and base_ad not in inspected_ads:
                issues["claims_backed"].append(f"creative edit for {base_ad} has no matching VLM inspection")
            if recommendation.get("source_id") and recommendation["source_id"] not in cited_ids:
                issues["claims_backed"].append(f"creative source {recommendation['source_id']} is not cited")
            if not recommendation.get("element") or not recommendation.get("proposed_change"):
                issues["claims_backed"].append("creative recommendation lacks an element or proposed change")
        for comparison in arrays["comparisons_json"]:
            if comparison.get("status") == "proposed":
                if not comparison.get("varied") or not comparison.get("held_fixed") or not comparison.get("decision_rule"):
                    issues["claims_backed"].append("proposed test lacks a varied element, held-fixed conditions, or decision rule")
                estimated = _number(comparison.get("estimated_cost_usd"))
                if estimated is not None:
                    arm_costs = [_number(value) for value in comparison.get("arm_costs_usd", [])]
                    fees = _number(comparison.get("one_time_fees_usd")) or 0.0
                    available = unallocated
                    if len(arm_costs) != len(comparison.get("arms", [])) or any(value is None for value in arm_costs):
                        issues["claims_backed"].append("test estimate does not price every arm")
                    elif abs(sum(arm_costs) + fees - estimated) > 0.02:
                        issues["claims_backed"].append("test estimate does not equal arm costs plus one-time fees")
                    if available is None or abs((_number(comparison.get("available_for_test_usd")) or 0.0) - available) > 0.02:
                        issues["claims_backed"].append("test availability does not equal rollout unallocated budget")
                    if comparison.get("fits_budget") is not (estimated <= (available or 0.0)):
                        issues["claims_backed"].append("test budget-fit claim is incorrect")
            elif comparison.get("status") == "analyzed":
                comparison_id = comparison.get("comparison_id")
                found = compare_by_id.get(comparison_id)
                if comparison_id not in compare_ids or not found:
                    issues["claims_backed"].append(f"completed test {comparison_id!r} has no matching comparison rows")
                else:
                    arms = {arm["arm_id"] for arm in found["arms"]}
                    if not arms.issubset(set(comparison.get("arms", []))):
                        issues["claims_backed"].append(f"completed test {comparison_id} omits an arm")
                if not comparison.get("finding") or not comparison.get("varied") or not comparison.get("held_fixed"):
                    issues["claims_backed"].append(f"completed test {comparison_id} lacks a finding or comparison design")

        for name, problems in issues.items():
            if not problems:
                issues[name] = []
        result = {"case_id": case_id, **{name: not problems for name, problems in issues.items()}}
        result["verdict"] = "PASS" if all(result[name] for name in issues) else "FAIL"
        result["notes"] = [problem for problems in issues.values() for problem in problems]
        results.append(result)

    if report_path:
        lines = [
            "# Sample evaluator results", "",
            f"Requests: first {len(results)} rows of `{request_path}`",
            f"Plans: `{output_path}`",
            f"Agent traces: `{trace_path}`",
            "",
            "No trace means tool use and agent retrieval cannot pass, even when a sample plan's citations resolve against the supplied dataset.",
            "",
            "| Case | All tools called | Claims backed by retrieved rows | Sum within budget | Guardrail passes | Unsupported spend left unallocated | Verdict |",
            "|---|---|---|---|---|---|---|",
        ]
        for result in results:
            cells = [
                result["case_id"],
                *("PASS" if result[name] else "FAIL" for name in ("all_tools", "claims_backed", "budget", "guardrail", "unsupported_unallocated")),
                result["verdict"],
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", "## Details", ""]
        for result in results:
            lines.append(f"- **{result['case_id']} — {result['verdict']}.** " + ("; ".join(result["notes"]) if result["notes"] else "All checks passed."))
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("| Case | All tools | Claims backed | Budget | Guardrail | Unsupported unallocated | Verdict |")
    print("|---|---|---|---|---|---|---|")
    for result in results:
        status = lambda key: "PASS" if result[key] else "FAIL"
        print("| " + " | ".join([result["case_id"], status("all_tools"), status("claims_backed"), status("budget"), status("guardrail"), status("unsupported_unallocated"), result["verdict"]]) + " |")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit tool traces, cited evidence, budgets, guardrails, and unsupported allocations.")
    parser.add_argument("--requests", type=Path, default=REPO_ROOT / "dataset" / "sample_marketing_requests.csv")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "dataset" / "sample_output.csv")
    parser.add_argument("--traces", type=Path, default=CODE_DIR / "traces" / "scored_agent_traces.jsonl")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--report", type=Path, default=CODE_DIR / "evaluation" / "sample_evaluation.md")
    args = parser.parse_args()
    results = evaluate(args.requests.resolve(), args.output.resolve(), args.traces.resolve(), args.limit, args.report.resolve())
    if results and any(result["verdict"] == "FAIL" for result in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
