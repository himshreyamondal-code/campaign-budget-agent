"""Read-only campaign data tools used by the decision agent."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import os
import sqlite3
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "dataset"


def _jsonable(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    return dict(row)


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _latest_by(rows: Iterable[dict[str, Any]], key_fields: tuple[str, ...]) -> dict[tuple[Any, ...], dict[str, Any]]:
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row[field] for field in key_fields)
        if key not in latest or row["reported_on"] > latest[key]["reported_on"]:
            latest[key] = row
    return latest


class CampaignData:
    """Small read-only repository over the supplied CSV, Markdown, and SQLite files."""

    DATABASES = {
        "scopes": "case_scopes.sqlite",
        "ads": "ads.sqlite",
        "delivery": "delivery_report.sqlite",
        "outcomes": "outcome_reports.sqlite",
        "secondary": "secondary_reports.sqlite",
        "limits": "ad_limits.sqlite",
        "ab_tests": "ab_tests.sqlite",
        "video": "video_segment_metrics.sqlite",
    }

    def __init__(self, dataset: Path = DATASET):
        self.dataset = dataset
        with (dataset / "marketing_requests.csv").open(encoding="utf-8", newline="") as handle:
            self.requests = {row["case_id"]: row for row in csv.DictReader(handle)}
        sample_path = dataset / "sample_marketing_requests.csv"
        if sample_path.exists():
            with sample_path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    # Sample requests use their own case IDs and are also used
                    # by the evaluator and local sample-run command.
                    self.requests.setdefault(row["case_id"], row)
        self._ad_cache: dict[str, dict[str, Any]] = {}

    def _connect(self, key: str) -> sqlite3.Connection:
        path = (self.dataset / self.DATABASES[key]).resolve()
        connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    def request(self, case_id: str) -> dict[str, Any]:
        try:
            return dict(self.requests[case_id])
        except KeyError as exc:
            raise ValueError(f"Unknown case_id: {case_id}") from exc

    def scopes(self, case_id: str) -> list[dict[str, Any]]:
        with self._connect("scopes") as connection:
            rows = connection.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id", (case_id,)
            ).fetchall()
        return [_jsonable(row) for row in rows]

    def ad(self, ad_id: str) -> dict[str, Any] | None:
        if ad_id in self._ad_cache:
            return dict(self._ad_cache[ad_id])
        with self._connect("ads") as connection:
            row = connection.execute("SELECT * FROM ads WHERE ad_id = ?", (ad_id,)).fetchone()
        if row is None:
            return None
        result = _jsonable(row)
        self._ad_cache[ad_id] = result
        return dict(result)

    def get_client_brief(self, campaign_id: str) -> dict[str, Any]:
        matches = []
        for path in sorted((self.dataset / "campaign_briefs").glob("*.md")):
            content = path.read_text(encoding="utf-8")
            if f"`{campaign_id}`" in content:
                matches.append((path, content))
        if len(matches) != 1:
            raise ValueError(f"Expected one brief for {campaign_id}; found {len(matches)}")
        path, content = matches[0]
        return {"campaign_id": campaign_id, "brief_path": path.relative_to(self.dataset).as_posix(), "brief": content}

    def _reports_for_delivery(
        self, delivery_id: str, request: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        """Return latest as-of success/guardrail reports and all cited source rows."""
        cutoff = request["as_of"]
        with self._connect("outcomes") as connection:
            rows = [
                _jsonable(row)
                for row in connection.execute(
                    "SELECT * FROM outcome_reports WHERE delivery_id = ? AND reported_on <= ? ORDER BY reported_on",
                    (delivery_id, cutoff),
                ).fetchall()
            ]
        by_event = _latest_by(rows, ("event",))
        primary_row = by_event.get((request["success_event"],))
        if primary_row is None:
            primary = {"status": "unavailable", "count": None, "report_id": None, "settles_on": None}
        elif primary_row["count"] is None or (primary_row["settles_on"] and primary_row["settles_on"] > cutoff):
            primary = {
                "status": "pending", "count": None, "report_id": primary_row["report_id"],
                "settles_on": primary_row["settles_on"],
            }
        else:
            primary = {
                "status": "confirmed", "count": int(primary_row["count"]),
                "report_id": primary_row["report_id"], "settles_on": primary_row["settles_on"],
            }

        metric = request["secondary_metric"]
        with self._connect("secondary") as connection:
            secondary_rows = [
                _jsonable(row)
                for row in connection.execute(
                    "SELECT * FROM secondary_reports WHERE delivery_id = ? AND metric = ? AND reported_on <= ? ORDER BY reported_on",
                    (delivery_id, metric, cutoff),
                ).fetchall()
            ]
        secondary_row = _latest_by(secondary_rows, ("metric",)).get((metric,))
        if secondary_row is None:
            secondary = {
                "status": "unavailable", "numerator": None, "denominator": None,
                "window_days": None, "report_id": None, "settles_on": None,
            }
        elif secondary_row["numerator"] is None or (secondary_row["settles_on"] and secondary_row["settles_on"] > cutoff):
            secondary = {
                "status": "pending", "numerator": None, "denominator": secondary_row["denominator"],
                "window_days": secondary_row["window_days"], "report_id": secondary_row["report_id"],
                "settles_on": secondary_row["settles_on"],
            }
        elif not secondary_row["denominator"]:
            secondary = {
                "status": "unavailable", "numerator": int(secondary_row["numerator"]),
                "denominator": int(secondary_row["denominator"]),
                "window_days": secondary_row["window_days"], "report_id": secondary_row["report_id"],
                "settles_on": secondary_row["settles_on"],
            }
        else:
            secondary = {
                "status": "confirmed", "numerator": int(secondary_row["numerator"]),
                "denominator": int(secondary_row["denominator"]),
                "window_days": secondary_row["window_days"], "report_id": secondary_row["report_id"],
                "settles_on": secondary_row["settles_on"],
            }
        return primary, secondary, rows, secondary_rows

    @staticmethod
    def _limit_pass(value: float, operator: str, limit: float) -> bool:
        return {
            "<=": value <= limit,
            "<": value < limit,
            ">=": value >= limit,
            ">": value > limit,
        }.get(operator, False)

    def _summarize_deliveries(
        self,
        deliveries: list[dict[str, Any]],
        request: dict[str, Any],
        scopes_by_id: dict[str, dict[str, Any]],
        limits_by_key: dict[tuple[str, str], dict[str, Any]],
        video_by_delivery: dict[str, list[dict[str, Any]]] | None = None,
    ) -> list[dict[str, Any]]:
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for delivery in deliveries:
            groups[(delivery["ad_id"], delivery["scope_id"])].append(delivery)

        placements = []
        limit_operator = request["secondary_operator"]
        limit_pct = _number(request["secondary_limit_pct"])
        for (ad_id, scope_id), group in sorted(groups.items()):
            ad = self.ad(ad_id) or {"ad_id": ad_id, "campaign_id": None, "brand": None, "ad_copy": None, "cta": None, "media_path": "", "ad_source": "unknown"}
            scope = scopes_by_id.get(scope_id, {"scope_id": scope_id, "eligible": None, "max_spend_usd": None})
            spend = sum(float(row["spend_usd"]) for row in group)
            impressions = sum(int(row["impressions"]) for row in group)
            clicks = sum(int(row["clicks"]) for row in group)
            delivery_details = []
            primary_details = []
            secondary_details = []
            primary_counts = []
            secondary_counts = []
            for delivery in group:
                primary, secondary, outcome_rows, secondary_rows = self._reports_for_delivery(delivery["delivery_id"], request)
                if primary["status"] == "confirmed":
                    primary_counts.append(primary["count"])
                if secondary["status"] == "confirmed":
                    secondary_counts.append((secondary["numerator"], secondary["denominator"]))
                primary_details.append(primary)
                secondary_details.append(secondary)
                delivery_details.append({
                    **delivery,
                    "primary_report": primary,
                    "secondary_report": secondary,
                    "funnel_reports": [row for row in outcome_rows if row["stage"] == "funnel"],
                    "outcome_reports": [row for row in outcome_rows if row["event"] == request["success_event"]],
                    "secondary_reports": secondary_rows,
                    "video_segments": (video_by_delivery or {}).get(delivery["delivery_id"], []),
                })

            if all(item["status"] == "confirmed" for item in primary_details):
                outcome_count: int | None = sum(int(item["count"]) for item in primary_details)
                outcome_status = "confirmed"
            elif any(item["status"] == "pending" for item in primary_details):
                outcome_count = None
                outcome_status = "pending"
            else:
                outcome_count = None
                outcome_status = "unavailable"

            if all(item["status"] == "confirmed" for item in secondary_details):
                secondary_numerator = sum(item["numerator"] for item in secondary_details)
                secondary_denominator = sum(item["denominator"] for item in secondary_details)
                if secondary_denominator:
                    secondary_value = round(100.0 * secondary_numerator / secondary_denominator, 2)
                    secondary_status = "confirmed"
                    meets_limit = self._limit_pass(secondary_value, limit_operator, float(limit_pct)) if limit_pct is not None else False
                else:
                    secondary_value = None
                    secondary_status = "unavailable"
                    meets_limit = None
            elif any(item["status"] == "pending" for item in secondary_details):
                secondary_numerator = sum(n for n, _ in secondary_counts)
                secondary_denominator = sum(d for _, d in secondary_counts)
                secondary_value = None
                secondary_status = "pending"
                meets_limit = None
            else:
                secondary_numerator = None
                secondary_denominator = None
                secondary_value = None
                secondary_status = "unavailable"
                meets_limit = None

            cost_per_outcome = (round(spend / outcome_count, 4) if outcome_status == "confirmed" and outcome_count else None)
            scope_cap = _number(scope.get("max_spend_usd"))
            limit_row = limits_by_key.get((scope_id, ad_id))
            ad_spend_cap = _number(limit_row.get("max_spend_usd")) if limit_row else None
            remaining_capacity = int(limit_row["remaining_capacity"]) if limit_row and limit_row["remaining_capacity"] is not None else None
            capacity_spend_estimate = None
            if remaining_capacity is not None:
                capacity_spend_estimate = round(remaining_capacity * spend / outcome_count, 2) if outcome_status == "confirmed" and outcome_count else 0.0
            caps = [cap for cap in (scope_cap, ad_spend_cap, capacity_spend_estimate) if cap is not None]
            spend_cap = min(caps) if caps else None

            primary_metric = {
                "objective": request["objective"],
                "success_event": request["success_event"],
                "outcome_count": outcome_count,
                "outcome_status": outcome_status,
                "cost_per_outcome_usd": cost_per_outcome,
                "spend_usd": round(spend, 2),
                "unit": "USD per qualifying outcome" if request["objective"] == "cost_per_outcome" else "outcomes or USD net value",
            }
            secondary_metric = {
                "name": request["secondary_metric"],
                "value": secondary_value,
                "numerator": secondary_numerator,
                "denominator": secondary_denominator,
                "unit": "percent",
                "status": secondary_status,
                "operator": limit_operator,
                "limit": limit_pct,
                "meets_limit": meets_limit,
            }
            placements.append({
                "ad_id": ad_id,
                "campaign_id": ad.get("campaign_id"),
                "brand": ad.get("brand"),
                "ad_source": ad.get("ad_source"),
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_path": ad.get("media_path"),
                "scope": scope,
                "delivery_count": len(group),
                "delivery_ids": [row["delivery_id"] for row in group],
                "deliveries": delivery_details,
                "spend_usd": round(spend, 2),
                "impressions": impressions,
                "clicks": clicks,
                "primary": primary_metric,
                "secondary": secondary_metric,
                "ad_limit": limit_row,
                "remaining_capacity": remaining_capacity,
                "estimated_capacity_spend_usd": capacity_spend_estimate,
                "max_additional_spend_usd": spend_cap,
            })
        return placements

    def query_performance(self, case_id: str) -> dict[str, Any]:
        request = self.request(case_id)
        scopes = self.scopes(case_id)
        scope_ids = [scope["scope_id"] for scope in scopes]
        if not scope_ids:
            return {"case_id": case_id, "as_of": request["as_of"], "scopes": [], "placements": []}
        marks = ",".join("?" for _ in scope_ids)
        with self._connect("delivery") as connection:
            deliveries = [
                _jsonable(row)
                for row in connection.execute(
                    f"SELECT * FROM delivery_report WHERE scope_id IN ({marks}) AND delivery_date <= ? ORDER BY delivery_date, delivery_id",
                    (*scope_ids, request["as_of"]),
                ).fetchall()
            ]
        with self._connect("limits") as connection:
            limit_rows = [
                _jsonable(row)
                for row in connection.execute(
                    f"SELECT * FROM ad_limits WHERE scope_id IN ({marks}) AND effective_on <= ? AND reported_on <= ? ORDER BY reported_on, effective_on",
                    (*scope_ids, request["as_of"], request["as_of"]),
                ).fetchall()
            ]
        limits_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for limit in limit_rows:
            key = (limit["scope_id"], limit["ad_id"])
            previous = limits_by_key.get(key)
            if previous is None or (limit["effective_on"], limit["reported_on"]) > (previous["effective_on"], previous["reported_on"]):
                limits_by_key[key] = limit
        with self._connect("video") as connection:
            video_rows = [
                _jsonable(row)
                for row in connection.execute(
                    "SELECT * FROM video_segment_metrics WHERE reported_on <= ? ORDER BY reported_on",
                    (request["as_of"],),
                ).fetchall()
            ]
        delivery_ids = {row["delivery_id"] for row in deliveries}
        video_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in video_rows:
            if row["delivery_id"] in delivery_ids:
                video_by_delivery[row["delivery_id"]].append(row)
        scopes_by_id = {scope["scope_id"]: scope for scope in scopes}
        placements = self._summarize_deliveries(deliveries, request, scopes_by_id, limits_by_key, video_by_delivery)
        return {
            "case_id": case_id,
            "as_of": request["as_of"],
            "scopes": scopes,
            "placements": placements,
            "data_cutoff_rule": "Only delivery dates and report publication dates on or before as_of are included; future settling reports remain pending.",
        }

    def compare_ads(self, case_id: str) -> dict[str, Any]:
        request = self.request(case_id)
        case_scopes = self.scopes(case_id)
        scope_ids = [scope["scope_id"] for scope in case_scopes]
        if not scope_ids:
            return {"case_id": case_id, "comparisons": []}
        with self._connect("ab_tests") as connection:
            all_arms = [
                _jsonable(row)
                for row in connection.execute("SELECT * FROM ab_tests ORDER BY comparison_id, arm_id, delivery_id").fetchall()
            ]
        all_test_delivery_ids = sorted({row["delivery_id"] for row in all_arms})
        test_marks = ",".join("?" for _ in all_test_delivery_ids)
        with self._connect("delivery") as connection:
            test_delivery_scopes = {
                row["delivery_id"]: row["scope_id"]
                for row in connection.execute(
                    f"SELECT delivery_id,scope_id FROM delivery_report WHERE delivery_id IN ({test_marks}) AND delivery_date <= ?",
                    (*all_test_delivery_ids, request["as_of"]),
                ).fetchall()
            } if all_test_delivery_ids else {}
        comparison_ids = sorted({
            row["comparison_id"]
            for row in all_arms
            if row["reported_on"] <= request["as_of"] and test_delivery_scopes.get(row["delivery_id"]) in scope_ids
        })
        if not comparison_ids:
            return {"case_id": case_id, "as_of": request["as_of"], "comparisons": []}
        arms = [row for row in all_arms if row["comparison_id"] in set(comparison_ids)]
        delivery_ids = sorted({row["delivery_id"] for row in arms})
        marks = ",".join("?" for _ in delivery_ids)
        with self._connect("delivery") as connection:
            delivery_rows = [
                _jsonable(row)
                for row in connection.execute(
                    f"SELECT * FROM delivery_report WHERE delivery_id IN ({marks}) AND delivery_date <= ? ORDER BY delivery_date, delivery_id",
                    (*delivery_ids, request["as_of"]),
                ).fetchall()
            ]
        delivery_scope_ids = sorted({row["scope_id"] for row in delivery_rows})
        if delivery_scope_ids:
            scope_marks = ",".join("?" for _ in delivery_scope_ids)
            with self._connect("scopes") as connection:
                comparison_scopes = {
                    row["scope_id"]: _jsonable(row)
                    for row in connection.execute(
                        f"SELECT * FROM case_scopes WHERE scope_id IN ({scope_marks})", delivery_scope_ids
                    ).fetchall()
                }
        else:
            comparison_scopes = {}
        # Attach as-of outcome and guardrail records to every comparison arm.
        # The planner should compare qualifying outcomes, not clicks alone.
        for delivery in delivery_rows:
            primary, secondary, outcome_rows, secondary_rows = self._reports_for_delivery(delivery["delivery_id"], request)
            delivery["ad"] = self.ad(delivery["ad_id"])
            delivery["scope"] = comparison_scopes.get(delivery["scope_id"])
            delivery["primary_report"] = primary
            delivery["secondary_report"] = secondary
            delivery["funnel_reports"] = [row for row in outcome_rows if row["stage"] == "funnel"]
            delivery["outcome_reports"] = [row for row in outcome_rows if row["event"] == request["success_event"]]
            delivery["secondary_reports"] = secondary_rows
        # A completed comparison is relevant only when its client-campaign arms
        # contain an ad for the requested campaign. Peer ads may still appear as
        # a benchmark, but never become fundable client placements.
        relevant = set()
        for row in delivery_rows:
            ad = self.ad(row["ad_id"])
            if ad and ad["campaign_id"] == request["campaign_id"]:
                relevant.add(row["delivery_id"])
        comparisons = []
        for comparison_id in comparison_ids:
            test_arms = [row for row in arms if row["comparison_id"] == comparison_id]
            if not test_arms or any(row["reported_on"] > request["as_of"] for row in test_arms):
                continue
            if not any(row["delivery_id"] in relevant for row in test_arms):
                continue
            comparisons.append({
                "comparison_id": comparison_id,
                "reported_on": max(row["reported_on"] for row in test_arms),
                "arms": [
                    {
                        "arm_id": arm_id,
                        "changed_element": arm_rows[0]["changed_element"],
                        "held_fixed": arm_rows[0]["held_fixed"],
                        "assignment_method": arm_rows[0]["assignment_method"],
                        "delivery_ids": [row["delivery_id"] for row in arm_rows],
                        "deliveries": [row for row in delivery_rows if row["delivery_id"] in {a["delivery_id"] for a in arm_rows}],
                    }
                    for arm_id in sorted({row["arm_id"] for row in test_arms})
                    for arm_rows in [[row for row in test_arms if row["arm_id"] == arm_id]]
                ],
            })
        return {
            "case_id": case_id,
            "as_of": request["as_of"],
            "comparisons": comparisons,
            "note": "Both arms are included; use arm outcomes and secondary reports only when they were published and settled by as_of.",
        }


class CampaignTools:
    """Five callable campaign tools, including the VLM creative inspector."""

    def __init__(self, data: CampaignData, request: dict[str, Any], vlm_client: Any, vision_model: str):
        self.data = data
        self.request = request
        self.case_id = request["case_id"]
        self.vlm_client = vlm_client
        self.vision_model = vision_model
        self.called: set[str] = set()
        self.sources: dict[str, str] = {}
        self.inspections: dict[str, dict[str, Any]] = {}
        self.performance: dict[str, Any] | None = None
        self.comparison_data: dict[str, Any] | None = None
        self._performance_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        self._vlm_usage: list[dict[str, Any]] = []

    def _case(self, case_id: str) -> None:
        if case_id != self.case_id:
            raise ValueError(f"This tool session is for {self.case_id}, not {case_id}")

    def register_source(self, source_id: str | None, detail: str) -> None:
        if source_id:
            self.sources[source_id] = detail

    def get_client_brief(self, case_id: str) -> dict[str, Any]:
        self._case(case_id)
        brief = self.data.get_client_brief(self.request["campaign_id"])
        scopes = self.data.scopes(case_id)
        self.called.add("get_client_brief")
        self.register_source(case_id, "Scored request, budget, objective, guardrail, deadline, and evidence cutoff.")
        self.register_source(self.request["campaign_id"], f"Campaign brief: {brief['brief_path']}.")
        for scope in scopes:
            self.register_source(scope["scope_id"], f"Eligibility, geography, audience, channel, and spend cap for this request.")
        return {"request": self.request, "brief": brief, "case_scopes": scopes}

    def query_performance(self, case_id: str) -> dict[str, Any]:
        self._case(case_id)
        result = self.data.query_performance(case_id)
        self.called.add("query_performance")
        self.performance = result
        self._performance_by_key = {
            (placement["ad_id"], placement["scope"]["scope_id"]): placement
            for placement in result["placements"]
        }
        for placement in result["placements"]:
            ad_id = placement["ad_id"]
            self.register_source(ad_id, f"Ad catalog entry and creative reference for {ad_id}.")
            self.register_source(placement["scope"]["scope_id"], "Delivery scope and eligibility record.")
            for delivery in placement["deliveries"]:
                self.register_source(delivery["delivery_id"], f"Delivery of {ad_id} in {placement['scope']['scope_id']}.")
                for row in delivery["outcome_reports"]:
                    self.register_source(row["report_id"], f"Qualifying-outcome report for {delivery['delivery_id']}.")
                for row in delivery["funnel_reports"]:
                    self.register_source(row["report_id"], f"Funnel report for {delivery['delivery_id']}.")
                for row in delivery["secondary_reports"]:
                    self.register_source(row["report_id"], f"Secondary-metric report for {delivery['delivery_id']}.")
                for row in delivery["video_segments"]:
                    self.register_source(row["segment_report_id"], f"Video segment engagement at {row['segment_start_ms']}–{row['segment_end_ms']} ms.")
            if placement.get("ad_limit"):
                self.register_source(placement["ad_limit"]["limit_id"], "Ad-specific additional-spend or fulfillment-capacity limit.")
        return result

    def compare_ads(self, case_id: str) -> dict[str, Any]:
        self._case(case_id)
        result = self.data.compare_ads(case_id)
        self.called.add("compare_ads")
        self.comparison_data = result
        for comparison in result["comparisons"]:
            self.register_source(comparison["comparison_id"], "Completed comparison design, arms, changed element, and held-fixed conditions.")
            for arm in comparison["arms"]:
                self.register_source(arm["arm_id"], f"Comparison arm in {comparison['comparison_id']}.")
                for delivery in arm["deliveries"]:
                    ad = delivery.get("ad") or {}
                    scope = delivery.get("scope") or {}
                    self.register_source(ad.get("ad_id"), f"Ad creative/catalog entry in {comparison['comparison_id']} / {arm['arm_id']}.")
                    self.register_source(scope.get("scope_id"), f"Delivery scope used in {comparison['comparison_id']} / {arm['arm_id']}.")
                    self.register_source(delivery["delivery_id"], f"Delivery in {comparison['comparison_id']} / {arm['arm_id']}.")
                    for row in delivery.get("outcome_reports", []):
                        self.register_source(row["report_id"], f"Qualifying-outcome result for {delivery['delivery_id']} in {comparison['comparison_id']}.")
                    for row in delivery.get("secondary_reports", []):
                        self.register_source(row["report_id"], f"Secondary-metric result for {delivery['delivery_id']} in {comparison['comparison_id']}.")
        return result

    @staticmethod
    def _duration_seconds(stderr: str) -> float | None:
        marker = "Duration: "
        start = stderr.find(marker)
        if start < 0:
            return None
        value = stderr[start + len(marker):].split(",", 1)[0].strip()
        parts = value.split(":")
        if len(parts) != 3:
            return None
        try:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        except ValueError:
            return None

    @staticmethod
    def _video_binary() -> str:
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError("Video inspection needs imageio-ffmpeg. Install dependencies with: pip install -r code/requirements.txt") from exc
        return imageio_ffmpeg.get_ffmpeg_exe()

    def _video_frames(self, path: Path, requested_ms: list[int]) -> tuple[list[tuple[int, bytes]], float | None]:
        ffmpeg = self._video_binary()
        probe = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path), "-f", "null", "-"], capture_output=True, check=False)
        duration = self._duration_seconds(probe.stderr.decode("utf-8", "replace"))
        if not requested_ms:
            if duration:
                requested_ms = [0, int(duration * 0.35 * 1000), int(duration * 0.7 * 1000)]
            else:
                requested_ms = [0, 3000, 6000]
        targets = sorted({max(0, int(ms)) for ms in requested_ms})[:4]
        frames = []
        for timestamp in targets:
            if duration is not None and timestamp / 1000 > duration:
                continue
            result = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{timestamp / 1000:.3f}", "-i", str(path),
                 "-frames:v", "1", "-vf", "scale=1280:-2:force_original_aspect_ratio=decrease", "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "4", "-"],
                capture_output=True, check=False,
            )
            if result.returncode == 0 and result.stdout:
                frames.append((timestamp, result.stdout))
        return frames, duration

    @staticmethod
    def _image_data(path: Path) -> bytes:
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("Image inspection needs Pillow. Install dependencies with: pip install -r code/requirements.txt") from exc
        with Image.open(path) as image:
            image.thumbnail((1280, 1280))
            output = io.BytesIO()
            image.convert("RGB").save(output, format="JPEG", quality=85, optimize=True)
            return output.getvalue()

    def _inspect_with_vlm(self, ad: dict[str, Any], image_frames: list[tuple[str, bytes]], description: str) -> tuple[dict[str, Any], dict[str, Any]]:
        schema = {
            "type": "object",
            "properties": {
                "observations": {"type": "array", "items": {"type": "string"}},
                "creative_elements": {"type": "array", "items": {"type": "string"}},
                "specific_reference": {"type": "string"},
                "testable_edit": {"type": "string"},
                "uncertainties": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["observations", "creative_elements", "specific_reference", "testable_edit", "uncertainties"],
            "additionalProperties": False,
        }
        content: list[dict[str, Any]] = [{
            "type": "input_text",
            "text": (
                "Inspect only what is visible in the supplied original creative frames. Do not infer performance or claim unseen content. "
                "Return useful concrete observations, exact timestamp/image references, and one testable edit tied to the ad's copy and CTA. "
                "If a detail is not visible, say so.\n" + description
            ),
        }]
        for label, payload in image_frames:
            data_url = "data:image/jpeg;base64," + base64.b64encode(payload).decode("ascii")
            content.append({"type": "input_text", "text": f"Frame at {label}"})
            content.append({"type": "input_image", "image_url": data_url, "detail": "high"})
        response = self.vlm_client.responses.create(
            model=self.vision_model,
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_schema", "name": "creative_inspection", "strict": True, "schema": schema}},
            max_output_tokens=600,
        )
        text = response.output_text
        result = json.loads(text)
        usage = getattr(response, "usage", None)
        stat = {
            "provider": os.getenv("LLM_PROVIDER", "openai"),
            "model": self.vision_model,
            "call_type": "vlm_creative_inspection",
            "input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "output_tokens", 0) or 0),
            "cached_input_tokens": int(getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0) or 0),
        }
        return result, stat

    def inspect_creative(self, case_id: str, ad_id: str, timestamps_ms: list[int] | None = None) -> dict[str, Any]:
        self._case(case_id)
        ad = self.data.ad(ad_id)
        if not ad:
            raise ValueError(f"No ad catalog record for {ad_id}")
        relative_media = ad.get("media_path") or ""
        path = (self.data.dataset / relative_media).resolve() if relative_media else None
        if path and self.data.dataset.resolve() not in path.parents:
            raise ValueError("Creative media path resolves outside dataset/media")
        if not path or not path.exists():
            raise ValueError(f"No readable media asset for {ad_id}")

        image_frames: list[tuple[str, bytes]] = []
        duration = None
        if path.suffix.lower() in {".mp4", ".mov", ".m4v", ".webm"}:
            raw_frames, duration = self._video_frames(path, timestamps_ms or [])
            image_frames = [(f"{ms // 60000:02d}:{(ms // 1000) % 60:02d}.{ms % 1000:03d} (from original video)", frame) for ms, frame in raw_frames]
        else:
            image_frames = [("provided still image", self._image_data(path))]
        if not image_frames:
            raise RuntimeError(f"Could not decode any image frames from {relative_media}")

        file_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cache_material = {
            "asset": file_digest,
            "model": self.vision_model,
            "frames": [label for label, _ in image_frames],
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
        }
        cache_key = hashlib.sha256(json.dumps(cache_material, sort_keys=True).encode()).hexdigest()
        cache = Path(tempfile.gettempdir()) / "hackerrank_orchestrate_vlm_cache.sqlite3"
        cache.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(cache) as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS inspection_cache (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            row = connection.execute("SELECT payload FROM inspection_cache WHERE cache_key = ?", (cache_key,)).fetchone()
        ad_description = json.dumps({key: ad.get(key) for key in ("ad_id", "brand", "ad_copy", "cta", "media_path")}, ensure_ascii=False)
        if row:
            inspection = json.loads(row[0])
            cache_hit = True
        else:
            inspection, stat = self._inspect_with_vlm(ad, image_frames, f"Ad record: {ad_description}. Asset: {relative_media}.")
            self._vlm_usage.append(stat)
            with sqlite3.connect(cache) as connection:
                connection.execute("INSERT OR REPLACE INTO inspection_cache(cache_key,payload) VALUES (?,?)", (cache_key, json.dumps(inspection, ensure_ascii=False)))
            cache_hit = False
        self.called.add("inspect_creative")
        source_detail = f"VLM inspection of {relative_media}; visible frames: {', '.join(label for label, _ in image_frames)}."
        self.register_source(ad_id, source_detail)
        result = {
            "ad_id": ad_id,
            "source_id": ad_id,
            "media_path": relative_media,
            "video_duration_seconds": duration,
            "frames_inspected": [label for label, _ in image_frames],
            "vlm_observation": inspection,
            "cache_hit": cache_hit,
        }
        self.inspections[ad_id] = result
        return result

    def placement(self, ad_id: str, scope_id: str) -> dict[str, Any] | None:
        return self._performance_by_key.get((ad_id, scope_id))

    def completed_comparisons(self) -> list[dict[str, Any]]:
        return (self.comparison_data or {}).get("comparisons", [])

    def usage(self) -> list[dict[str, Any]]:
        return self._vlm_usage[:]
