"""
Core data classes for parse results, messages, and campaign quality reports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import pandas as pd


class Severity(Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass
class ParseMessage:
    severity: Severity
    code: str
    message: str
    column: Optional[str] = None
    row_count: Optional[int] = None
    sample_values: Optional[List[Any]] = None

    def __str__(self) -> str:
        parts = [f"[{self.severity.value}] {self.code}: {self.message}"]
        if self.column:
            parts.append(f"  column={self.column}")
        if self.row_count is not None:
            parts.append(f"  rows_affected={self.row_count}")
        if self.sample_values:
            parts.append(f"  samples={self.sample_values}")
        return "\n".join(parts)


@dataclass
class CampaignConsistencyIssue:
    campaign_id: str
    issue_type: str   # "name_conflict" | "type_conflict"
    details: str
    rows_affected: int


@dataclass
class CampaignQualityReport:
    total_campaigns: int
    campaigns_with_issues: int
    issues: List[CampaignConsistencyIssue] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return len(self.issues) == 0

    def summary(self) -> str:
        if self.is_clean:
            return f"{self.total_campaigns} campaigns — no consistency issues."
        lines = [f"{self.total_campaigns} campaigns, {self.campaigns_with_issues} with issues:"]
        for iss in self.issues:
            lines.append(f"  [{iss.issue_type}] {iss.details}")
        return "\n".join(lines)


@dataclass
class AmbiguousColumnReport:
    column: str
    reason: str
    sample_values: List[Any]
    confidence: str          # "high" | "medium" | "low"
    recommendation: str


@dataclass
class ParseResult:
    platform: str
    df: pd.DataFrame
    messages: List[ParseMessage] = field(default_factory=list)
    campaign_quality_report: Optional[CampaignQualityReport] = None
    schema_mapping: Dict[str, str] = field(default_factory=dict)
    ambiguous_columns: List[AmbiguousColumnReport] = field(default_factory=list)

    @property
    def errors(self) -> List[ParseMessage]:
        return [m for m in self.messages if m.severity == Severity.ERROR]

    @property
    def warnings(self) -> List[ParseMessage]:
        return [m for m in self.messages if m.severity == Severity.WARNING]

    @property
    def infos(self) -> List[ParseMessage]:
        return [m for m in self.messages if m.severity == Severity.INFO]

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    def summary(self) -> str:
        lines = [
            f"Platform : {self.platform.upper()}",
            f"Rows     : {len(self.df):,}",
            f"Valid    : {self.is_valid}",
            f"Errors   : {len(self.errors)}",
            f"Warnings : {len(self.warnings)}",
        ]
        if self.campaign_quality_report:
            lines.append(f"Campaigns: {self.campaign_quality_report.summary()}")
        if self.ambiguous_columns:
            for acr in self.ambiguous_columns:
                lines.append(f"Ambiguous: {acr.column} — {acr.recommendation}")
        return "\n".join(lines)

    def print_all_messages(self) -> None:
        for msg in self.messages:
            print(str(msg))
