from __future__ import annotations

import shlex
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from models import ToolRiskSignals


@dataclass(frozen=True)
class ParsedRule:
    name: str
    weight: float
    params: dict[str, Any]


class RulesEngine:
    """
    Parses `data/rules.txt` and computes simple rule-based risk signals.

    Rule line format (semi-structured):
      rule_name key=value key=value ... weight=<float>

    Example:
      high_amount amount_gte=10000 weight=0.4

    Lines starting with '#' are ignored.
    """

    def __init__(self, rules_path: str | Path) -> None:
        self.rules_path = Path(rules_path)
        self.rules: list[ParsedRule] = self._parse_rules(self.rules_path.read_text(encoding="utf-8"))

    @staticmethod
    def _parse_rules(text: str) -> list[ParsedRule]:
        rules: list[ParsedRule] = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            tokens = shlex.split(line, posix=True)
            if not tokens:
                continue
            name = tokens[0]
            params: dict[str, Any] = {}
            weight = None
            for tok in tokens[1:]:
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                k = k.strip()
                v = v.strip()
                if k == "weight":
                    weight = float(v)
                else:
                    # Best-effort parse: ints/floats; otherwise raw string.
                    if k == "countries" and "," in v:
                        params[k] = [x.strip().upper() for x in v.split(",") if x.strip()]
                        continue

                    if re.fullmatch(r"-?\d+", v):
                        params[k] = int(v)
                    elif re.fullmatch(r"-?\d+\.\d+", v):
                        params[k] = float(v)
                    else:
                        # description and other string params.
                        params[k] = v
            if weight is None:
                # Default small weight if omitted.
                weight = 0.1
            rules.append(ParsedRule(name=name, weight=weight, params=params))
        return rules

    @staticmethod
    def _safe_int(v: Any) -> int | None:
        try:
            return int(v)
        except Exception:
            return None

    @staticmethod
    def _hour_utc(ts: datetime) -> int:
        return int(ts.astimezone(timezone.utc).hour)

    def compute(
        self,
        *,
        tx: dict[str, Any],
        history: list[dict[str, Any]],
    ) -> ToolRiskSignals:
        """
        Computes rule triggers using:
        - tx fields: amount, country, timestamp, account_id, device_id, etc.
        - history fields: timestamp for frequency-based rules
        """
        total_weight = sum(r.weight for r in self.rules) or 1.0

        triggers: dict[str, bool] = {}
        details: dict[str, str] = {}
        applied_rules: list[str] = []
        weighted_sum = 0.0

        amount = float(tx.get("amount", 0.0))
        country = str(tx.get("country", "")).strip().upper()
        ts: datetime | None = tx.get("timestamp")
        hour = self._hour_utc(ts) if ts else None

        account_id = str(tx.get("account_id", "")).strip()
        device_id = str(tx.get("device_id", "")).strip()

        for rule in self.rules:
            triggered = False
            detail = ""
            description = str(rule.params.get("description", "")).strip()

            if rule.name == "high_amount":
                threshold = float(rule.params.get("amount_gte", rule.params.get("amount_gt", 0.0)))
                triggered = amount >= threshold
                base_detail = f"amount={amount:.2f} threshold>={threshold:.2f}"
                detail = f"{description} ({base_detail})" if description else base_detail
            elif rule.name == "high_risk_country":
                countries = rule.params.get("countries", [])
                countries_norm = [str(c).strip().upper() for c in countries] if isinstance(countries, list) else []
                triggered = country in countries_norm
                base_detail = f"country={country} in={','.join(countries_norm)}"
                detail = f"{description} ({base_detail})" if description else base_detail
            elif rule.name == "unusual_frequency":
                window_minutes = int(rule.params.get("account_window_minutes", rule.params.get("window_minutes", 60)))
                count_gte = int(rule.params.get("count_gte", 3))

                # choose identifier; defaults to account_id
                identifier = str(rule.params.get("identifier", "account_id")).strip()
                current_ts = ts

                count = 0
                if current_ts is not None:
                    current_epoch = current_ts.timestamp()
                    history_key = "device_id" if identifier == "device_id" else "account_id"
                    ident_value = device_id if history_key == "device_id" else account_id

                    count = sum(
                        1
                        for h in history
                        if str(h.get(history_key, "")).strip() == ident_value
                        and isinstance(h.get("timestamp"), datetime)
                        and h["timestamp"].timestamp() <= current_epoch
                        and h["timestamp"].timestamp() >= current_epoch - window_minutes * 60
                    )

                triggered = count >= count_gte
                base_detail = f"count_in_{window_minutes}m={count} threshold>={count_gte}"
                detail = f"{description} ({base_detail})" if description else base_detail
            elif rule.name == "night_time":
                if hour is not None:
                    hour_gte = int(rule.params.get("hour_gte", 0))
                    hour_lte = int(rule.params.get("hour_lte", 5))
                    if hour_gte <= hour_lte:
                        triggered = hour_gte <= hour <= hour_lte
                    else:
                        # Wrap-around range e.g. 22..2
                        triggered = hour >= hour_gte or hour <= hour_lte
                    base_detail = f"hour={hour} range={hour_gte}..{hour_lte}"
                    detail = f"{description} ({base_detail})" if description else base_detail
            else:
                # Unknown rules are ignored, keeping engine forward-compatible.
                triggered = False

            if triggered:
                triggers[rule.name] = True
                details[rule.name] = detail
                applied_rules.append(rule.name)
                weighted_sum += rule.weight
            else:
                triggers[rule.name] = False

        # Risk score normalized by sum of rule weights.
        risk_score = max(0.0, min(1.0, weighted_sum / total_weight))
        return ToolRiskSignals(
            risk_score=risk_score,
            signals=triggers,
            signal_details=details,
            applied_rules=applied_rules,
        )

