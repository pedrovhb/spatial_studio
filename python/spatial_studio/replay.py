"""Deterministic JSONL action transcript logger and replayer for Spatial Studio sessions."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spatial_studio.tools import StudioSession, ToolResult


@dataclass
class ToolCallRecord:
    tool: str
    args: dict[str, Any]
    timestamp: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps({"tool": self.tool, "args": self.args, "timestamp": self.timestamp})

    @classmethod
    def from_json(cls, line: str) -> ToolCallRecord:
        d = json.loads(line)
        return cls(tool=d["tool"], args=d["args"], timestamp=float(d.get("timestamp", 0.0)))


class ReplayLog:
    """Append-only deterministic action log supporting save/load and faithful headless replay."""

    def __init__(self, records: list[ToolCallRecord] | None = None) -> None:
        self.records: list[ToolCallRecord] = list(records or [])

    def record(self, rec: ToolCallRecord) -> None:
        self.records.append(rec)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for r in self.records:
                fh.write(r.to_json() + "\n")
        return p

    @classmethod
    def load(cls, path: str | Path) -> ReplayLog:
        p = Path(path)
        records = [
            ToolCallRecord.from_json(line)
            for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(records)

    def replay(self, session: StudioSession, render_each: bool = False) -> list[ToolResult]:
        results: list[ToolResult] = []
        for rec in self.records:
            args = dict(rec.args)
            if rec.tool in ("build", "add", "edit"):
                args["render"] = render_each
            res = session.dispatch(rec.tool, args)
            results.append(res)
            if not res.ok:
                break
        return results
