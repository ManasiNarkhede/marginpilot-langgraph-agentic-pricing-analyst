"""Turn an approved answer into a standalone HTML report with the cited result tables, and deliver it."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape
from pathlib import Path

import httpx
import pandas as pd

from marginpilot.config import get_settings

STYLE = (
    "body{font-family:system-ui,sans-serif;max-width:920px;margin:2rem auto;color:#1f2328;line-height:1.5}"
    "table{border-collapse:collapse;margin:.5rem 0 1.5rem;font-size:.9rem}"
    "th,td{border-bottom:1px solid #d0d7de;padding:.3rem .6rem;text-align:right}"
    "th:first-child,td:first-child{text-align:left}.meta{color:#59636e;font-size:.9rem}"
)


@dataclass(frozen=True)
class Published:
    report_id: str
    path: Path
    webhook_status: int | None


def render(answer: str, results: list[dict], title: str, meta: str) -> str:
    cited = [r for r in results if f"[{r['id']}]" in answer]
    body = "".join(f"<p>{escape(line)}</p>" for line in answer.splitlines() if line.strip())
    sources = "".join(
        f"<h2>[{escape(r['id'])}] {escape(r['tool'])}</h2>"
        + "".join(
            f"<h3>{escape(name)}</h3>{pd.DataFrame(rows).to_html(index=False, border=0)}"
            for name, rows in r["rows"].items()
        )
        for r in cited
    )
    return (
        f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{escape(title)}</title>"
        f"<style>{STYLE}</style></head><body><h1>{escape(title)}</h1><p class='meta'>{escape(meta)}</p>"
        f"{body}{sources}</body></html>"
    )


def publish(answer: str, results: list[dict], thread_id: str) -> Published:
    """Write the report to the outbox and, if configured, post it to the webhook."""
    settings = get_settings()
    now = datetime.now(UTC)
    report_id = f"report-{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    html = render(
        answer, results, "MarginPilot report", f"{now:%Y-%m-%d %H:%M} UTC | conversation {thread_id}"
    )

    outbox = Path(settings.report_outbox)
    outbox.mkdir(parents=True, exist_ok=True)
    path = outbox / f"{report_id}.html"
    path.write_text(html, encoding="utf-8")

    status = None
    if settings.report_webhook_url:
        payload = {"id": report_id, "thread_id": thread_id, "html": html}
        response = httpx.post(settings.report_webhook_url, json=payload, timeout=10)
        response.raise_for_status()
        status = response.status_code
    return Published(report_id, path, status)
