"""Tool result contract.

Every tool returns (content, artifact):
- content: what the model reads, starting with a result id such as [R3f9a1] that answers cite;
- artifact: stored in graph state, including every number the model was shown (tables, notes and passages),
  for grounding checks.
"""

import uuid

import numpy as np
import pandas as pd

from marginpilot.guards.grounding import extract_numbers

MAX_ROWS = 30


class ToolDenied(PermissionError):
    pass


def require_role(state: dict, allowed: set[str]) -> None:
    role = state.get("role", "viewer")
    if role not in allowed:
        raise ToolDenied(f"Role '{role}' may not use this tool.")


def tool_result(
    tool: str,
    args: dict,
    sections: dict[str, pd.DataFrame],
    note: str = "",
    text_numbers: list[float] | None = None,
) -> tuple[str, dict]:
    """text_numbers: numbers the model sees inside free text (e.g. policy passages), for grounding."""
    result_id = "R" + uuid.uuid4().hex[:5]
    parts, numbers, rows = [f"[{result_id}] {tool}"], list(text_numbers or []), {}
    for title, df in sections.items():
        numbers.extend(value for _, value, _ in extract_numbers(title))  # e.g. "last 13 weeks"
        shown = df.head(MAX_ROWS).apply(_dates_as_text).round(2)
        suffix = f" (first {MAX_ROWS} of {len(df)} rows)" if len(df) > MAX_ROWS else ""
        parts.append(f"## {title}{suffix}\n{shown.to_csv(index=False).strip()}")
        values = shown.select_dtypes("number").to_numpy(dtype=float).ravel()
        numbers.extend(values[~np.isnan(values)].tolist())
        for cell in shown.select_dtypes(exclude="number").astype(str).to_numpy().ravel():
            numbers.extend(value for _, value, _ in extract_numbers(cell))  # e.g. "discount above 60%"
        rows[title] = shown.astype(object).where(shown.notna(), None).to_dict("records")
    if note:
        parts.append(note)
        numbers.extend(value for _, value, _ in extract_numbers(note))  # e.g. "Total change: -646547.14 EUR."
    content = "\n\n".join(parts)
    return content, {
        "id": result_id,
        "tool": tool,
        "args": args,
        "content": content,
        "numbers": numbers,
        "rows": rows,
    }


def _dates_as_text(column: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(column):
        return column.dt.strftime("%Y-%m-%d")
    return column
