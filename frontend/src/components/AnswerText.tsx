import type { ReactNode } from "react";
import type { ToolResult } from "../types";

const INLINE = /(\[R[0-9a-f]{5}\]|\*\*[^*]+\*\*)/g;
const BULLET = /^\s*[-*•]\s+/;

interface Props {
  text: string;
  results: ToolResult[];
  openId: string | null;
  onCite: (id: string) => void;
}

/** Answer text with paragraphs, bullets, bold, and result ids as buttons that open their source. */
export function AnswerText({ text, results, openId, onCite }: Props) {
  const known = new Set(results.map((r) => r.id));
  const inline = (line: string) =>
    line.split(INLINE).map((part, i): ReactNode => {
      const id = /^\[(R[0-9a-f]{5})\]$/.exec(part)?.[1];
      if (id && known.has(id)) {
        return (
          <button
            key={i}
            type="button"
            className="cite"
            aria-expanded={openId === id}
            aria-label={`Source ${id}`}
            onClick={() => onCite(id)}
          >
            {id}
          </button>
        );
      }
      if (id) return <span key={i} className="cite cite--static">{id}</span>;
      if (part.startsWith("**")) return <strong key={i}>{part.slice(2, -2)}</strong>;
      return part;
    });

  const blocks: ReactNode[] = [];
  let bullets: string[] = [];
  const flush = () => {
    if (bullets.length) blocks.push(<ul key={blocks.length}>{bullets.map((b, i) => <li key={i}>{inline(b)}</li>)}</ul>);
    bullets = [];
  };
  for (const line of text.split("\n")) {
    if (BULLET.test(line)) {
      bullets.push(line.replace(BULLET, ""));
      continue;
    }
    flush();
    const trimmed = line.replace(/^#+\s*/, "").trim();
    if (trimmed) blocks.push(<p key={blocks.length}>{inline(trimmed)}</p>);
  }
  flush();
  return <div className="answer-text">{blocks}</div>;
}
