import httpx

from marginpilot import reports
from marginpilot.config import Settings

RESULTS = [
    {"id": "Rabc12", "tool": "margin_bridge", "rows": {"bridge": [{"item": "mix", "eur": -1200.5}]}},
    {"id": "Rdef34", "tool": "run_sql", "rows": {"rows": [{"x": 1}]}},
]


def test_render_includes_only_cited_results_and_escapes_text():
    html = reports.render("Mix cost <b>1.2K</b> [Rabc12]", RESULTS, "Title", "meta")
    assert "[Rabc12] margin_bridge" in html
    assert "Rdef34" not in html
    assert "&lt;b&gt;" in html
    assert "<table" in html


def test_publish_writes_the_outbox_and_posts_the_webhook(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None, report_outbox=str(tmp_path), report_webhook_url="http://hook.test/reports"
    )
    monkeypatch.setattr(reports, "get_settings", lambda: settings)
    posted = {}

    def fake_post(url, json, timeout):
        posted.update(url=url, payload=json)
        return httpx.Response(202, request=httpx.Request("POST", url))

    monkeypatch.setattr(reports.httpx, "post", fake_post)
    published = reports.publish("Mix -1,200.50 EUR [Rabc12]", RESULTS, "thread-1")

    assert published.path.exists()
    assert published.webhook_status == 202
    assert posted["url"] == "http://hook.test/reports"
    assert posted["payload"]["thread_id"] == "thread-1"
