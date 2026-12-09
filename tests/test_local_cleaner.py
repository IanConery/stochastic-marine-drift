"""End-to-end tests for scripts/run_local_cleaner.py against a mock stateless llama-server."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading

from scripts.run_local_cleaner import clean_wikitext, extract_infobox_hints


class _MockLlamaHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible mock for llama-server /v1/models and /v1/chat/completions."""

    call_count = 0

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path.endswith("/models"):
            body = json.dumps({"data": [{"id": "qwen-3.6-27b-ud-q5-xl.gguf"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).call_count += 1

        user_msg = payload["messages"][1]["content"]
        schema_name = payload.get("response_format", {}).get("json_schema", {}).get("name", "")

        if schema_name == "pass1_triage":
            if "Atocha" in user_msg:
                reply = {
                    "is_valid_caribbean_casualty": True,
                    "loss_region": "Florida Keys",
                    "rejection_reason": None,
                    "confidence": 0.98,
                }
            elif "Borderline Sloop" in user_msg:
                # Low-confidence rejection -> must still be promoted to Pass 2
                reply = {
                    "is_valid_caribbean_casualty": False,
                    "loss_region": "Bahamas",
                    "rejection_reason": "uncertain_location",
                    "confidence": 0.60,
                }
            else:
                reply = {
                    "is_valid_caribbean_casualty": False,
                    "loss_region": "North Sea",
                    "rejection_reason": "outside_caribbean_basin",
                    "confidence": 0.97,
                }
            content = f"<think>brief internal check</think>\n{json.dumps(reply)}"
        else:
            if "Atocha" in user_msg:
                reply = {
                    "is_valid_maritime_casualty": True,
                    "rejection_reason": None,
                    "vessel_name": "Nuestra Señora de Atocha",
                    "loss_year": 1622,
                    "casualty_fate": "foundered_deep",
                    "is_censored_survival": False,
                    "macro_archetype": "3_mast_square",
                    "rig_type": "square",
                    "mast_count": 3,
                    "tonnage": 550.0,
                    "draft_m": 4.8,
                    "armament_guns": 20,
                    "water_depth_m": 17.0,
                    "wreck_lat": 24.5292,
                    "wreck_lon": -82.2525,
                    "lkp_lat": None,
                    "lkp_lon": None,
                    "lkp_description": "Departed Havana bound for Spain",
                    "cause_of_loss": "hurricane",
                    "taphonomic_exposure": "exposed_high_energy",
                    "nationality": "Spanish",
                    "evidence_quote": "sank off the Florida Keys in 1622 during a hurricane",
                    "confidence": 0.98,
                }
            else:
                reply = {
                    "is_valid_maritime_casualty": True,
                    "rejection_reason": None,
                    "vessel_name": "Borderline Sloop",
                    "loss_year": 1718,
                    "casualty_fate": "survived_damaged",
                    "is_censored_survival": True,
                    "macro_archetype": "1_mast_fore_aft",
                    "rig_type": "fore_and_aft",
                    "mast_count": 1,
                    "tonnage": 70.0,
                    "draft_m": None,
                    "armament_guns": None,
                    "water_depth_m": None,
                    "wreck_lat": None,
                    "wreck_lon": None,
                    "lkp_lat": None,
                    "lkp_lon": None,
                    "lkp_description": "Off Nassau",
                    "cause_of_loss": "storm_gale",
                    "taphonomic_exposure": "unknown",
                    "nationality": "British",
                    "evidence_quote": "jettisoned cargo and limped into Nassau after the gale",
                    "confidence": 0.90,
                }
            content = json.dumps(reply)

        resp = {"choices": [{"message": {"content": content}}]}
        body = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


def test_wikitext_cleanup_and_infobox_hints():
    """Verify citations/references are stripped and infobox + coord hints are preserved."""
    raw = (
        "{{Infobox ship\n"
        "| Ship tonnage = 550 tons\n"
        "| Ship fate = Sank in hurricane, 1622\n"
        "}}\n"
        "The '''Atocha''' sank near [[Florida Keys|the Keys]]<ref>Citation 1</ref> at {{coord|24.53|N|82.25|W}}.\n"
        "== References ==\n"
        "Ignored bibliography entry mentioning North Sea."
    )
    hints = extract_infobox_hints(raw)
    prose = clean_wikitext(raw)

    assert "550 tons" in hints
    assert "{{coord|24.53|N|82.25|W}}" in hints
    assert "Ignored bibliography" not in prose
    assert "Citation 1" not in prose
    assert "the Keys" in prose


def test_two_pass_cleaner_end_to_end_and_resume(tmp_path: Path):
    """Verify Pass 1 + Pass 2 + verifier + checkpoint resume against mock llama-server."""
    _MockLlamaHandler.call_count = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLlamaHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        input_jsonl = tmp_path / "raw.jsonl"
        out_dir = tmp_path / "out"
        rows = [
            {
                "title": "Nuestra Señora de Atocha",
                "categories": ["1622 shipwrecks"],
                "full_text": "The Spanish galleon sank off the Florida Keys in 1622 during a hurricane.",
                "wiki_url": "https://en.wikipedia.org/wiki/Atocha",
            },
            {
                "title": "Borderline Sloop",
                "categories": ["1718 maritime incidents"],
                "full_text": "The sloop jettisoned cargo and limped into Nassau after the gale.",
                "wiki_url": "https://en.wikipedia.org/wiki/Borderline_Sloop",
            },
            {
                "title": "HMS North Sea Wreck",
                "categories": ["1805 shipwrecks"],
                "full_text": "Served once in Jamaica, later wrecked in the North Sea off Scotland.",
                "wiki_url": "https://en.wikipedia.org/wiki/HMS_North_Sea_Wreck",
            },
        ]
        input_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        cmd = [
            sys.executable,
            "scripts/run_local_cleaner.py",
            "--pass",
            "both",
            "--base-url",
            f"http://127.0.0.1:{port}/v1",
            "--input",
            str(input_jsonl),
            "--out-dir",
            str(out_dir),
            "--concurrency",
            "2",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stdout + res.stderr

        # 3 Pass 1 calls + 2 Pass 2 calls (Atocha kept + Borderline promoted; North Sea rejected in Pass 1)
        assert _MockLlamaHandler.call_count == 5

        cleaned = [json.loads(line) for line in (out_dir / "cleaned_shipwrecks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(cleaned) == 2
        assert {r["title"] for r in cleaned} == {"Nuestra Señora de Atocha", "Borderline Sloop"}

        gj = json.loads((out_dir / "cleaned_shipwrecks.geojson").read_text(encoding="utf-8"))
        assert len(gj["features"]) == 1  # Only Atocha has wreck_lat/lon

        rejected = [json.loads(line) for line in (out_dir / "rejected_records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rejected) == 1
        assert rejected[0]["title"] == "HMS North Sea Wreck"

        # Re-running with --resume must make ZERO additional LLM calls
        res2 = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res2.returncode == 0, res2.stdout + res2.stderr
        assert _MockLlamaHandler.call_count == 5
    finally:
        server.shutdown()
        server.server_close()
