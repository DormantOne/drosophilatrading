"""
File: app.py
Role: Flask entrypoint for the Mycelium cognitive market lab.
Depends on: flask, config.py, runtime.py
Used by: run_local.sh
Writes persistent state: indirectly through runtime.py
Calls LLM: no
"""

from __future__ import annotations

import traceback

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from config import HOST, PORT
from runtime import Runtime

app = Flask(__name__, template_folder="templates", static_folder="static")
RT = Runtime()


@app.errorhandler(Exception)
def handle_error(e):
    if isinstance(e, HTTPException):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": e.description, "code": e.code}), e.code
        return e
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": str(e),
                         "trace": traceback.format_exc()[-3000:]}), 500
    raise e


@app.get("/")
def root():
    return render_template("index.html")


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


@app.get("/.well-known/appspecific/com.chrome.devtools.json")
def chrome_probe():
    return ("", 204)


@app.get("/api/overview")
def api_overview():
    return jsonify({"ok": True, **RT.get_overview()})


@app.get("/api/pulse")
@app.post("/api/pulse")
def api_pulse():
    args = request.args if request.method == "GET" else (request.get_json(silent=True) or {})
    feed = str(args.get("feed", "1")) != "0"
    sample = str(args.get("sample", "1")) != "0"
    decide = str(args.get("decide", "1")) != "0"
    return jsonify(RT.pulse(feed=feed, sample=sample, decide=decide))


@app.get("/api/biopsy")
def api_biopsy():
    kind = request.args.get("kind", "system")
    node_id = request.args.get("node_id", type=int)
    files = request.args.get("files", "1") != "0"
    return jsonify({"ok": True, **RT.biopsy(kind=kind, node_id=node_id, include_files=files)})


@app.get("/api/nets")
def api_nets():
    return jsonify({"ok": True, "nets": RT.net_pool.get_net_list(),
                     "summary": RT.net_pool.get_lens_summary(),
                     "signal": RT.net_pool.get_longevity_signal()})


@app.get("/api/theories")
def api_theories():
    from kg import get_active_theories, get_stats
    return jsonify({"ok": True, "theories": get_active_theories(),
                     "kg_stats": get_stats()})


@app.get("/api/foveal")
def api_foveal():
    from llm import get_foveal_stats
    return jsonify({"ok": True, **get_foveal_stats()})


@app.get("/api/llm_test")
def api_llm_test():
    """Test LLM connectivity. Optional ?backend=openai or ?backend=ollama"""
    from llm import test_llm_connection
    backend = request.args.get("backend", None)
    return jsonify({"ok": True, **test_llm_connection(backend)})


@app.get("/api/dream")
def api_dream():
    from dreamer import get_dream_stats
    return jsonify({"ok": True, **get_dream_stats()})


@app.post("/api/runner/start")
def api_runner_start():
    interval = request.args.get("interval", default=None, type=int)
    return jsonify(RT.runner_start(interval=interval))


@app.post("/api/runner/stop")
def api_runner_stop():
    return jsonify(RT.runner_stop_now())


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False)
