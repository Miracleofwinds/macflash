"""Exercise an unpacked MacFlash release with an isolated home and no model weights."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class OtherService(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')


def smoke(executable: Path, home: Path) -> None:
    env = dict(os.environ, HOME=str(home), PYTHONDONTWRITEBYTECODE="1", NO_PROXY="127.0.0.1")
    env.pop("PYTHONPATH", None)
    state = home / ".macflash/daemon.json"
    pid = home / ".macflash/daemon.pid"

    def run(*args, success=True):
        result = subprocess.run([str(executable), *args], cwd=home, env=env,
                                capture_output=True, text=True, timeout=45)
        if (result.returncode == 0) != success:
            raise RuntimeError(f"Unexpected result for {args}: {result.stdout} {result.stderr}")
        return result.stdout

    try:
        with HTTPServer(("127.0.0.1", 0), OtherService) as busy:
            thread = threading.Thread(target=busy.serve_forever, daemon=True)
            thread.start()
            try:
                run("up", "--no-external", "--port", str(busy.server_port), success=False)
                assert not state.exists() and not pid.exists()
            finally:
                busy.shutdown()
                thread.join()
        print(run("up", "--no-external", "--port", "0"))
        st = json.loads(state.read_text())
        assert st["pid"] == int(pid.read_text())
        assert st["port"] > 0
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for endpoint in ("/health", "/ui", "/v1/models", "/api/status"):
            with client.open(f"http://127.0.0.1:{st['port']}{endpoint}", timeout=5) as response:
                assert response.status == 200
                data = response.read()
                if endpoint == "/health":
                    assert json.loads(data)["pid"] == st["pid"]
                if endpoint == "/v1/models":
                    assert json.loads(data)["data"] == []
                print(endpoint, response.status)
        run("status")
        run("up", "--no-external", "--port", "0")
        assert st == json.loads(state.read_text())
    finally:
        if state.exists():
            print(run("down"))
    assert not state.exists() and not pid.exists()
    run("status", success=False)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="macflash-smoke-") as folder:
        smoke(Path(sys.argv[1]).resolve(), Path(folder))
