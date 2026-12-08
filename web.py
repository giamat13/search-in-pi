"""Web page for main.py:  python web.py  (then it opens http://127.0.0.1:8314)"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import main

PORT = 8314
HERE = os.path.dirname(os.path.abspath(__file__))
HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
busy = threading.Lock()  # one job at a time: two would write the same parts
process = None
IMPACT_FLAG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "impact.flag")  # the slider, read by the search while it runs


def set_impact(percent: int):
    with open(IMPACT_FLAG, "w") as f:
        f.write(str(percent))


def impact_percent(value) -> int:
    """The slider's value as a percent from 1 to 100 (ValueError or TypeError for junk)."""
    return min(max(int(value), 1), 100)



def disk_status(folder: str) -> dict:
    digits = size = 0
    for i in range(main.parts_on_disk(folder)):
        digits, size = digits + main.part_info(i)[3], size + os.path.getsize(main.part_file(i, folder)[0])
    free = shutil.disk_usage(folder if os.path.isdir(folder) else HERE).free
    return {"digits": digits, "gigabytes": round(size / 1e9, 1), "free": round(free / 1024**3)}


def digits(start: int, length: int) -> str:
    """Digits of pi for the page background: from the saved computed digits if they reach, else from the parts."""
    length = max(0, min(length, 300_000))
    cache = os.path.join(main.PARTS_DIR, "computed_pi.txt")
    if os.path.exists(cache) and os.path.getsize(cache) - 1 >= start - 1 + length:
        with open(cache, "rb") as f:
            f.seek(start)  # the file is "3" and then the decimals, so decimal k is at byte k
            return f.read(length).decode()
    return main.digits_at(start, length)


def build_args(s: dict) -> list:
    """Turn the form into main.py arguments. Raises ValueError on bad input."""
    def number(name, kind):
        value = str(s.get(name, "")).strip()
        return None if value == "" else str(kind(value))

    args = []
    if s.get("real"):
        args.append("real")
    elif s.get("auto"):
        allow = [a for a in str(s.get("allow", "")).split(",") if a]
        if not allow or set(allow) - {"ready", "compute"}:
            raise ValueError("Choose at least one place to search")
        args += ["auto", f"--allow={','.join(allow)}"]
        given = [(name, value) for name, kind in (("digits", int), ("seconds", float), ("until", int))
                 if (value := number(name, kind)) is not None]
        if len(given) != 1:
            raise ValueError("Fill in exactly one: digits, seconds or number of matches")
        args.append(f"--{given[0][0]}={given[0][1]}")
    elif (stream := number("stream", float)) is not None:
        if number("gb", float) is not None or number("compute", int) is not None:
            raise ValueError("Stream mode cannot be combined with download or compute")
        args += ["stream", stream]
    else:
        if (gb := number("gb", float)) is not None:
            args.append(gb)
        if (digits := number("compute", int)) is not None:
            args += ["compute", digits]
    for name, kind in (("grid", int), ("grid_context", int), ("first", int), ("show", int), ("context", int), ("workers", int), ("downloads", int), ("keep_free", float), ("budget", float)):
        if (value := number(name, kind)) is not None:
            args.append(f"--{name.replace('_', '-')}={value}")
    if resume := str(s.get("resume", "")):
        if not re.fullmatch(r"\d+:\d+:[\d,]*", resume):
            raise ValueError("Bad resume point")
        args.append(f"--resume={resume}")
    args.append("--save")  # every search keeps the parts it finished, also when stopped
    if folder := str(s.get("dir", "")).strip():
        args.append(f"--dir={folder}")
    if bits := str(s.get("bw", "")).strip():
        if not (bits.isascii() and set(bits) <= {"0", "1"}):
            raise ValueError("A black and white picture is 0s and 1s only")
        args.append(f"--bw={bits}")
    queries = str(s.get("search", "")).split()
    if any(main.to_digits(q) is None for q in queries):  # also keeps "--flags" out
        raise ValueError("Search for digits or letters only")
    if queries:
        args += ["--search", *queries]
    return args


def kill():
    if process and process.poll() is None:
        if os.name == "nt":  # /T also ends the search processes it started
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
        else:
            os.killpg(process.pid, 9)


class Handler(BaseHTTPRequestHandler):
    def reply(self, code: int, text: str, kind: str = "text/plain"):
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.end_headers()
        self.wfile.write(text.encode())

    def do_GET(self):
        url = urlsplit(self.path)
        if self.headers["Host"] not in HOSTS or url.path not in ("/", "/status", "/digits"):
            return self.reply(404, "Not found")
        if url.path == "/digits":
            query = parse_qs(url.query)
            try:
                start, length = int(query["start"][0]), int(query["length"][0])
            except (KeyError, ValueError):
                return self.reply(400, "start and length are numbers")
            return self.reply(200, digits(max(start, 1), length))
        if url.path == "/status":
            folder = parse_qs(url.query).get("dir", [main.PARTS_DIR])[0]
            return self.reply(200, json.dumps(disk_status(folder)), "application/json")
        with open(os.path.join(HERE, "page.html"), encoding="utf-8") as f:
            page = f.read()
        for key, value in (("DIR", main.PARTS_DIR), ("WORKERS", main.SEARCHERS), ("DOWNLOADS", main.DOWNLOADS),
                           ("FREE", main.MIN_FREE // 1024**3)):
            page = page.replace(f"__{key}__", str(value).replace("&", "&amp;").replace('"', "&quot;"))
        self.reply(200, page, "text/html")

    def do_POST(self):
        # other websites must not control this: the Host check stops DNS rebinding,
        # and a JSON content type cannot be sent cross-origin without a preflight
        if self.headers["Host"] not in HOSTS or self.headers["Content-Type"] != "application/json":
            return self.reply(403, "Forbidden")
        if self.path == "/stop":
            kill()
            return self.reply(200, "Stopped")
        if self.path == "/impact":
            try:
                set_impact(impact_percent(json.loads(self.rfile.read(int(self.headers["Content-Length"])))["impact"]))
            except (ValueError, KeyError, TypeError) as e:
                return self.reply(400, f"❌ {e}")
            return self.reply(200, "OK")
        if self.path != "/run":
            return self.reply(404, "Not found")
        try:
            settings = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            args = build_args(settings)
            set_impact(impact_percent(settings.get("impact", 100)))
        except (ValueError, TypeError, AttributeError) as e:
            return self.reply(400, f"❌ {e}")
        if not busy.acquire(blocking=False):  # an old run (a closed tab, a reload): the newest request replaces it
            kill()
            if not busy.acquire(timeout=10):
                return self.reply(409, "❌ A job is already running")
        try:
            self.run_job(args)
        finally:
            kill()  # also when the browser tab was closed
            busy.release()

    def run_job(self, args: list):
        global process
        process = subprocess.Popen(
            [sys.executable, "-u", os.path.join(HERE, "main.py"), *args],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PI_IMPACT": IMPACT_FLAG}, start_new_session=True)
        process.stdin.write(b"q\n")  # without --search it would wait for a question
        process.stdin.close()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        for line in process.stdout:
            if b"Enter the digits" not in line:
                self.wfile.write(line)
        code = process.wait()
        self.wfile.write(f"\n--- {'finished' if code == 0 else f'stopped (code {code})'} ---\n".encode())


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Open http://127.0.0.1:{PORT}  (Ctrl+C to quit)", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        kill()
