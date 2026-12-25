"""Separate, password-protected guest entrypoint for the Sunday image."""

from collections import deque
from hashlib import scrypt
from http.cookies import SimpleCookie, CookieError
from http.server import HTTPServer
import os
from pathlib import Path
import secrets
import time
from urllib.parse import parse_qs

COOKIE = "__Host-sunday"
TTL = 8 * 3600
sessions = {}
failures = deque()
LOGIN = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sunday · Guest access</title><style>
*{box-sizing:border-box}body{margin:0;display:grid;place-items:center;background:#f2f5ef;
min-height:100svh;color:#163b32;font:16px system-ui,sans-serif}
main{width:min(92vw,390px);padding:30px;border-radius:22px;background:white;
box-shadow:0 12px 45px #1538290d}b{font-size:23px;letter-spacing:-1px}
h1{font-size:26px;margin:30px 0 6px}p{color:#476259;margin:0 0 24px}
input,button{width:100%;padding:14px;border-radius:10px;font:inherit}
input{margin:8px 0 16px;border:1px solid #b4c5bd}button{background:#145b45;color:white;border:none;
font-weight:bold;cursor:pointer}small{display:block;color:#a22;margin-top:12px}
</style><main><b>/// Sunday</b><h1>Lineup lab</h1><p>Explore PPR projections and try lineup changes as a guest.</p>
<form action="/login" method="post"><label>Guest password<input name="password" type="password"
autocomplete="current-password" required maxlength="128"></label><button>Open lineup lab</button>
<small role="alert">MESSAGE</small></form></main></html>"""


def derive(password, salt):
    return scrypt(password.encode(), salt=salt, n=16384, r=8, p=1, dklen=32)


class Gate:
    def end_headers(self):
        self.send_header("X-Robots-Tag", "noindex, nofollow, noarchive")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def token(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
        except CookieError:
            return ""
        return cookie[COOKIE].value if COOKIE in cookie else ""

    def authorized(self):
        return sessions.get(self.token(), 0) > time.monotonic()

    def redirect(self, token=""):
        self.send_response(303)
        self.send_header(
            "Set-Cookie",
            f"{COOKIE}={token}; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age={TTL if token else 0}",
        )
        self.send_header("Location", "/")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def prompt(self, message="", code=200):
        self.reply(LOGIN.replace("MESSAGE", message).encode(), code)

    def login(self):
        now = time.monotonic()
        while failures and failures[0] < now - 60:
            failures.popleft()
        if len(failures) >= 12:
            return self.prompt("Too many attempts. Try again in a minute.", 429)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if (
                not 0 < length <= 1024
                or self.headers.get_content_type()
                != "application/x-www-form-urlencoded"
            ):
                return self.send_error(400)
            values = parse_qs(self.rfile.read(length).decode(), max_num_fields=1)
        except ValueError:
            return self.send_error(400)
        password = values.get("password", [""])[0]
        if not password or not secrets.compare_digest(
            derive(password, self.server.salt), self.server.verifier
        ):
            failures.append(now)
            return self.prompt("Incorrect password. Try again.", 401)
        for k in list(sessions):
            if sessions[k] <= now:
                del sessions[k]
        if len(sessions) >= 512:
            sessions.pop(next(iter(sessions)))
        token = secrets.token_urlsafe(32)
        sessions[token] = now + TTL
        self.redirect(token)

    def do_GET(self):
        if not self.authorized():
            if self.path == "/":
                return self.prompt()
            return self.reply({"error": "Sign in required"}, 401)
        if self.path == "/":
            page = Path(__file__).with_name("index.html").read_text()
            page = page.replace(
                "</head>",
                "<style>#waiverTab,#trackTab{display:none!important}</style></head>",
            )
            page = page.replace(
                '<div class="brand">',
                '<form method="post" action="/logout"><button>Guest · Sign out</button></form><div class="brand">',
                1,
            )
            return self.reply(page.encode())
        if self.path == "/meta":
            return super().do_GET()
        if self.path == "/accuracy":
            return self.reply([])
        self.send_error(404)

    def do_POST(self):
        if self.path == "/login":
            return self.login()
        if not self.authorized():
            return self.reply({"error": "Sign in required"}, 401)
        if self.path == "/logout":
            sessions.pop(self.token(), None)
            return self.redirect()
        if self.path == "/run":
            size = self.headers.get("Content-Length", "")
            if (
                not size.isascii()
                or not size.isdecimal()
                or len(size) > 5
                or not 0 < int(size) <= 32768
            ):
                return self.send_error(400)
            return super().do_POST()
        self.send_error(404)


if __name__ == "__main__":
    from serve import Sunday

    class GuestSunday(Sunday):
        def __call__(self, *args):
            if time.monotonic() >= self.next_check:
                try:
                    self.refresh()
                except Exception as exc:
                    print("Retaining previous model", type(exc).__name__)

            class Guest(Gate, self.handler):
                pass

            Guest(*args)

    salt, digest = map(bytes.fromhex, os.environ.pop("GUEST_VERIFIER").split(":"))
    if len(salt) != 16 or len(digest) != 32:
        raise ValueError("Missing guest verifier")
    with HTTPServer(("0.0.0.0", int(os.environ["PORT"])), GuestSunday()) as server:
        server.salt, server.verifier = salt, digest
        server.serve_forever()
