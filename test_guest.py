import json
import secrets
import threading
import unittest
from http.server import HTTPServer, BaseHTTPRequestHandler
from http.client import HTTPConnection
from urllib.parse import urlencode

import guest


class Routes(BaseHTTPRequestHandler):
    def reply(self, value, status=200):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply("model")

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.reply("simulation")

    def log_message(self, *args):
        pass


class Guest(guest.Gate, Routes):
    pass


class GuestTests(unittest.TestCase):
    def setUp(self):
        guest.sessions.clear()
        guest.failures.clear()
        self.server = HTTPServer(("127.0.0.1", 0), Guest)
        self.password = secrets.token_urlsafe()
        self.server.salt = secrets.token_bytes(16)
        self.server.verifier = guest.derive(self.password, self.server.salt)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.cookie = ""

    def request(self, path, body=None):
        conn = HTTPConnection(*self.server.server_address, timeout=4)
        headers = {
            "Cookie": self.cookie,
            "Content-Type": "application/x-www-form-urlencoded",
        }
        conn.request("GET" if body is None else "POST", path, body, headers)
        res = conn.getresponse()
        data = res.read()
        conn.close()
        return res.status, data, res.getheader("Set-Cookie")

    def test_protected_routes(self):
        self.assertIn(b"Guest password", self.request("/")[1])
        for path in ("/meta", "/accuracy", "/waivers", "/run", "//meta"):
            for body in (None, "{}"):
                self.assertEqual(self.request(path, body)[0], 401)
        self.assertEqual(self.request("/login", "password=wrong")[0], 401)

    def test_guest_access_and_logout(self):
        code, _, cookie = self.request("/login", urlencode({"password": self.password}))
        self.assertEqual(code, 303)
        for value in ("Secure", "HttpOnly", "SameSite=Lax"):
            self.assertIn(value, cookie)
        self.cookie = cookie.split(";")[0]
        self.assertEqual(self.request("/meta")[0], 200)
        self.assertEqual(self.request("/run", "{}")[0], 200)
        self.assertEqual(self.request("/accuracy")[1], b"[]")
        for body in (None, "{}"):
            self.assertEqual(self.request("/waivers", body)[0], 404)
        self.assertEqual(self.request("/logout", "")[0], 303)
        self.assertEqual(self.request("/meta")[0], 401)

    def test_rate_limit(self):
        for _ in range(12):
            self.assertEqual(self.request("/login", "password=")[0], 401)
        self.assertEqual(self.request("/login", "password=")[0], 429)
