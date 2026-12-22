"""Serve the dashboard to phones on the same Wi-Fi.

Browsers only allow the camera over HTTPS, and this data must not be open to the whole network,
so this serves everything from one HTTPS address and only to phones paired with a one-time code.
"""

import argparse
import hashlib
import ipaddress
import platform
import secrets
import socket
import subprocess
import sys
from collections.abc import Callable
from contextlib import asynccontextmanager
from http.cookies import SimpleCookie
from pathlib import Path

import segno
import uvicorn
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel
from starlette.responses import JSONResponse
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from . import config
from .app import create_app

COOKIE = "paired"
COOKIE_DAYS = 30
ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"  # nothing that looks like something else
CODE_LENGTH = 8
MAX_WRONG = 10  # wrong codes before a new one is made
CERTIFICATE_DAYS = 90


class Pairing:
    """One-time codes, and which phones have used one. Forgotten when the server stops."""

    def __init__(self, announce: Callable[[str], None]):
        self.announce = announce  # shows a new code to whoever is at the computer
        self.paired: set[str] = set()
        self._renew()

    def _renew(self) -> None:
        self.code = "".join(secrets.choice(ALPHABET) for _ in range(CODE_LENGTH))
        self.wrong = 0
        self.announce(self.code)

    def pair(self, code: str) -> str | None:
        """Trade a code for a token, or None if it is wrong."""
        if not secrets.compare_digest(code.strip().upper().encode(), self.code.encode()):
            self.wrong += 1
            if self.wrong >= MAX_WRONG:
                self._renew()
            return None
        token = secrets.token_urlsafe(32)
        self.paired.add(_digest(token))
        self._renew()
        return token

    def knows(self, token: str) -> bool:
        return _digest(token) in self.paired


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class PairedOnly:
    """Refuses everything, WebSockets included, from phones that haven't paired."""

    def __init__(self, app: ASGIApp, pairing: Pairing):
        self.app = app
        self.pairing = pairing

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan" or self._allowed(scope):
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            reply = JSONResponse({"detail": "This phone isn't paired"}, status_code=401)
            await reply(scope, receive, send)

    def _allowed(self, scope: Scope) -> bool:
        for name, value in scope["headers"]:
            if name == b"cookie":
                cookie = SimpleCookie(value.decode("latin-1")).get(COOKIE)
                if cookie and self.pairing.knows(cookie.value):
                    return True
        return False


class Code(BaseModel):
    code: str


def create_phone_app(
    data_dir: Path, web: Path, origin: str, announce: Callable[[str], None]
) -> FastAPI:
    config.ORIGINS = [origin]
    api = create_app(data_dir)
    pairing = Pairing(announce)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Mounted apps aren't started on their own.
        async with api.router.lifespan_context(api):
            yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.post("/pair-phone", status_code=204)
    async def pair_phone(body: Code, response: Response):
        token = pairing.pair(body.code)
        if token is None:
            raise HTTPException(403, "That code is wrong or already used")
        response.set_cookie(
            COOKIE,
            token,
            max_age=COOKIE_DAYS * 24 * 3600,
            httponly=True,
            secure=True,
            samesite="strict",
        )

    app.mount("/api", PairedOnly(api, pairing))
    app.mount("/", StaticFiles(directory=web, html=True))
    return app


def local_address() -> str:
    """This computer's address on the local network."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))  # picks a route; sends nothing
            address = probe.getsockname()[0]
        except OSError:
            address = "127.0.0.1"
    if address.startswith("127."):
        sys.exit("Not connected to a network. Join the same Wi-Fi as your phone first")
    return address


def behind_windows(address: str) -> bool:
    """Whether this is WSL with an address of its own, which only Windows itself can reach."""
    wsl = "microsoft" in platform.release().lower()
    return wsl and ipaddress.ip_address(address) in ipaddress.ip_network("172.16.0.0/12")


def windows_steps(address: str, port: int) -> str:
    return f"""Phones can't reach this program yet, because it runs inside Windows (WSL).

The easy way: film with the phone's own camera app, copy the video to this computer, run
./start.sh and upload it on the Collect page.

To use the phone's browser instead, let Windows pass phones on:
1. In Windows, right-click Start, choose "Terminal (Admin)", and run both lines:
   netsh interface portproxy add v4tov4 listenport={port} listenaddress=0.0.0.0 connectport={port} connectaddress={address}
   netsh advfirewall firewall add rule name="MindSpeakAI phone" dir=in action=allow protocol=TCP localport={port} remoteip=localsubnet
2. In the same window run `ipconfig`, and find "IPv4 Address" under your Wi-Fi.
3. Here, run: ./start.sh --phone --address THAT_ADDRESS
Step 1 is needed again after Windows restarts, as the address changes. To undo it:
   netsh interface portproxy delete v4tov4 listenport={port} listenaddress=0.0.0.0
   netsh advfirewall firewall delete rule name="MindSpeakAI phone"
"""  # noqa: E501


def certificate(folder: Path, address: str) -> tuple[Path, Path]:
    """A self-signed certificate for this address, made again when it changes or runs out."""
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    cert, key = folder / f"{address}.crt", folder / f"{address}.key"
    if cert.exists() and key.exists():
        check = ["openssl", "x509", "-checkend", "86400", "-noout", "-in", str(cert)]
        if subprocess.run(check, capture_output=True).returncode == 0:
            return cert, key
    key.touch(mode=0o600)
    command = [
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256",
        "-days", str(CERTIFICATE_DAYS), "-subj", "/CN=Activity demo",
        "-addext", f"subjectAltName=IP:{address}",
        "-addext", "extendedKeyUsage=serverAuth",
        "-keyout", str(key), "-out", str(cert),
    ]  # fmt: skip
    subprocess.run(command, check=True, capture_output=True)
    return cert, key


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the dashboard to phones on this Wi-Fi")
    parser.add_argument("--web", type=Path, required=True, help="the exported dashboard")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument(
        "--address",
        type=ipaddress.IPv4Address,
        help="where phones find this computer, if that isn't its own address",
    )
    args = parser.parse_args()
    if not (args.web / "index.html").exists():
        sys.exit(f"No dashboard in {args.web}. Run phone.sh, which builds it")

    own = local_address()
    if args.address is None and behind_windows(own):
        sys.exit(windows_steps(own, args.port))
    address = str(args.address or own)
    origin = f"https://{address}:{args.port}"

    def announce(code: str) -> None:
        # The code sits after the #, which browsers never send, so it can't end up in a log.
        url = f"{origin}/pair/#{code}"
        print("\nTo pair a phone, scan this with its camera:\n")
        segno.make(url, error="m").terminal(compact=True)
        print(f"\nOr open {origin}/pair/ and enter {code[:4]} {code[4:]}")
        print(
            "Each code works once. Your phone will warn about the certificate: that's expected.\n"
        )

    cert, key = certificate(config.DATA_DIR / "phone", address)
    app = create_phone_app(config.DATA_DIR, args.web, origin, announce)
    uvicorn.run(
        app,
        host=own,
        port=args.port,
        ssl_certfile=str(cert),
        ssl_keyfile=str(key),
        log_level="warning",
    )


if __name__ == "__main__":
    main()
