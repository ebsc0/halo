"""A desktop the demo drives: `screenshot()`, `click(x, y)`, `type(text)`, `press(key)`, `run(command)` and
`close()`, with two backends.

- `daytona`: a Daytona sandbox with a Linux desktop (XFCE at `size`), driven through its computer-use API.
  `run` executes a shell command in the sandbox with `DISPLAY` set, to install and start an application, and
  `put` writes a file there. It reads DAYTONA_API_KEY and DAYTONA_API_URL from the environment and needs
  `daytona[v0-sdk]`.
- `browser`: a headless Chromium through Playwright with a `size` viewport; `run(url)` opens a page. It needs
  `playwright` and `playwright install chromium`.

Both run on the laptop, with no GPU: `uv run --no-config --no-project --with "daytona[v0-sdk]" --with playwright ...`"""

import base64
import io
import time

from PIL import Image


class DaytonaDesktop:
    """A Daytona sandbox desktop. With `sandbox` it attaches to that sandbox, else it creates one that stops after
    `auto_stop` idle minutes; `close` deletes a sandbox it created, unless `keep`."""

    def __init__(self, size=(2560, 1440), sandbox: str | None = None, keep: bool = False, auto_stop: int = 30):
        from daytona import Daytona
        from daytona.v0 import CreateSandboxFromSnapshotParams

        self.size, self.keep = tuple(size), keep or sandbox is not None
        client = Daytona()
        if sandbox:
            self.sandbox = client.v0.get(sandbox)
            if self.sandbox.state != "started":
                self.sandbox.start()
        else:
            env = {"VNC_RESOLUTION": f"{self.size[0]}x{self.size[1]}"}
            self.sandbox = client.v0.create(CreateSandboxFromSnapshotParams(env_vars=env, auto_stop_interval=auto_stop))
        self.computer = self.sandbox.computer_use
        self.computer.start()
        for _ in range(30):  # the X server comes up a few seconds after the processes start
            try:
                shot = self.screenshot()
                break
            except Exception:  # noqa: BLE001  (the API answers with an error until the display is up)
                time.sleep(1)
        else:
            raise RuntimeError(f"sandbox {self.sandbox.id}: no screenshot after 30 s")
        if shot.size != self.size:
            raise RuntimeError(f"sandbox {self.sandbox.id} has a {shot.size} screen, not {self.size}; the size is set "
                               "when a sandbox is created")

    @property
    def name(self) -> str:
        return f"daytona:{self.sandbox.id}"

    def run(self, command: str, timeout: int = 600) -> str:
        done = self.sandbox.process.exec(f"export DISPLAY=:0; {command}", timeout=timeout)
        if done.exit_code != 0:
            raise RuntimeError(f"{command!r} exited with {done.exit_code}: {done.result[-2000:]}")
        return done.result

    def put(self, data: bytes, path: str) -> None:
        """Writes `data` to the file `path` in the sandbox."""
        self.sandbox.fs.upload_file(data, path)

    def screenshot(self) -> Image.Image:
        shot = self.computer.screenshot.take_full_screen()
        return Image.open(io.BytesIO(base64.b64decode(shot.screenshot))).convert("RGB")

    def click(self, x: float, y: float) -> None:
        self.computer.mouse.click(round(x), round(y))

    def type(self, text: str) -> None:
        self.computer.keyboard.type(text)

    def press(self, key: str) -> None:
        """A key or a combination such as `enter` or `ctrl+s`."""
        self.computer.keyboard.hotkey(key) if "+" in key else self.computer.keyboard.press(key)

    def close(self) -> None:
        if not self.keep:
            self.sandbox.delete()


class BrowserDesktop:
    """A headless Chromium page with a `size` viewport at one device pixel per CSS pixel."""

    def __init__(self, size=(2560, 1440)):
        from playwright.sync_api import sync_playwright

        self.size = tuple(size)
        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch()
        self.page = self._browser.new_page(viewport={"width": self.size[0], "height": self.size[1]},
                                           device_scale_factor=1)

    name = "browser:chromium"

    def run(self, url: str, timeout: int = 600) -> str:
        self.page.goto(url, wait_until="networkidle", timeout=timeout * 1000)
        return self.page.title()

    def screenshot(self) -> Image.Image:
        return Image.open(io.BytesIO(self.page.screenshot())).convert("RGB")

    def click(self, x: float, y: float) -> None:
        self.page.mouse.click(x, y)

    def type(self, text: str) -> None:
        self.page.keyboard.type(text)

    def press(self, key: str) -> None:
        self.page.keyboard.press("+".join(part.capitalize() if len(part) > 1 else part for part in key.split("+")))

    def close(self) -> None:
        self._browser.close()
        self._playwright.stop()


def open_desktop(backend: str, size, sandbox: str | None = None, keep: bool = False):
    if backend == "daytona":
        return DaytonaDesktop(size, sandbox, keep)
    if backend == "browser":
        return BrowserDesktop(size)
    raise ValueError(f"no desktop backend {backend!r}: daytona or browser")
