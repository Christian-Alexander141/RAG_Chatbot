import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
VENV = ROOT / ".venv"


def use_project_venv() -> None:
    """Startet main.py mit dem Python aus .venv neu, falls es mit einem anderen Python aufgerufen wurde."""
    python = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists() or Path(sys.prefix).resolve() == VENV.resolve():
        return
    args = [str(python), str(Path(__file__).resolve()), *sys.argv[1:]]
    if os.name == "nt":
        # os.execv ersetzt unter Windows den Prozess nicht sauber.
        import subprocess

        sys.exit(subprocess.call(args))
    os.execv(args[0], args)


use_project_venv()

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_chatpipline.ad_auth import ADError  # noqa: E402

try:
    from rag_chatpipline.api_server import app as rag_app
    from Agents.chat_agent import chat
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Paket fehlt: {exc.name}. Bitte zuerst die Projekt-Umgebung einrichten: "
        "./install.sh (Windows: install.bat)"
    ) from exc
except ADError as exc:  # AD_ENABLED=true, aber AD_SERVER, AD_DOMAIN oder ldap3 fehlen
    raise SystemExit(f"AD-Anmeldung: {exc}") from exc


def run_backend(host: str = "0.0.0.0", port: int = 8000) -> None:
    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "uvicorn ist nicht in der aktiven Python-Umgebung installiert. "
            "Bitte die Projekt-Umgebung einrichten und aktivieren: "
            "./install.sh && source .venv/bin/activate"
        ) from exc

    print(f"Backend und Web-Oberfläche: http://localhost:{port}")
    uvicorn.run("main:rag_app", host=host, port=port, reload=False)


def run_frontend() -> None:
    import subprocess
    import shutil

    frontend_dir = ROOT / "app" / "ai-chatbot"
    npm_cmd = shutil.which("npm")
    if not npm_cmd:
        raise SystemExit(
            "npm konnte nicht gefunden werden. Bitte installiere Node.js/npm oder verwende einen Node-Paketmanager."
        )

    if not (frontend_dir / "package.json").exists():
        raise SystemExit(
            f"Kein Frontend in {frontend_dir} (Submodul nicht ausgecheckt?). "
            "Die integrierte Web-Oberfläche startet mit: python main.py --mode backend"
        )

    process = subprocess.Popen(
        [npm_cmd, "run", "dev"],
        cwd=str(frontend_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    ready_url = None
    try:
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            if "Local:" in line or "http://localhost" in line:
                ready_url = line.strip().split()[-1]
                print(f"Frontend gestartet: {ready_url}")
    finally:
        process.terminate()
        process.wait(timeout=5)


def run_all(host: str = "0.0.0.0", port: int = 8000) -> None:
    import threading
    import subprocess

    frontend_dir = ROOT / "app" / "ai-chatbot"
    npm_cmd = shutil.which("npm")
    if not npm_cmd:
        raise SystemExit(
            "npm konnte nicht gefunden werden. Bitte installiere Node.js/npm oder verwende einen Node-Paketmanager."
        )

    if not (frontend_dir / "package.json").exists():
        raise SystemExit(
            f"Kein Frontend in {frontend_dir} (Submodul nicht ausgecheckt?). "
            "Die integrierte Web-Oberfläche startet mit: python main.py --mode backend"
        )

    frontend_proc = subprocess.Popen(
        [npm_cmd, "run", "dev"],
        cwd=str(frontend_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def backend_thread() -> None:
        try:
            run_backend(host=host, port=port)
        finally:
            if frontend_proc.poll() is None:
                frontend_proc.terminate()

    thread = threading.Thread(target=backend_thread, daemon=True)
    thread.start()

    try:
        assert frontend_proc.stdout is not None
        for line in frontend_proc.stdout:
            print(line, end="")
    finally:
        if frontend_proc.poll() is None:
            frontend_proc.terminate()
            frontend_proc.wait(timeout=5)


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="Zentraler Einstiegspunkt für die RAG-Chatbot-App")
    parser.add_argument("--mode", choices=["backend", "frontend", "all", "chat", "networks", "plugins", "eval", "transcribe", "ad"], default="backend")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--message", default="Hallo")
    parser.add_argument("--chat-id", default=None)
    parser.add_argument("--network", default=None, help="mit --mode networks: dieses eigene Netz direkt aufrufen")
    parser.add_argument("--plugin", default=None, help="mit --mode plugins: dieses Plugin direkt aufrufen")
    parser.add_argument("--args", default="{}", help='mit --network/--plugin/--eval: Argumente als JSON, z. B. \'{"bild": "Uploads/7.png"}\'')
    parser.add_argument("--file", default=None, help="mit --mode transcribe: Audiodatei, die in Text umgewandelt wird")
    parser.add_argument("--user", default=None, help="mit --mode ad: Benutzername für die Probe-Anmeldung am AD")
    args = parser.parse_args()

    if args.mode == "ad":
        from rag_chatpipline import ad_auth

        raise SystemExit(ad_auth.cli(args.user))

    if args.mode == "transcribe":
        from Agents import speech

        if not args.file:
            parser.error("--mode transcribe braucht --file AUDIODATEI")
        print(speech.transcribe_file(Path(args.file)) or "(keine Sprache erkannt)")
        return

    if args.mode == "networks":
        from Agents import neural_networks

        raise SystemExit(neural_networks.cli(args.network, args.args))

    if args.mode == "plugins":
        from Agents import plugins

        raise SystemExit(plugins.cli(args.plugin, args.args))

    if args.mode == "eval":
        from Agents import evaluate

        raise SystemExit(evaluate.cli(args.args))

    if args.mode == "backend":
        run_backend(host=args.host, port=args.port)
        return

    if args.mode == "frontend":
        run_frontend()
        return

    if args.mode == "all":
        print("Starte Backend und Frontend. Backend: http://127.0.0.1:8000, Frontend: http://localhost:3000")
        run_all(host=args.host, port=args.port)
        return

    result = chat(args.message, args.chat_id)
    print(f"Chat-ID: {result['chat_id']}")
    print(result["text"])


if __name__ == "__main__":
    run_cli()
