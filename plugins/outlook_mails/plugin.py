"""Beispiel-Plugin: E-Mails aus Outlook (lokaler Exchange-Server) vorlesen und zusammenfassen.

Anleitung für eigene Plugins: docs/plugins.md, Abschnitt „Beispiel: Outlook-Mails“.

Der Zugang zum Exchange-Server liegt in der Datei zugang.json IM PLUGIN-ORDNER (Vorlage:
zugang.beispiel.json). Solange sie fehlt, wird das Plugin nicht angeboten. Das Postfach richtet
sich nach dem angemeldeten Nutzer: Mit AD-Anmeldung dessen E-Mail-Adresse aus dem AD, sonst
Name@E-Mail-Domain aus der Zugang, ohne Anmeldung der Eintrag standard_postfach.

Das Plugin liest die neuesten E-Mails vor; die Zusammenfassung schreibt der Chatbot (Agent).
"""
import html
import json
import re

from Agents.plugins import Plugin

ZUGANG_DATEI = "zugang.json"
MAX_ANZAHL = 25          # Obergrenze, damit der Text für das Sprachmodell klein bleibt
ZEICHEN_PRO_MAIL = 1200  # längere E-Mails werden gekürzt
SUCH_KANDIDATEN = 100    # bei einem Suchbegriff: so viele neue Mails durchsuchen


def _angemeldeter_nutzer() -> tuple[str, str]:
    """(Name, E-Mail-Adresse) des angemeldeten Nutzers, oder ("", "") ohne Oberfläche (z. B. CLI-Test).

    In der Oberfläche läuft das Plugin im Kontext der Chat-Sitzung; ohne Sitzung (Kommandozeile,
    API ohne Anmeldung) steht kein Nutzer fest, und es gilt das Standard-Postfach der Zugang.
    """
    try:
        from chainlit import user_session

        user = user_session.get("user")
        if user is None:
            return "", ""
        email = (user.metadata or {}).get("email", "")  # AD-Anmeldung: Adresse aus dem AD
        return (user.identifier or "").strip(), str(email).strip()
    except Exception:  # keine Chainlit-Sitzung (ChainlitContextException und Konsorten)
        return "", ""


def _kurzer_name(name: str) -> str:
    """Nur der Konto-Name: „FIRMA\\mueller“ und „mueller@firma.de“ werden zu „mueller“."""
    name = name.strip()
    if "@" in name:
        name = name.split("@")[0]
    if "\\" in name:
        name = name.rsplit("\\", 1)[1]
    return name.strip()


def _postfach(zugang: dict, name: str, email: str) -> str:
    """Postfach-Adresse des Nutzers: E-Mail aus dem AD, sonst Name@E-Mail-Domain, sonst Standard."""
    if email:
        return email
    kurz = _kurzer_name(name)
    if kurz and zugang.get("email_domaine"):
        return f"{kurz}@{zugang['email_domaine']}"
    standard = zugang.get("standard_postfach", "").strip()
    if standard:
        return standard
    raise ValueError(
        "Kein Postfach bestimmt: Ohne Anmeldung braucht zugang.json einen Eintrag 'standard_postfach', "
        "und für angemeldete Nutzer einen Eintrag 'email_domaine' (Name@Domain), "
        "wenn das AD keine E-Mail-Adresse liefert."
    )


def _lese_zugang(datei) -> dict:
    """Liest zugang.json und prüft die Pflichtfelder. Fehlermeldung nennt das fehlende Feld."""
    try:
        zugang = json.loads(datei.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{ZUGANG_DATEI} ist kein gültiges JSON: {exc}") from exc
    if not isinstance(zugang, dict):
        raise ValueError(f"{ZUGANG_DATEI} muss ein JSON-Objekt mit Feldern sein, keine Liste.")
    for feld in ("server", "benutzer", "passwort"):
        wert = zugang.get(feld, "").strip() if isinstance(zugang.get(feld), str) else ""
        if not wert:
            raise ValueError(f"{ZUGANG_DATEI}: Feld '{feld}' fehlt oder ist leer.")
    if not str(zugang["server"]).startswith(("http://", "https://")):
        raise ValueError(f"{ZUGANG_DATEI}: 'server' muss die EWS-Adresse sein, "
                         "z. B. https://exchange.firma.local/EWS/Exchange.asmx")
    return zugang


def _abholen(zugang: dict, postfach: str, anzahl: int, ungelesen: bool) -> list[dict]:
    """Holt die neuesten E-Mails des Postfachs über den Exchange-Server (EWS).

    Rückgabe: Liste von {absender, betreff, zeit, text}, neueste zuerst.
    """
    try:
        from exchangelib import DELEGATE, IMPERSONATION, Configuration, Credentials, NTLM
        from exchangelib.errors import EWSError, TransportError, UnauthorizedError
    except ModuleNotFoundError as exc:
        raise ValueError("Das Paket exchangelib fehlt. Installation: .venv/bin/pip install exchangelib "
                          "(Windows: .venv\\Scripts\\pip install exchangelib)") from exc

    auth = NTLM
    if str(zugang.get("auth_type", "ntlm")).lower() == "basic":
        from exchangelib import BASIC

        auth = BASIC
    konfiguration = Configuration(
        service_endpoint=zugang["server"],
        credentials=Credentials(username=zugang["benutzer"], password=zugang["passwort"]),
        auth_type=auth,
    )
    zugriff = IMPERSONATION if str(zugang.get("zugriff", "impersonation")).lower() == "impersonation" else DELEGATE
    try:
        from exchangelib import Account

        konto = Account(primary_smtp_address=postfach, config=konfiguration,
                        access_type=zugriff, autodiscover=False)
        ordner = konto.inbox
        suche = ordner.filter(is_read=False) if ungelesen else ordner.all()
        meldungen = list(suche.order_by("-datetime_received")[:anzahl])
    except UnauthorizedError as exc:
        raise ValueError(f"Der Exchange-Server hat die Anmeldung abgelehnt ({str(exc)[:300]}). "
                         f"Benutzer und Passwort in {ZUGANG_DATEI} prüfen.") from exc
    except TransportError as exc:
        raise ValueError(f"Der Exchange-Server ist nicht erreichbar ({str(exc)[:300]}). "
                         f"'server' in {ZUGANG_DATEI} und die Netzwerkverbindung prüfen.") from exc
    except EWSError as exc:
        raise ValueError(f"Der Exchange-Server hat den Zugriff abgelehnt ({str(exc)[:300]}). Für das Konto aus "
                         f"{ZUGANG_DATEI} die Rechte auf das Postfach {postfach} prüfen "
                         "(Impersonation oder Vollzugriff).") from exc

    mails = []
    for meldung in meldungen:
        absender = meldung.sender
        mails.append({
            "absender": f"{absender.name} <{absender.email_address}>" if absender else "(unbekannter Absender)",
            "betreff": str(meldung.subject or "(kein Betreff)"),
            "zeit": f"{meldung.datetime_received:%d.%m.%Y %H:%M}" if meldung.datetime_received else "(unbekannt)",
            "text": _nur_text(meldung.text_body or meldung.body or ""),
        })
    return mails


def _nur_text(inhalt: str) -> str:
    """Entfernt HTML-Anteile und überflüssige Leerzeichen — Mails liegen oft nur als HTML vor."""
    ohne_tags = re.sub(r"<(style|script)[^>]*>.*?</\1>", " ", str(inhalt), flags=re.DOTALL | re.IGNORECASE)
    ohne_tags = re.sub(r"<[^>]+>", " ", ohne_tags)
    leer = re.sub(r"[ \t\r\f\v]+", " ", html.unescape(ohne_tags))
    return re.sub(r"\n\s*\n+", "\n\n", leer.replace(" \n", "\n")).strip()


def _gefiltert(mails: list[dict], suchbegriff: str, anzahl: int) -> list[dict]:
    """Behält nur Mails, die den Suchbegriff enthalten (Betreff, Absender oder Text)."""
    begriff = suchbegriff.strip().casefold()
    if not begriff:
        return mails[:anzahl]
    treffer = [
        mail for mail in mails
        if begriff in mail["betreff"].casefold() or begriff in mail["absender"].casefold()
        or begriff in mail["text"].casefold()
    ]
    return treffer[:anzahl]


def _als_text(mails: list[dict]) -> str:
    """Formatiert die Mails für das Sprachmodell, das daraus die Zusammenfassung schreibt."""
    if not mails:
        return "Keine passenden E-Mails im Posteingang gefunden."
    blocks = []
    for nummer, mail in enumerate(mails, start=1):
        text = mail["text"][:ZEICHEN_PRO_MAIL]
        gekuerzt = " …" if len(mail["text"]) > ZEICHEN_PRO_MAIL else ""
        blocks.append(
            f"E-Mail {nummer} von {len(mails)}\n"
            f"Absender: {mail['absender']}\n"
            f"Betreff: {mail['betreff']}\n"
            f"Empfangen: {mail['zeit']}\n"
            f"Text{gekuerzt}: {text}"
        )
    return "\n\n".join(blocks)


class OutlookMails(Plugin):
    name = "outlook_mails"
    label = "Outlook-Mails"
    beispiele = ("Fasse meine neuesten Mails zusammen",)
    description = (
        "Liest die neuesten E-Mails aus dem Outlook-Postfach des angemeldeten Nutzers vor "
        "(Posteingang, Exchange-Server). Nutze dieses Plugin, wenn der Nutzer seine E-Mails "
        'sehen, prüfen oder zusammenfassen lassen möchte, z. B. "Fasse meine letzten 10 Mails '
        'zusammen", "Habe ich ungelesene Mails?" oder "Was steht in den Mails zum Thema Angebot?". '
        "Nach dem Aufruf: Fasse die E-Mails kurz und übersichtlich zusammen (Absender, Betreff, "
        "Kernaussage), und sag offen, wenn das Postfach leer ist."
    )
    required_files = [ZUGANG_DATEI]  # erst anbieten, wenn der Zugang im Plugin-Ordner hinterlegt ist

    def setup(self) -> None:
        self.zugang = _lese_zugang(self.file(ZUGANG_DATEI))

    def run(self, anzahl: int = 10, ungelesen: bool = False, suchbegriff: str = "") -> str:
        """Liest die neuesten E-Mails des angemeldeten Nutzers aus Outlook vor.

        Args:
            anzahl: Wie viele E-Mails gelesen werden (1 bis 25), neueste zuerst.
            ungelesen: Nur ungelesene E-Mails vorlesen.
            suchbegriff: Nur E-Mails, die diesen Text in Betreff, Absender oder Inhalt enthalten.
        """
        name, email = _angemeldeter_nutzer()
        postfach = _postfach(self.zugang, name, email)
        anzahl = max(1, min(int(anzahl or 10), MAX_ANZAHL))
        holen = max(anzahl, SUCH_KANDIDATEN) if suchbegriff.strip() else anzahl
        mails = _abholen(self.zugang, postfach, holen, bool(ungelesen))
        mails = _gefiltert(mails, suchbegriff, anzahl)
        kopf = (f"Die {len(mails)} neuesten E-Mails aus dem Posteingang von {postfach}"
                + (" (ungelesen)" if ungelesen else "")
                + (f", Suchbegriff „{suchbegriff.strip()}“" if suchbegriff.strip() else "")
                + ". Fasse sie zusammen:\n\n")
        return kopf + _als_text(mails)
