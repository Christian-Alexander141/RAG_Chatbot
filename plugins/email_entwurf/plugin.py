"""Beispiel-Plugin: E-Mail-Entwürfe im Workspace ablegen. Anleitung für eigene Plugins: docs/plugins.md

Das Plugin speichert eine E-Mail als .eml-Datei im Ordner Emails des Workspace. Gesendet wird nichts —
der Entwurf kann später von Hand oder über ein eigenes Versand-Plugin (z. B. mit smtplib) weiterverarbeitet
werden.
"""
from datetime import datetime
from email.message import EmailMessage
from email.utils import formatdate

from Agents.plugins import Plugin


class EmailEntwurf(Plugin):
    name = "email_entwurf"
    label = "E-Mail-Entwurf"
    beispiele = ("Entwirf eine E-Mail mit dem Betreff Angebot",)
    description = (
        "Legt eine E-Mail als Entwurf (.eml-Datei) im Ordner Emails des Workspace ab. Nutze dieses Plugin, "
        "wenn der Nutzer eine E-Mail schreiben, entwerfen oder vorbereiten möchte. Gesendet wird nichts."
    )

    def run(self, empfaenger: str, betreff: str, inhalt: str) -> str:
        """Legt einen E-Mail-Entwurf an.

        Args:
            empfaenger: E-Mail-Adresse des Empfängers, z. B. "kunde@firma.de". Mehrere mit Komma.
            betreff: Betreffzeile der E-Mail.
            inhalt: Der Text der E-Mail.
        """
        nachricht = EmailMessage()
        nachricht["From"] = "entwuerfe@intern"  # Absender bekommt der Mailserver beim echten Versand
        nachricht["To"] = empfaenger
        nachricht["Subject"] = betreff
        nachricht["Date"] = formatdate(localtime=True)
        nachricht.set_content(inhalt)

        ordner = self.workspace_dir("Emails")
        datei = ordner / f"entwurf_{datetime.now():%Y-%m-%d_%H-%M-%S}.eml"
        datei.write_bytes(nachricht.as_bytes())
        return f"E-Mail-Entwurf gespeichert: Emails/{datei.name} (An: {empfaenger}, Betreff: {betreff})"
