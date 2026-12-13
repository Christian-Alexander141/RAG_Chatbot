"""Beispiel-Plugin: Arbeitsverträge lesen — nur für die Gruppe HR. Anleitung: docs/plugins.md

Dieses Plugin zeigt, wie ein Plugin auf eine AD-Gruppe beschränkt wird: `groups = ("HR",)`.
Mit AD-Anmeldung bekommen nur Mitglieder dieser Gruppe das Plugin; ohne AD gilt keine Einschränkung.
Die Verträge liegen als Textdateien im Ordner Vertraege des Workspace.
"""
from Agents.plugins import Plugin


class Arbeitsvertraege(Plugin):
    name = "arbeitsvertraege"
    label = "Arbeitsverträge"
    beispiele = ("Lies die vorhandenen Arbeitsverträge vor",)
    description = (
        "Liest Arbeitsverträge aus dem Ordner Vertraege des Workspace vor. Nutze dieses Plugin, wenn "
        "der Nutzer etwas aus einem Arbeitsvertrag wissen möchte, z. B. Kündigungsfrist, Gehalt "
        "oder Urlaubsanspruch."
    )
    groups = ("HR",)  # nur Mitglieder dieser AD-Gruppe; ohne AD darf jeder

    def run(self, datei: str = "") -> str:
        """Liest Arbeitsverträge aus dem Ordner Vertraege.

        Args:
            datei: Dateiname im Ordner Vertraege, z. B. "schulz.txt" oder "schulz". Leer = alle auflisten.
        """
        ordner = self.workspace_dir("Vertraege")
        dateien = sorted(ordner.glob("*.txt"))
        if not datei:
            return ("Vorhandene Verträge:\n" + "\n".join(f.name for f in dateien)) if dateien \
                else "Im Ordner Vertraege liegen keine Verträge."
        gesucht = datei.removesuffix(".txt").lower()
        treffer = next((f for f in dateien if f.stem.lower() == gesucht), None)
        if treffer is None:
            return f"'{datei}' liegt nicht im Ordner Vertraege. Vorhanden: " \
                + (", ".join(f.name for f in dateien) or "keine Verträge") + "."
        inhalt = treffer.read_text(encoding="utf-8", errors="replace")
        return f"{treffer.name}:\n{inhalt}"
