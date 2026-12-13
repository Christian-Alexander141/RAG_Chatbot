"""Beispiel-Plugin: Vertriebs-Leads in einer Tabelle verwalten. Anleitung für eigene Plugins: docs/plugins.md

Alle Leads liegen in der CSV-Datei Vertrieb/leads.csv im Workspace. Das Plugin kann Leads anlegen,
auflisten und abschließen (gewonnen oder verloren). So entsteht eine einfache Vertriebsautomatisierung,
die ohne externe Programme auskommt.
"""
import csv
from datetime import date

from Agents.plugins import Plugin

FELDER = ["id", "datum", "firma", "kontakt", "email", "quelle", "notiz", "status"]


class VertriebLeads(Plugin):
    name = "vertrieb_leads"
    label = "Vertriebs-Leads"
    beispiele = ("Lege einen Lead für die Firma Müller an",)
    description = (
        "Verwaltet die Leads des Vertriebs in der Datei Vertrieb/leads.csv. Aktionen: "
        '"anlegen" (neuer Lead mit Firma, Kontakt, E-Mail-Adresse, Quelle und Notiz), '
        '"auflisten" (alle Leads mit Status) und '
        '"abschliessen" (Lead mit seiner Nummer als gewonnen oder verloren markieren). '
        "Nutze dieses Plugin für alles rund um Interessenten und Verkaufschancen."
    )

    def run(self, aktion: str, firma: str = "", kontakt: str = "", email: str = "",
            quelle: str = "", notiz: str = "", nummer: int = 0, ergebnis: str = "") -> str:
        """Erfasst, listet oder schließt Leads ab.

        Args:
            aktion: "anlegen", "auflisten" oder "abschliessen".
            firma: Firmenname (bei anlegen nötig).
            kontakt: Ansprechperson bei der Firma.
            email: E-Mail-Adresse des Kontakts.
            quelle: Woher der Lead kommt, z. B. "Messe" oder "Webseite".
            notiz: Kurze Notiz zum Lead.
            nummer: Laufende Nummer des Leads (bei abschliessen nötig).
            ergebnis: "gewonnen" oder "verloren" (bei abschliessen nötig).
        """
        datei = self.workspace_dir("Vertrieb") / "leads.csv"
        if aktion == "anlegen":
            if not firma:
                return "Bitte einen Firmennamen angeben."
            reihen = self._lesen(datei)
            nummer = len(reihen) + 1
            reihen.append({
                "id": str(nummer), "datum": date.today().isoformat(), "firma": firma,
                "kontakt": kontakt, "email": email, "quelle": quelle, "notiz": notiz, "status": "offen",
            })
            self._schreiben(datei, reihen)
            return f"Lead {nummer} für {firma} angelegt (offen). Quelle: {quelle or 'unbekannt'}."
        if aktion == "auflisten":
            reihen = self._lesen(datei)
            if not reihen:
                return "Noch keine Leads erfasst."
            return "\n".join(
                f"{r['id']}. {r['firma']} ({r['status']})" + (f" – Kontakt: {r['kontakt']}" if r["kontakt"] else "")
                for r in reihen
            )
        if aktion == "abschliessen":
            if not nummer:
                return "Bitte die Nummer des Leads angeben."
            if ergebnis not in ("gewonnen", "verloren"):
                return 'Ergebnis muss "gewonnen" oder "verloren" sein.'
            reihen = self._lesen(datei)
            reihe = next((r for r in reihen if r["id"] == str(nummer)), None)
            if reihe is None:
                return f"Lead {nummer} existiert nicht."
            reihe["status"] = ergebnis
            self._schreiben(datei, reihen)
            return f"Lead {nummer} ({reihe['firma']}) als {ergebnis} abgeschlossen."
        return 'Unbekannte Aktion. Erlaubt sind "anlegen", "auflisten" oder "abschliessen".'

    @staticmethod
    def _lesen(datei) -> list[dict]:
        if not datei.exists():
            return []
        with datei.open(encoding="utf-8", newline="") as f:
            return [dict(r) for r in csv.DictReader(f, fieldnames=FELDER)]

    @staticmethod
    def _schreiben(datei, reihen: list[dict]) -> None:
        with datei.open("w", encoding="utf-8", newline="") as f:
            schreiber = csv.DictWriter(f, fieldnames=FELDER)
            schreiber.writeheader()
            schreiber.writerows(reihen)
