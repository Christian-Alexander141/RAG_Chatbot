"""Wissensquellen-Seitenleiste (Dokumente hochladen): geöffnet, wenn der Nutzer es will.

Benutzt von der Chainlit-Oberfläche (Buch-Symbol neben dem Eingabefeld ruft den API-Endpunkt
/documents/panel auf) — nicht mehr automatisch bei jedem neuen Chat. Muss innerhalb einer
Chainlit-Sitzung laufen: in der Oberfläche selbst oder mit init_ws_context vorbereitet.
"""
from __future__ import annotations

from chainlit import CustomElement, user_session
from chainlit.sidebar import ElementSidebar

from rag_chatpipline import ad_auth


def admin_rights() -> bool:
    """Darf dieser Nutzer Dokumente löschen oder ersetzen? Mit AD nur Admins, ohne AD jeder."""
    return ad_auth.admin_rights(user_session.get("admin"))


async def open_panel() -> None:
    """Zeigt die Dokumente der Wissensbasis in der rechten Seitenleiste und öffnet sie."""
    await ElementSidebar.set_title("Wissensquellen")
    # Nur eine Anzeige: Die API prüft selbst, wer löschen darf (props.canDelete).
    await ElementSidebar.set_elements([CustomElement(name="DocumentsPanel", props={"canDelete": admin_rights()})])
