// Plugin-Menü der Chat-Oberfläche: Puzzle-Symbol neben dem Zahnrad, kleines Menü (öffnet nach oben) mit
// den verfügbaren Plugins und ein Formular, das die Chatfläche vollständig verdeckt — die Seitenleisten
// bleiben sichtbar. Erst "OK" (senden) oder "Abbrechen" gibt den Chat wieder frei.
//
// Woher die Liste kommt: GET /plugins (api_server.py) liefert die Plugins, die dieser Nutzer nutzen
// darf — abgeschaltete und gruppenbeschränkte (Plugin.groups) fehlen. Das Formular zeigt die Argumente
// des Plugins; "Senden" setzt die Werte als Nachricht in das Eingabefeld und schickt sie ab. Der Agent
// ruft das Plugin dann wie immer auf, die Antwort erscheint im Chat.
(function () {
  const BUTTON_ID = "plugins-menu-button";
  const DOCS_BUTTON_ID = "documents-panel-button";
  const MENU_ID = "plugins-menu";
  const OVERLAY_ID = "plugins-overlay";
  // Lucide "puzzle", 24x24, gleiche Strichstärke wie das Zahnrad (Lucide "settings") im Composer
  const PUZZLE =
    '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" ' +
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="!size-6" ' +
    'aria-hidden="true">' +
    '<path d="M15.39 4.39a1 1 0 0 0 1.68-.474a2.5 2.5 0 1 1 3.014 3.015a1 1 0 0 0-.474 1.68l1.683 1.682' +
    "a2.414 2.414 0 0 1 0 3.414L19.61 15.39a1 1 0 0 1-1.68-.474a2.5 2.5 0 1 0-3.014 3.015" +
    "a1 1 0 0 1 .474 1.68l-1.683 1.682a2.414 2.414 0 0 1-3.414 0L8.61 19.61a1 1 0 0 0-1.68.474" +
    "a2.5 2.5 0 1 1-3.014-3.015a1 1 0 0 0 .474-1.68l-1.683-1.682a2.414 2.414 0 0 1 0-3.414L4.39 8.61" +
    "a1 1 0 0 1 1.68.474a2.5 2.5 0 1 0 3.014-3.015a1 1 0 0 1-.474-1.68l1.683-1.682a2.414 2.414 0 0 1 3.414 0z\"/>" +
    "</svg>";
  // Lucide "book-open", 24x24 — Symbol für die Wissensquellen (Dokumente hochladen)
  const BOOK =
    '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" ' +
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" class="!size-6" ' +
    'aria-hidden="true">' +
    '<path d="M12 7v14m-9-3a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4a4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13' +
    'a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3a3 3 0 0 0-3-3z"/>' +
    "</svg>";

  let pluginsCache = null; // {name, label, description, arguments}[]

  function injectStyles() {
    if (document.getElementById("plugins-menu-styles")) return;
    const style = document.createElement("style");
    style.id = "plugins-menu-styles";
    // Chainlit definiert die Themenfarben als HLS-Rohwerte (z. B. --background: 0 0% 100%), gelesen
    // werden sie als hsl(var(--…)). Ohne das wären die Angaben ungültig und alles durchsichtig.
    style.textContent = [
      "#" + MENU_ID + "{position:fixed;z-index:60;min-width:15rem;max-width:22rem;max-height:60vh;overflow-y:auto;",
      "background:hsl(var(--background,0 0% 100%));color:hsl(var(--foreground,220 13% 18%));",
      "border:1px solid hsl(var(--border,220 13% 91%));",
      "border-radius:0.5rem;box-shadow:0 8px 24px rgba(0,0,0,0.18);padding:0.25rem;font-size:0.875rem}",
      "#" + MENU_ID + " .plugins-menu-heading{padding:0.5rem 0.75rem 0.25rem;font-weight:600;",
      "color:hsl(var(--muted-foreground,220 9% 46%))}",
      "#" + MENU_ID + " .plugins-menu-item{display:block;width:100%;text-align:left;padding:0.5rem 0.75rem;",
      "border-radius:0.375rem;cursor:pointer;background:transparent;color:inherit}",
      "#" + MENU_ID + " .plugins-menu-item:hover{background:hsl(var(--accent,210 40% 96%))}",
      "#" + MENU_ID + " .plugins-menu-item b{display:block}",
      "#" + MENU_ID + " .plugins-menu-item span{display:block;color:hsl(var(--muted-foreground,220 9% 46%));",
      "font-size:0.75rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:0.125rem}",
      "#" + MENU_ID + " .plugins-menu-empty{padding:0.5rem 0.75rem;color:hsl(var(--muted-foreground,220 9% 46%))}",
      "#" + OVERLAY_ID + "{position:fixed;top:0;bottom:0;z-index:70;display:flex;align-items:center;",
      "justify-content:center;background:hsl(var(--background,0 0% 100%));padding:1rem}",
      "#" + OVERLAY_ID + " .plugins-dialog{background:hsl(var(--card,0 0% 100%));color:hsl(var(--foreground,220 13% 18%));",
      "border:1px solid hsl(var(--border,220 13% 91%));border-radius:0.75rem;box-shadow:0 16px 48px rgba(0,0,0,0.3);",
      "width:100%;max-width:28rem;max-height:100%;overflow-y:auto;padding:1.25rem}",
      "#" + OVERLAY_ID + " h2{margin:0;font-size:1.125rem;font-weight:600}",
      "#" + OVERLAY_ID + " .plugins-dialog-desc{margin:0.25rem 0 1rem;color:hsl(var(--muted-foreground,220 9% 46%));font-size:0.8rem}",
      "#" + OVERLAY_ID + " label{display:block;margin:0.75rem 0 0.25rem;font-size:0.8rem;font-weight:500}",
      "#" + OVERLAY_ID + " label .plugins-req{color:hsl(var(--destructive,0 63% 31%))}",
      "#" + OVERLAY_ID + " .plugins-help{color:hsl(var(--muted-foreground,220 9% 46%));font-size:0.7rem;margin-top:0.15rem}",
      "#" + OVERLAY_ID + " input[type=text],#" + OVERLAY_ID + " input[type=number],#" + OVERLAY_ID + " textarea{",
      "width:100%;box-sizing:border-box;padding:0.5rem 0.75rem;border:1px solid hsl(var(--border,220 13% 91%));",
      "border-radius:0.5rem;background:hsl(var(--muted,210 40% 96%));color:inherit;font:inherit}",
      "#" + OVERLAY_ID + " textarea{min-height:4.5rem;resize:vertical}",
      "#" + OVERLAY_ID + " .plugins-check{display:flex;align-items:center;gap:0.5rem;margin:0.75rem 0 0}",
      "#" + OVERLAY_ID + " .plugins-check label{margin:0}",
      "#" + OVERLAY_ID + " .plugins-buttons{display:flex;align-items:center;gap:0.5rem;margin-top:1.25rem}",
      "#" + OVERLAY_ID + " .plugins-hint{margin-right:auto;color:hsl(var(--muted-foreground,220 9% 46%));font-size:0.7rem}",
      "#" + OVERLAY_ID + " button.plugins-cancel{padding:0.5rem 0.9rem;border-radius:0.5rem;cursor:pointer;",
      "border:1px solid hsl(var(--border,220 13% 91%));background:hsl(var(--muted,210 40% 96%));color:inherit;font:inherit}",
      "#" + OVERLAY_ID + " button.plugins-send{padding:0.5rem 0.9rem;border-radius:0.5rem;cursor:pointer;",
      "border:none;background:hsl(var(--primary,340 92% 52%));color:hsl(var(--primary-foreground,0 0% 100%));font:inherit}",
    ].join("");
    document.head.appendChild(style);
  }

  function gearButton() {
    // Chainlit zeigt das Zahnrad je Einstellung neben dem Eingabefeld oder im Kopfbereich.
    return document.getElementById("chat-settings-open-modal")
      || document.getElementById("chat-settings-header-button");
  }

  function addButton() {
    if (document.getElementById(BUTTON_ID)) return;
    const gear = gearButton();
    // Ohne Zahnrad: in die Knopfgruppe neben dem Eingabefeld (wie Sprachaufnahme und Hochladen).
    const host = gear ? gear.parentNode : document.querySelector("#message-composer .flex.items-center");
    if (!host) return;
    const button = gear ? gear.cloneNode(false) : document.createElement("button");
    button.id = BUTTON_ID;
    button.type = "button";
    button.disabled = false; // ein Klon übernähme sonst den Zustand des Zahnrads (z. B. gesperrt während einer Antwort)
    button.innerHTML = PUZZLE;
    button.setAttribute("aria-label", "Plugins (Automatisierungen)");
    button.title = "Plugins (Automatisierungen)";
    button.addEventListener("click", toggleMenu);
    if (gear) gear.after(button); // direkt neben dem Zahnrad, gleiche Größe
    else host.appendChild(button);
  }

  function addDocumentsButton() {
    if (document.getElementById(DOCS_BUTTON_ID)) return;
    const anchor = document.getElementById(BUTTON_ID) || gearButton();
    if (!anchor) return;
    const button = anchor.cloneNode(false);
    button.id = DOCS_BUTTON_ID;
    button.type = "button";
    button.disabled = false;
    button.innerHTML = BOOK;
    button.setAttribute("aria-label", "Wissensquellen (Dokumente hochladen)");
    button.title = "Wissensquellen (Dokumente hochladen)";
    button.addEventListener("click", openDocumentsPanel);
    anchor.after(button); // direkt neben dem Plugin-Symbol, gleiche Größe
  }

  async function openDocumentsPanel() {
    // POST /documents/panel öffnet die Seitenleiste über die laufende Chat-Sitzung (Cookie von Chainlit).
    const button = document.getElementById(DOCS_BUTTON_ID);
    if (button) button.disabled = true;
    try {
      const response = await fetch("/documents/panel", { method: "POST", credentials: "same-origin" });
      if (!response.ok) {
        const detail = (await response.json().catch(() => ({}))).detail;
        alert(detail || "Die Wissensquellen lassen sich gerade nicht öffnen.");
      }
    } catch (error) {
      alert("Die Wissensquellen lassen sich gerade nicht öffnen.");
    } finally {
      if (button) button.disabled = false;
    }
  }

  function closeMenu() {
    const menu = document.getElementById(MENU_ID);
    if (menu) menu.remove();
  }

  async function toggleMenu() {
    if (document.getElementById(MENU_ID)) {
      closeMenu();
      return;
    }
    const button = document.getElementById(BUTTON_ID);
    if (!button) return;
    injectStyles();
    const menu = document.createElement("div");
    menu.id = MENU_ID;
    menu.setAttribute("role", "menu");
    const rect = button.getBoundingClientRect();
    menu.style.left = Math.max(8, Math.min(rect.left, window.innerWidth - 360)) + "px";
    // Der Knopf sitzt unten am Eingabefeld: Das Menü öffnet nach oben, nicht aus dem Bildschirm heraus.
    menu.style.bottom = (window.innerHeight - rect.top + 6) + "px";
    menu.style.maxHeight = Math.max(180, rect.top - 16) + "px";
    const heading = document.createElement("div");
    heading.className = "plugins-menu-heading";
    heading.textContent = "Automatisierungen";
    menu.appendChild(heading);
    const empty = document.createElement("div");
    empty.className = "plugins-menu-empty";
    empty.textContent = "Lade Plugins …";
    menu.appendChild(empty);
    document.body.appendChild(menu);

    let plugins = pluginsCache;
    try {
      const response = await fetch("/plugins", { credentials: "same-origin" });
      if (!response.ok) throw new Error("HTTP " + response.status);
      plugins = await response.json();
      pluginsCache = plugins;
    } catch (error) {
      empty.textContent = "Plugins konnten nicht geladen werden.";
      return;
    }
    if (!document.getElementById(MENU_ID)) return; // inzwischen geschlossen
    empty.remove();
    if (!plugins.length) {
      const none = document.createElement("div");
      none.className = "plugins-menu-empty";
      none.textContent = "Keine Plugins verfügbar.";
      menu.appendChild(none);
      return;
    }
    plugins.forEach(function (plugin) {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "plugins-menu-item";
      item.setAttribute("role", "menuitem");
      const label = document.createElement("b");
      label.textContent = plugin.label || plugin.name;
      const desc = document.createElement("span");
      desc.textContent = plugin.description.split("\n")[0];
      item.appendChild(label);
      item.appendChild(desc);
      item.addEventListener("click", function () {
        closeMenu();
        openForm(plugin);
      });
      menu.appendChild(item);
    });
    const firstItem = menu.querySelector(".plugins-menu-item");
    if (firstItem) firstItem.focus(); // Menü ist auch mit der Tastatur bedienbar
  }

  function argumentField(arg) {
    const wrapper = document.createElement("div");
    const title = arg.title || arg.name; // lesbarer Name aus der Signatur, z. B. "Empfaenger"
    const label = document.createElement("label");
    label.setAttribute("for", "plugins-arg-" + arg.name);
    const name = document.createElement("span");
    name.textContent = title;
    label.appendChild(name);
    if (arg.required) {
      const required = document.createElement("span");
      required.className = "plugins-req";
      required.textContent = " *";
      label.appendChild(required);
    }
    let input;
    if (arg.type === "boolean") {
      const check = document.createElement("div");
      check.className = "plugins-check";
      input = document.createElement("input");
      input.type = "checkbox";
      input.checked = Boolean(arg.default);
      input.id = "plugins-arg-" + arg.name;
      const checkLabel = document.createElement("label");
      checkLabel.setAttribute("for", input.id);
      checkLabel.textContent = title + (arg.required ? " *" : "");
      check.appendChild(input);
      check.appendChild(checkLabel);
      wrapper.appendChild(check);
      if (arg.description) wrapper.appendChild(help(arg.description));
      return wrapper;
    }
    label.appendChild(document.createElement("br"));
    if (arg.type === "integer" || arg.type === "number") {
      input = document.createElement("input");
      input.type = "number";
      input.step = arg.type === "integer" ? "1" : "any";
      input.value = arg.default === null || arg.default === undefined ? "" : String(arg.default);
    } else {
      input = document.createElement("textarea");
      input.value = arg.default === null || arg.default === undefined ? "" : String(arg.default);
    }
    input.id = "plugins-arg-" + arg.name;
    input.required = Boolean(arg.required);
    input.dataset.argument = arg.name;
    label.appendChild(input);
    wrapper.appendChild(label);
    if (arg.description) wrapper.appendChild(help(arg.description));
    return wrapper;
  }

  function help(text) {
    const element = document.createElement("div");
    element.className = "plugins-help";
    element.textContent = text;
    return element;
  }

  function chatAreaRect() {
    // Die Chatfläche hat die Breite des Eingabefelds: So bleiben beide Seitenleisten sichtbar.
    const composer = document.getElementById("message-composer");
    const rect = composer ? composer.getBoundingClientRect() : null;
    if (!rect || !rect.width) return { left: Math.round(window.innerWidth * 0.2), width: Math.round(window.innerWidth * 0.6) };
    return { left: Math.round(rect.left), width: Math.round(rect.width) };
  }

  function openForm(plugin) {
    closeOverlay();
    injectStyles();
    const overlay = document.createElement("div");
    overlay.id = OVERLAY_ID;
    const area = chatAreaRect();
    overlay.style.left = area.left + "px";
    overlay.style.width = area.width + "px";

    const dialog = document.createElement("div");
    dialog.className = "plugins-dialog";
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-modal", "true");
    dialog.setAttribute("aria-label", plugin.label || plugin.name);
    const title = document.createElement("h2");
    title.textContent = plugin.label || plugin.name;
    dialog.appendChild(title);
    const desc = document.createElement("p");
    desc.className = "plugins-dialog-desc";
    desc.textContent = plugin.description;
    dialog.appendChild(desc);

    const form = document.createElement("form");
    (plugin.arguments || []).forEach(function (arg) {
      form.appendChild(argumentField(arg));
    });
    const buttons = document.createElement("div");
    buttons.className = "plugins-buttons";
    const hint = document.createElement("span");
    hint.className = "plugins-hint";
    hint.textContent = "Strg + Enter sendet";
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "plugins-cancel";
    cancel.textContent = "Abbrechen";
    cancel.addEventListener("click", closeOverlay);
    const send = document.createElement("button");
    send.type = "submit";
    send.className = "plugins-send";
    send.textContent = "OK";
    buttons.appendChild(hint);
    buttons.appendChild(cancel);
    buttons.appendChild(send);
    form.appendChild(buttons);
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      sendToChat(messageText(plugin, form));
      closeOverlay();
    });
    // Enter macht in Textfeldern einen Zeilenumbruch: Strg/Cmd + Enter sendet das Formular.
    form.addEventListener("keydown", function (event) {
      if (event.key !== "Enter" || !(event.ctrlKey || event.metaKey)) return;
      event.preventDefault();
      if (form.reportValidity()) {
        sendToChat(messageText(plugin, form));
        closeOverlay();
      }
    });
    dialog.appendChild(form);
    overlay.appendChild(dialog);
    // Tab bleibt im Formular: Dahinter liegt der verdeckte Chat, dorthin gehört kein Tastaturfokus.
    overlay.addEventListener("keydown", function (event) {
      if (event.key !== "Tab") return;
      const fields = dialog.querySelectorAll("button, input, textarea, select");
      if (!fields.length) return;
      const first = fields[0];
      const last = fields[fields.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    });
    // Kein Schließen am Rand: Der Chat dahinter bleibt verdeckt, bis OK oder Abbrechen gewählt ist.
    document.body.appendChild(overlay);
    const field = form.querySelector("input:not([type=checkbox]),textarea");
    if (field) field.focus();
  }

  function messageText(plugin, form) {
    const lines = ['Bitte rufe das Plugin "' + plugin.name + '" (' + (plugin.label || plugin.name)
      + ") mit genau diesen Werten auf:"];
    (plugin.arguments || []).forEach(function (arg) {
      const input = form.querySelector("#plugins-arg-" + arg.name);
      if (!input) return;
      if (arg.type === "boolean") {
        if (input.checked) lines.push("- " + arg.name + ": ja");
      } else {
        const value = String(input.value || "").trim();
        if (value) lines.push("- " + arg.name + ": " + value);
      }
    });
    return lines.join("\n");
  }

  function closeOverlay() {
    const overlay = document.getElementById(OVERLAY_ID);
    if (overlay) overlay.remove();
    const button = document.getElementById(BUTTON_ID); // Fokus zurück zum Plugin-Knopf
    if (button) button.focus();
  }

  function sendToChat(text) {
    const input = document.getElementById("chat-input");
    if (!input) {
      alert("Der Chat ist noch nicht bereit. Bitte kurz warten und erneut versuchen.");
      return;
    }
    // React verwaltet das Eingabefeld: Wert über den nativen Setter setzen und das input-Ereignis auslösen.
    const prototype = input.tagName === "TEXTAREA" ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(prototype, "value").set.call(input, text);
    input.dispatchEvent(new Event("input", { bubbles: true }));
    setTimeout(function () {
      const submit = document.getElementById("chat-submit");
      if (submit && !submit.disabled) submit.click();
      else input.focus(); // Senden war gesperrt: Nachricht steht im Feld, der Nutzer schickt sie selbst ab
    }, 100);
  }

  document.addEventListener("keydown", function (event) {
    if (event.key !== "Escape") return;
    if (document.getElementById(OVERLAY_ID)) closeOverlay(); // Esc im Formular = Abbrechen
    else closeMenu();
  });
  document.addEventListener("pointerdown", function (event) {
    const menu = document.getElementById(MENU_ID);
    if (menu && !menu.contains(event.target) && event.target.id !== BUTTON_ID) closeMenu();
  });
  window.addEventListener("resize", closeMenu); // Menü nicht vom Knopf entkoppeln lassen

  function installButtons() {
    addButton();
    addDocumentsButton();
  }

  // Die Knöpfe müssen nach jedem Neuaufbau der Oberfläche wieder daneben stehen (neuer Chat, Anmeldung).
  new MutationObserver(installButtons).observe(document.body, { childList: true, subtree: true });
  installButtons();
})();
