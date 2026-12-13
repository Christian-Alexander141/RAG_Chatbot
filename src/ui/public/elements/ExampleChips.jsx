import { useState } from "react"
import { Button } from "@/components/ui/button"

// Klickbare Beispielfragen unter der Begrüßung eines neuen Chats: Ein Klick legt die Frage ins
// Eingabefeld und schickt sie ab (wie getippt), danach verschwinden die Chips. Die Vorschläge
// stellt der Server je nach eingerichteten Plugins und Modellen zusammen (src/ui/example_questions.py).
//
// Chainlit baut die Nachrichtenliste bei jeder neuen Antwort neu auf — das Modul merkt sich darum
// selbst, welche Chips gestellt wurden (mit Chat-ID im Schlüssel, ein neuer Chat beginnt frisch).
// Chainlit baut die Nachrichtenliste bei jeder neuen Antwort neu auf und wertet die Element-
// Module dabei erneut aus: Der Zustand liegt deshalb auf window statt in der Komponente. Im
// Schlüssel steht die Chat-ID, damit ein neuer Chat mit frischen Chips beginnt.
const gestelltSpeicher = () => (window.__chatbotChips ||= new Set())

export default function ExampleChips() {
  const schluessel = JSON.stringify([props.chatId || "", props.questions || []])
  const [weg, setWeg] = useState(gestelltSpeicher().has(schluessel))
  if (weg || !props.questions || !props.questions.length) return null

  function stellen(frage) {
    gestelltSpeicher().add(schluessel)
    setWeg(true)
    const input = document.getElementById("chat-input")
    if (!input) return
    // React verwaltet das Eingabefeld: Wert über den nativen Setter setzen und das input-Ereignis
    // auslösen (wie plugins_menu.js), danach den Senden-Knopf drücken.
    const prototype =
      input.tagName === "TEXTAREA" ? window.HTMLTextAreaElement.prototype : window.HTMLInputElement.prototype
    Object.getOwnPropertyDescriptor(prototype, "value").set.call(input, frage)
    input.dispatchEvent(new Event("input", { bubbles: true }))
    setTimeout(function () {
      const submit = document.getElementById("chat-submit")
      if (submit && !submit.disabled) submit.click()
    }, 100)
  }

  return (
    <div className="mt-2 flex flex-wrap gap-2">
      {props.questions.map((frage) => (
        <Button key={frage} variant="outline" size="sm" className="rounded-full" onClick={() => stellen(frage)}>
          {frage}
        </Button>
      ))}
    </div>
  )
}
