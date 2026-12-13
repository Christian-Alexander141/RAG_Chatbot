import { useState } from "react"
import { Button } from "@/components/ui/button"
import { ThumbsDown, ThumbsUp } from "lucide-react"

// Feedback-Knöpfe unter jeder neuen Antwort: "Gut" geht sofort raus, "Nicht gut" fragt zuerst nach
// der Sache (Pflichtfeld) und sendet dann. Gespeichert wird ohne Nutzernamen in
// memory/feedback.jsonl, die Auswertung zeigt `python main.py --mode eval`.
//
// Chainlit baut die Nachrichtenliste bei jeder neuen Antwort neu auf und wertet die Element-
// Module dabei erneut aus: Der Zustand liegt deshalb auf window (überlebt beides) statt im Modul
// oder in der Komponente. Im Schlüssel steht die Chat-ID, damit ein neuer Chat frisch beginnt.
const bewertetSpeicher = () => (window.__chatbotBewertet ||= new Set())

export default function FeedbackButtons() {
  const schluessel = JSON.stringify([props.chatId || "", props.question || "", props.answer || ""])
  const [status, setStatus] = useState(bewertetSpeicher().has(schluessel) ? "done" : "idle") // idle | form | done | error
  const [reason, setReason] = useState("")

  async function send(bewertung, grund) {
    try {
      const response = await fetch("/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify({
          rating: bewertung,
          question: props.question || "",
          answer: props.answer || "",
          reason: grund || "",
          chatId: props.chatId || "",
        }),
      })
      if (!response.ok) throw new Error("HTTP " + response.status)
      bewertetSpeicher().add(schluessel)
      setStatus("done")
    } catch (error) {
      setStatus("error")
    }
  }

  if (status === "done") {
    return <span className="text-sm opacity-70">Danke für dein Feedback!</span>
  }
  if (status === "error") {
    return (
      <span className="flex items-center gap-2">
        <span className="text-sm opacity-70">Feedback konnte nicht gesendet werden.</span>
        <Button variant="outline" size="sm" onClick={() => setStatus("idle")}>
          Erneut versuchen
        </Button>
      </span>
    )
  }
  if (status === "form") {
    return (
      <span className="block w-full">
        <span className="mb-1 block text-sm">Was hat nicht gepasst?</span>
        <textarea
          value={reason}
          onChange={(event) => setReason(event.target.value)}
          placeholder="Zum Beispiel: Die Antwort war ungenau …"
          className="w-full rounded-lg border p-2 text-sm"
          rows={2}
          autoFocus
        />
        <span className="mt-1 flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            disabled={!reason.trim()}
            onClick={() => send("schlecht", reason.trim())}
          >
            Senden
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              setReason("")
              setStatus("idle")
            }}
          >
            Abbrechen
          </Button>
        </span>
      </span>
    )
  }
  return (
    <span className="flex items-center gap-2">
      <Button variant="outline" size="sm" onClick={() => send("gut", "")}>
        <ThumbsUp className="mr-2 h-4 w-4" /> Gut
      </Button>
      <Button variant="outline" size="sm" onClick={() => setStatus("form")}>
        <ThumbsDown className="mr-2 h-4 w-4" /> Nicht gut
      </Button>
    </span>
  )
}
