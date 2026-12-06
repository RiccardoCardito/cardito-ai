# CARDITO AI — DEMO con motore locale (eseguibili Windows / macOS / Linux)

Questa è la versione demo di CARDITO AI con il motore LOCALE incluso (chat
via Ollama, Image Studio con Stable Diffusion 1.5): niente chiave API da
inserire per usarla, ma due download restano comunque necessari — spiegati
sotto — perché sono programmi/modelli a parte, non librerie che si possono
"congelare" dentro un eseguibile Python.

## Limiti e cosa aspettarsi
- **120 minuti di utilizzo cumulativo** (somma di tutte le sessioni/avvii).
  Superato il limite: chat, Image Studio e Addestramento restano disabilitati,
  con un messaggio e un pulsante verso la versione completa:
  https://rccreazionearte.com/software/CARDITO_AI_2.0/CARDITO_AI_2.0.html
- **Chat locale → richiede Ollama**: è un programma a parte (non una
  libreria Python), quindi NON può essere incluso dentro l'eseguibile.
  Se l'utente seleziona "AI locale" e Ollama non è installato/avviato,
  l'app mostra UNA finestra guidata con la spiegazione e un pulsante
  "Scarica Ollama" che apre la pagina ufficiale (ollama.com/download):
  l'utente lo installa come un programma normale (nessuna installazione
  automatica/silenziosa), poi torna sull'app e riprova.
- **Image Studio locale → richiede il modello Stable Diffusion (~4-5 GB)**:
  viene scaricato IN AUTOMATICO alla prima generazione di immagini locale
  (richiede connessione a Internet solo quella prima volta), esattamente
  come nell'app originale. Non è incluso nell'eseguibile per non renderlo
  enorme da scaricare.
- Chi non vuole installare Ollama o aspettare il download del modello può
  comunque usare i motori **Online** (OpenAI/Stability AI) inserendo una
  propria chiave API dalle Impostazioni — l'opzione resta sempre disponibile.

## Come ottenere i tre eseguibili (Windows .exe, macOS .app, Linux)
1. Crea un nuovo repository su GitHub (es. `cardito-ai-demo-locale`).
2. Carica TUTTO il contenuto di questa cartella nel repository (inclusa la
   cartella `.github/`, necessaria per far scattare la build automatica):
   ```
   git init
   git add .
   git commit -m "Prima versione demo con motore locale"
   git branch -M main
   git remote add origin https://github.com/TUO-UTENTE/cardito-ai-demo-locale.git
   git push -u origin main
   ```
3. Vai nella scheda **Actions** del repository: il workflow "Build CARDITO
   AI Demo - Motore Locale" parte in automatico e compila su Windows, macOS
   e Linux. Attenzione: essendo incluse torch/diffusers, questa build è più
   lenta di quella online-only — può richiedere diversi minuti in più per
   piattaforma.
4. A build completata, apri l'esecuzione del workflow e scorri in fondo:
   troverai tre **Artifact** scaricabili (`CarditoAI-Windows`,
   `CarditoAI-macOS`, `CarditoAI-Linux`).
5. (Opzionale, per un link di download stabile) crea un tag che inizia con
   "v" per pubblicare automaticamente una Release con i tre file allegati:
   ```
   git tag v1.0.0
   git push origin v1.0.0
   ```

## Note tecniche
- `cardito_ai.spec` include esplicitamente `diffusers`, `transformers`,
  `safetensors` tra gli import nascosti, necessari perché PyInstaller li
  individui correttamente nell'eseguibile finale.
- L'eseguibile risultante sarà più pesante (centinaia di MB) della variante
  online-only, ma resta comunque molto più piccolo del modello Stable
  Diffusion stesso (quello si scarica da solo al primo uso, non è incluso).
- Nessuna parte dell'installazione di Ollama è automatizzata: è una scelta
  deliberata per evitare installazioni silenziose non testabili in modo
  sicuro su tutte le piattaforme.
