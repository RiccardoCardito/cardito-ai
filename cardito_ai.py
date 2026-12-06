#!/usr/bin/env python3
"""
CARDITO AI - versione 2.0 macOS
Chat (locale via Ollama / online API compatibile OpenAI) + Image Studio
(generazione immagini locale con Stable Diffusion 1.5 e online con
provider multipli selezionabili: OpenAI, Stability AI).

Python 3 + Tkinter, SQLite, Portachiavi macOS per le chiavi API.
"""
import io
import json
import os
import getpass
import sqlite3
import subprocess
import threading
import time
import urllib.request
import urllib.error
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from datetime import datetime

import image_engine
import translations as i18n

try:
    from PIL import Image, ImageTk
except ImportError:
    Image = None
    ImageTk = None

APP_NAME = "CARDITO AI"

# ---------------------------------------------------------------------------
# Versione DEMO: limite di utilizzo cumulativo (minuti totali di utilizzo
# effettivo dell'app, somma di tutte le sessioni) e link alla versione
# completa, mostrato quando il limite viene superato.
# ---------------------------------------------------------------------------
DEMO_LIMIT_MINUTES = 120
DEMO_LIMIT_SECONDS = DEMO_LIMIT_MINUTES * 60
DEMO_PRO_URL = "https://rccreazionearte.com/software/CARDITO_AI_2.0/CARDITO_AI_2.0.html"
DEMO_TICK_MS = 15000  # ogni quanto si aggiorna/salva il tempo usato, in millisecondi
DEFAULT_APP_DIR = os.path.join(os.path.expanduser("~"), "Library", "Application Support", "CarditoAI")
# Il percorso di salvataggio (database + galleria) e' configurabile, ad esempio per usare
# un disco esterno. La configurazione di QUALE percorso usare non puo' stare nel database
# stesso (dovremmo saperlo prima di poterlo apire), quindi vive in questo piccolo file fisso
# dentro la cartella predefinita, che punta alla cartella dati effettiva.
LOCATION_CONFIG_FILE = os.path.join(DEFAULT_APP_DIR, "data_location.txt")


# Esito della risoluzione all'avvio, usato per mostrare un avviso nell'interfaccia
# se la memoria esterna configurata non era raggiungibile in questo avvio (vedi
# CarditoAI.__init__): "none" (nessuna personalizzazione), "ok" (esterna raggiunta),
# "fallback" (esterna configurata ma NON raggiungibile, usata l'interna).
STORAGE_RESOLUTION_STATUS = "none"
STORAGE_RESOLUTION_CONFIGURED_DIR = None


def resolve_app_dir():
    """Determina la cartella dati effettiva: quella di default, oppure quella
    configurata dall'utente (es. un disco esterno) se il file di configurazione
    la indica ed e' effettivamente raggiungibile in questo momento (un disco
    esterno scollegato fa tornare automaticamente al percorso predefinito,
    cosi' l'app resta sempre utilizzabile anche senza quel disco collegato)."""
    global STORAGE_RESOLUTION_STATUS, STORAGE_RESOLUTION_CONFIGURED_DIR
    if os.path.exists(LOCATION_CONFIG_FILE):
        with open(LOCATION_CONFIG_FILE, "r", encoding="utf-8") as f:
            custom_dir = f.read().strip()
        if custom_dir:
            STORAGE_RESOLUTION_CONFIGURED_DIR = custom_dir
            # Verifica la cartella stessa (non la sua genitrice): un disco esterno
            # scollegato fa sparire anche la cartella genitrice su macOS, ma e'
            # la cartella dati stessa quella che conta davvero come raggiungibile.
            if os.path.isdir(custom_dir):
                STORAGE_RESOLUTION_STATUS = "ok"
                return custom_dir
            STORAGE_RESOLUTION_STATUS = "fallback"
            return DEFAULT_APP_DIR
    return DEFAULT_APP_DIR


APP_DIR = resolve_app_dir()
DB_PATH = os.path.join(APP_DIR, "cardito_ai.db")
GALLERY_DIR = os.path.join(APP_DIR, "gallery")
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_PING_URL = "http://localhost:11434/api/tags"  # endpoint leggero, solo per verificare se Ollama risponde
OLLAMA_DOWNLOAD_URL = "https://ollama.com/download"
DEFAULT_ONLINE_URL = "https://api.openai.com/v1/chat/completions"


def is_ollama_running():
    """Controllo rapido (timeout breve) se Ollama risponde in locale. Usato
    per mostrare subito una finestra guidata di installazione invece di far
    scoprire il problema all'utente solo dopo un lungo timeout di chat."""
    try:
        with urllib.request.urlopen(OLLAMA_PING_URL, timeout=2) as r:
            return r.status == 200
    except Exception:
        return False

CHAT_API_KEY_SERVICE = "CARDITO_AI_API_KEY"
OPENAI_IMAGE_KEY_SERVICE = "CARDITO_AI_IMG_OPENAI_KEY"
STABILITY_IMAGE_KEY_SERVICE = "CARDITO_AI_IMG_STABILITY_KEY"

BG = "#0b1020"
PANEL = "#111a30"
PANEL2 = "#17233d"
TEXT = "#eef2ff"
MUTED = "#9aa8c7"
BLUE = "#4d8dff"
PURPLE = "#9270ff"
GREEN = "#3ac79b"
RED = "#ff6b81"

os.makedirs(APP_DIR, exist_ok=True)
os.makedirs(GALLERY_DIR, exist_ok=True)


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        role TEXT NOT NULL, content TEXT NOT NULL,
        engine TEXT NOT NULL, created_at TEXT NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY, value TEXT NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS gallery (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        file_path TEXT NOT NULL,
        prompt TEXT NOT NULL,
        engine TEXT NOT NULL,
        provider TEXT NOT NULL,
        format TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""")
    # Memoria a lungo termine: fatti importanti estratti periodicamente dalla
    # conversazione (non l'intera cronologia), cosi' restano disponibili anche
    # quando i messaggi originali sono usciti dalla finestra di contesto mandata
    # al modello o sono stati cancellati dalla cronologia.
    conn.execute("""CREATE TABLE IF NOT EXISTS memory_facts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fact TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""")
    conn.commit()
    return conn


def get_setting(key, default=""):
    with db() as c:
        row = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else default


def set_setting(key, value):
    with db() as c:
        c.execute("INSERT OR REPLACE INTO settings(key,value) VALUES(?,?)", (key, value))


def get_demo_seconds_used():
    """Tempo cumulativo (in secondi) di utilizzo effettivo della demo, somma
    di tutte le sessioni passate. Vive nella tabella 'settings' del database
    dati dell'app (non in un file separato), per non essere facilmente
    azzerabile cancellando un file a parte."""
    try:
        return float(get_setting("demo_seconds_used", "0") or "0")
    except ValueError:
        return 0.0


def add_demo_seconds_used(seconds):
    total = get_demo_seconds_used() + max(0.0, seconds)
    set_setting("demo_seconds_used", str(total))
    return total


def keychain_get(service):
    try:
        p = subprocess.run(["security", "find-generic-password", "-s", service, "-w"],
                           capture_output=True, text=True, timeout=5)
        return p.stdout.strip() if p.returncode == 0 else ""
    except Exception:
        return ""


def keychain_set(service, value):
    subprocess.run(["security", "delete-generic-password", "-s", service],
                   capture_output=True)
    if value:
        p = subprocess.run(["security", "add-generic-password", "-s", service,
                           "-a", getpass.getuser(), "-w", value], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(p.stderr.strip() or "Impossibile salvare la chiave nel Portachiavi macOS.")


# ---------------------------------------------------------------------------
# Gestione posizione dei dati (cartella predefinita oppure disco esterno)
# ---------------------------------------------------------------------------
def format_bytes(n):
    """Formatta una dimensione in byte in una stringa leggibile (KB/MB/GB)."""
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} {unit}"
        n /= 1024


def folder_size_bytes(path):
    """Calcola la dimensione totale (in byte) di una cartella, ricorsivamente."""
    total = 0
    if not os.path.isdir(path):
        return 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            try:
                total += os.path.getsize(os.path.join(root, fname))
            except OSError:
                pass
    return total


def move_app_data(new_parent_dir):
    """Sposta l'intera cartella dati (database + galleria + embeddings) in una
    nuova posizione, ad esempio una cartella su un disco esterno, e aggiorna il
    file di configurazione in modo che i riavvii futuri dell'app usino il nuovo
    percorso. Restituisce il nuovo APP_DIR.

    Implementato con una copia completa seguita dall'aggiornamento della
    configurazione (non uno 'spostamento' distruttivo): se qualcosa va storto
    a meta' copia, i dati originali restano intatti nella posizione precedente."""
    import shutil
    new_app_dir = os.path.join(new_parent_dir, "CarditoAI")
    if os.path.abspath(new_app_dir) == os.path.abspath(APP_DIR):
        raise RuntimeError("La cartella scelta e' gia' quella in uso.")
    if os.path.exists(new_app_dir):
        raise RuntimeError(f"Esiste gia' una cartella '{os.path.basename(new_app_dir)}' in quella posizione.")
    shutil.copytree(APP_DIR, new_app_dir)
    os.makedirs(os.path.dirname(LOCATION_CONFIG_FILE), exist_ok=True)
    with open(LOCATION_CONFIG_FILE, "w", encoding="utf-8") as f:
        f.write(new_app_dir)
    return new_app_dir


class Tooltip:
    """Piccolo suggerimento (balloon) che appare quando il mouse resta fermo
    su un widget. Si registra con un testo fisso e un riferimento condiviso
    all'interruttore globale (tk.BooleanVar): se l'interruttore e' spento il
    tooltip non appare mai, senza bisogno di ricreare i widget o riavviare
    l'app quando l'utente cambia l'opzione dalle Impostazioni."""

    DELAY_MS = 500  # attesa prima di mostrare il tooltip, per non essere invasivo

    def __init__(self, widget, text, enabled_var):
        self.widget = widget
        self.text = text
        self.enabled_var = enabled_var
        self._after_id = None
        self._tip_win = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def set_text(self, text):
        self.text = text

    def _schedule(self, _event=None):
        self._cancel()
        if not self.enabled_var.get():
            return
        self._after_id = self.widget.after(self.DELAY_MS, self._show)

    def _show(self):
        if self._tip_win is not None or not self.enabled_var.get():
            return
        try:
            x = self.widget.winfo_rootx() + 12
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        except tk.TclError:
            return
        win = tk.Toplevel(self.widget)
        win.wm_overrideredirect(True)
        try:
            win.wm_attributes("-topmost", True)
        except tk.TclError:
            pass
        win.configure(bg=PURPLE, highlightthickness=1, highlightbackground=PURPLE)
        lbl = tk.Label(win, text=self.text, bg="#1c1430", fg=TEXT, font=("Helvetica", 9),
                       padx=9, pady=5, wraplength=320, justify="left")
        lbl.pack(padx=1, pady=1)
        win.wm_geometry(f"+{x}+{y}")
        self._tip_win = win

    def _cancel(self):
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None

    def _hide(self, _event=None):
        self._cancel()
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except tk.TclError:
                pass
            self._tip_win = None


class CarditoAI:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_NAME + " 2.0")
        self.root.geometry("1220x800")
        self.root.minsize(900, 640)
        self.root.configure(bg=BG)
        self._open_fullscreen()
        self.busy = False

        # --- lingua dell'interfaccia: impostata PRIMA di qualsiasi altro stato,
        # perche' alcuni valori (es. system_prompt predefinito) sono tradotti e
        # dipendono da self.ui_lang gia' esistente quando vengono calcolati.
        # Cambia subito (senza riavviare l'app) tutte le etichette create tramite
        # self.t(...). Salvata tra gli avvii come le altre preferenze.
        self.ui_lang = tk.StringVar(value=get_setting("ui_lang", "it"))
        self._translatable_widgets = []  # [(widget, key, kind)] per il refresh live

        # --- stato chat ---
        self.engine = tk.StringVar(value=get_setting("engine", "locale"))
        self.local_model = tk.StringVar(value=get_setting("local_model", "qwen2.5:3b"))
        self.online_model = tk.StringVar(value=get_setting("online_model", "gpt-4o-mini"))
        self.online_url = tk.StringVar(value=get_setting("online_url", DEFAULT_ONLINE_URL))
        # Il system prompt predefinito e' tradotto (vedi la property default_system_prompt
        # qui sotto): si aggiorna da solo quando cambi lingua dalle Impostazioni, a patto
        # che l'utente non l'abbia personalizzato (vedi _apply_language).
        # Era una stringa fissa letta una sola volta: ora e' personalizzabile dalle
        # Impostazioni (sezione CONFIGURAZIONE CHAT): save_settings() aggiorna questo
        # stesso attributo, cosi' la modifica si applica subito, senza riavviare l'app.
        self.system_prompt = get_setting("system_prompt", self.default_system_prompt)

        # --- memoria chat: contesto immediato (quanti messaggi recenti mandare al
        # modello) + memoria a lungo termine (fatti estratti periodicamente, vedi
        # memory_facts). "Poca RAM" riduce entrambi per i Mac M1 con 8GB, dove un
        # prompt troppo lungo appesantisce molto soprattutto il motore locale.
        self.low_ram_mode = tk.BooleanVar(value=get_setting("low_ram_mode", "0") == "1")
        self.context_messages_normal = 40
        self.context_messages_low_ram = 12
        # Soglia bassa di proposito: con un valore alto (es. 6-16) un utente che scrive
        # pochi messaggi e poi avvia una nuova conversazione perde i fatti appena detti,
        # perche' l'estrazione non ha ancora avuto occasione di scattare.
        self.memory_extract_every_normal = 2    # ogni quanti scambi (coppie utente+risposta) si aggiorna la memoria
        self.memory_extract_every_low_ram = 4
        self._messages_since_last_extract = 0

        # --- stato Image Studio ---
        self.image_engine_choice = tk.StringVar(value=get_setting("image_engine", "locale"))
        self.image_provider = tk.StringVar(value=get_setting("image_provider", "openai"))
        self.image_format = tk.StringVar(value=get_setting("image_format", "1:1"))
        self.image_count = tk.IntVar(value=int(get_setting("image_count", "4")))
        self.resolution_preset = tk.StringVar(value=get_setting("resolution_preset", "media"))
        self.openai_image_model = tk.StringVar(value=get_setting("openai_image_model", "gpt-image-1"))
        self.stability_endpoint = tk.StringVar(value=get_setting(
            "stability_endpoint", "https://api.stability.ai/v2beta/stable-image/generate/core"))

        self.local_image_engine = image_engine.LocalImageEngine(
            status_callback=self.set_image_status_safe,
            progress_callback=self.set_image_progress_safe)
        self.image_thumbnails = []   # mantiene i riferimenti PhotoImage (altrimenti il GC li elimina)
        self.view = "chat"           # "chat" oppure "image_studio"

        # --- immagine di riferimento per Image Studio (modalita' "prendi spunto da...") ---
        self.reference_image = None        # PIL.Image caricata dall'utente, o None
        self.reference_image_path = None   # percorso del file caricato (solo per mostrarne il nome)
        self.reference_thumb_photo = None  # riferimento alla miniatura mostrata nel pannello

        # --- suggerimenti (tooltip) sui comandi: interruttore globale in
        # Impostazioni. Letto/salvato con get_setting/set_setting come le
        # altre preferenze, cosi' resta ricordato tra un avvio e l'altro. ---
        self.tooltips_enabled = tk.BooleanVar(value=get_setting("tooltips_enabled", "1") == "1")
        self._tooltips = []  # tiene traccia di tutti i Tooltip creati (per riferimento/debug)

        # --- "Spiegami cosa sta succedendo": pannello didattico che racconta in
        # parole semplici, passo per passo, cosa fa l'app quando l'utente manda
        # un messaggio in chat (motore usato, contesto, memoria, system prompt,
        # tempo di risposta...). Pensato per chi vuole capire come funziona
        # un'intelligenza artificiale, non solo usarla. ---
        self.explain_mode_enabled = tk.BooleanVar(value=get_setting("explain_mode_enabled", "1") == "1")

        # --- Limite demo: inizializzato PRIMA di _layout() perche' l'header
        # costruito da _layout() mostra subito il tempo rimanente nella sua
        # etichetta dedicata, invece di restare vuota fino al primo tick. ---
        self._demo_session_start = time.time()
        self._demo_locked = False
        self._demo_banner = None

        self._style()
        self._layout()
        self.load_history()
        self.update_engine_ui()
        self.show_chat_view()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        # Se la memoria esterna configurata non era raggiungibile a questo avvio,
        # avvisa subito l'utente invece di passare in silenzio alla memoria interna.
        self.root.after(400, self._warn_if_storage_fallback)
        # Al primissimo avvio (mai piu' in seguito, a meno che l'utente non lo
        # richieda dalle Impostazioni) mostra una breve introduzione guidata
        # per chi non ha mai usato un'intelligenza artificiale.
        self.root.after(600, self._maybe_show_onboarding)

        # Primo controllo scadenza + avvio del tick periodico che aggiorna
        # sia il salvataggio del tempo usato sia il contatore in testata.
        self._check_demo_lock(initial=True)
        self._schedule_demo_tick()

    # ------------------------------------------------------------------
    # Avvio a schermo intero
    # ------------------------------------------------------------------
    def _open_fullscreen(self):
        """Apre la finestra massimizzata/a schermo intero all'avvio.
        Su macOS 'zoomed' massimizza la finestra mantenendo la barra del titolo
        (comportamento piu' prevedibile di -fullscreen, che su alcune versioni
        nasconde anche la barra dei menu). Esc riporta alla modalita' finestra."""
        try:
            self.root.state("zoomed")
        except tk.TclError:
            try:
                self.root.attributes("-zoomed", True)
            except tk.TclError:
                # Fallback finale: usa le dimensioni dello schermo.
                self.root.geometry(f"{self.root.winfo_screenwidth()}x{self.root.winfo_screenheight()}+0+0")
        self.root.bind("<Escape>", lambda e: self.root.state("normal"))

    # ------------------------------------------------------------------
    # Limite demo: 120 minuti di utilizzo cumulativo
    # ------------------------------------------------------------------
    def _format_minutes_seconds(self, total_seconds):
        total_seconds = max(0, int(round(total_seconds)))
        minutes, seconds = divmod(total_seconds, 60)
        return f"{minutes:02d}:{seconds:02d}"

    def _update_demo_timer_label(self):
        """Aggiorna l'etichetta col tempo rimanente della demo nell'header
        (formato mm:ss). Non fa nulla se l'etichetta non esiste ancora (es.
        durante la primissima costruzione del layout) o se la demo e' gia'
        scaduta, caso in cui lo stato lo segnala gia' altrove."""
        if not hasattr(self, "demo_timer_label"):
            return
        remaining = DEMO_LIMIT_SECONDS - self._demo_seconds_used_now()
        try:
            if remaining <= 0:
                self.demo_timer_label.configure(
                    text=self.t("demo_timer_expired"), fg=RED)
            else:
                self.demo_timer_label.configure(
                    text=self.t("demo_timer_remaining").format(
                        time=self._format_minutes_seconds(remaining)), fg=GREEN)
        except (tk.TclError, AttributeError):
            pass

    def _demo_seconds_used_now(self):
        """Tempo cumulativo totale, incluso il tempo trascorso nella sessione
        corrente (non ancora salvato su disco), usato solo per decidere se
        mostrare il blocco: il salvataggio vero e proprio avviene a parte
        nei tick periodici e in on_close()."""
        return get_demo_seconds_used() + (time.time() - self._demo_session_start)

    def _schedule_demo_tick(self):
        self.root.after(DEMO_TICK_MS, self._demo_tick)

    def _demo_tick(self):
        """Ogni DEMO_TICK_MS, sposta il tempo trascorso in questa sessione dal
        contatore 'in corso' (self._demo_session_start) al totale salvato nel
        database, e verifica se il limite e' stato superato. Spostare il
        tempo gia' maturato invece di lasciarlo solo calcolato "al volo"
        garantisce che il tempo gia' passato resti conteggiato anche se
        l'app si chiude in modo brusco tra un tick e il successivo."""
        now = time.time()
        elapsed = now - self._demo_session_start
        if elapsed > 0:
            add_demo_seconds_used(elapsed)
        self._demo_session_start = now
        self._check_demo_lock()
        self._update_demo_timer_label()
        self._schedule_demo_tick()

    def _check_demo_lock(self, initial=False):
        """Controlla se il limite demo e' stato raggiunto e, in tal caso,
        blocca le funzioni principali mostrando il messaggio con il link
        alla versione completa. Una volta bloccata, la demo resta bloccata
        per il resto dell'esecuzione (non si "sblocca" da sola)."""
        if self._demo_locked:
            return True
        if self._demo_seconds_used_now() >= DEMO_LIMIT_SECONDS:
            self._lock_demo_features()
            return True
        return False

    def _lock_demo_features(self):
        """Disabilita le funzioni che richiedono l'engine (chat, Image Studio,
        Addestramento) e mostra un banner fisso con l'invito a passare alla
        versione completa. L'app resta apribile e navigabile, solo le azioni
        che generano contenuto restano disattivate."""
        if self._demo_locked:
            return
        self._demo_locked = True
        self._update_demo_timer_label()
        try:
            self.status.configure(text=self.t("demo_expired_status"), fg=RED)
        except (tk.TclError, AttributeError):
            pass
        self._show_demo_lock_banner()

    def _show_demo_lock_banner(self):
        if self._demo_banner is not None:
            return
        banner = tk.Frame(self.root, bg=RED, padx=16, pady=10)
        banner.pack(side="bottom", fill="x")
        msg = self.label(banner, self.t("demo_expired_message").format(url=DEMO_PRO_URL),
                          10, "#1a0505", bold=True, wraplength=1000)
        msg.configure(bg=RED)
        msg.pack(side="left", padx=(4, 10))
        open_btn = self.styled_button(
            banner, self.t("demo_expired_button"),
            lambda: self._open_pro_url(), bg=GREEN, padx=14, pady=8,
            font=("Helvetica", 9, "bold"))
        open_btn.pack(side="right")
        self._demo_banner = banner

    def _open_pro_url(self):
        import webbrowser
        webbrowser.open(DEMO_PRO_URL)

    def _show_ollama_setup_dialog(self):
        """Finestra guidata mostrata quando l'utente scegli il motore locale
        (chat) ma Ollama non risponde: spiega cosa serve e offre un pulsante
        che apre la pagina ufficiale di download. Nessuna installazione
        automatica/silenziosa: l'utente scarica e installa Ollama come un
        programma normale, col suo stesso consenso esplicito, poi torna
        sull'app e riprova."""
        win = tk.Toplevel(self.root)
        win.title(APP_NAME)
        win.configure(bg=PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        try:
            win.grab_set()
        except tk.TclError:
            pass

        body = tk.Frame(win, bg=PANEL, padx=24, pady=20)
        body.pack(fill="both", expand=True)
        self.label(body, self.t("ollama_setup_title"), 12, PURPLE, True).pack(anchor="w")
        self.label(body, self.t("ollama_setup_message"),
                   10, TEXT, wraplength=400).pack(anchor="w", pady=(10, 18))

        buttons_row = tk.Frame(body, bg=PANEL)
        buttons_row.pack(fill="x")
        download_btn = self.styled_button(
            buttons_row, self.t("ollama_setup_download_button"),
            lambda: self._open_ollama_download_url(), bg=BLUE, padx=14, pady=10,
            font=("Helvetica", 10, "bold"))
        download_btn.pack(side="left")
        close_btn = self.styled_button(
            buttons_row, self.t("demo_expired_close_button"),
            win.destroy, bg=PANEL2, padx=14, pady=10,
            font=("Helvetica", 10, "bold"))
        close_btn.pack(side="right")

        win.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - win.winfo_width()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - win.winfo_height()) // 2
        win.geometry(f"+{max(0, x)}+{max(0, y)}")

    def _open_ollama_download_url(self):
        import webbrowser
        webbrowser.open(OLLAMA_DOWNLOAD_URL)

    def _show_demo_expired_dialog(self, status_key=None, message_key=None):
        """Mostra una finestra di dialogo (non il messagebox standard, che ha
        solo 'OK') con il messaggio di demo scaduta e un vero pulsante per
        aprire la pagina della versione Pro, usata ogni volta che l'utente
        tenta un'azione bloccata (invio chat, generazione immagini, avvio
        addestramento) dopo il limite."""
        win = tk.Toplevel(self.root)
        win.title(APP_NAME)
        win.configure(bg=PANEL)
        win.transient(self.root)
        win.resizable(False, False)
        try:
            win.grab_set()
        except tk.TclError:
            pass

        body = tk.Frame(win, bg=PANEL, padx=24, pady=20)
        body.pack(fill="both", expand=True)
        self.label(body, self.t("demo_expired_status"), 12, RED, True).pack(anchor="w")
        self.label(body, self.t("demo_expired_message").format(url=DEMO_PRO_URL),
                   10, TEXT, wraplength=380).pack(anchor="w", pady=(10, 18))

        buttons_row = tk.Frame(body, bg=PANEL)
        buttons_row.pack(fill="x")
        pro_btn = self.styled_button(
            buttons_row, self.t("demo_expired_button"),
            lambda: self._open_pro_url(), bg=GREEN, padx=14, pady=10,
            font=("Helvetica", 10, "bold"))
        pro_btn.pack(side="left")
        close_btn = self.styled_button(
            buttons_row, self.t("demo_expired_close_button"),
            win.destroy, bg=PANEL2, padx=14, pady=10,
            font=("Helvetica", 10, "bold"))
        close_btn.pack(side="right")

        win.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - win.winfo_width()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - win.winfo_height()) // 2
        win.geometry(f"+{max(0, x)}+{max(0, y)}")

    # ------------------------------------------------------------------
    # Stile e helper UI
    # ------------------------------------------------------------------
    def _style(self):
        style = ttk.Style()
        try: style.theme_use("clam")
        except Exception: pass
        style.configure("TCombobox", fieldbackground=PANEL2, background=PANEL2,
                        foreground=TEXT, arrowcolor=TEXT)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL2)],
                  foreground=[("readonly", TEXT)])
        style.configure("TScrollbar", background=PANEL2, troughcolor=BG, bordercolor=BG,
                        arrowcolor=MUTED)

    def label(self, parent, text, size=10, color=TEXT, bold=False, wraplength=0):
        # wraplength (in pixel) permette al testo di andare a capo invece di
        # restare tagliato/uscire dal bordo del pannello quando e' lungo.
        return tk.Label(parent, text=text, bg=parent.cget("bg"), fg=color,
                        font=("Helvetica", size, "bold" if bold else "normal"),
                        justify="left", wraplength=wraplength if wraplength else 0)

    def _tt(self, widget, text):
        """Registra un tooltip su un widget (pulsante, campo, checkbox...).
        Rispetta sempre l'interruttore globale 'Mostra suggerimenti' in
        Impostazioni: se disattivato il tooltip resta registrato ma non
        compare mai, e torna a comparire subito se l'utente lo riattiva,
        senza dover riavviare l'app. Restituisce il widget invariato, cosi'
        si puo' incapsulare la chiamata di creazione del widget senza
        spezzare il flusso .pack()/.pack(...) a catena."""
        Tooltip(widget, text, self.tooltips_enabled)
        self._tooltips.append(widget)
        return widget

    def t(self, key):
        """Restituisce la stringa tradotta per `key` nella lingua corrente
        dell'interfaccia (vedi Impostazioni > Lingua)."""
        return i18n.t(self.ui_lang.get(), key)

    @property
    def default_system_prompt(self):
        """System prompt predefinito, tradotto nella lingua corrente
        dell'interfaccia. E' una property (non un valore fisso) apposta:
        cosi' resta sempre coerente con la lingua scelta, senza bisogno di
        salvarlo o di passarlo esplicitamente in giro."""
        return self.t("default_system_prompt")

    def _is_default_system_prompt(self, text):
        """Vero se `text` corrisponde al system prompt predefinito in
        QUALSIASI delle lingue supportate (non solo quella corrente): serve
        per capire se l'utente lo ha personalizzato, cosa che _apply_language
        deve rispettare senza sovrascrivere un testo scelto da lui."""
        text = (text or "").strip()
        return any(text == i18n.t(lang, "default_system_prompt").strip()
                  for lang in i18n.LANGUAGES)

    def _tr(self, widget, key, kind="text"):
        """Registra un widget come 'traducibile': il suo testo verra'
        aggiornato subito quando l'utente cambia lingua dalle Impostazioni,
        senza bisogno di riavviare l'app. `kind` indica come impostare il
        nuovo testo: \"text\" per tk.Label/Button (opzione 'text'),
        \"configure_text\" per widget che si aggiornano con .configure(text=...)
        (equivalente, mantenuto per chiarezza nei punti di chiamata)."""
        self._translatable_widgets.append((widget, key))
        return widget

    def _apply_language(self):
        """Applica la lingua corrente a TUTTA l'interfaccia, subito, senza
        riavviare l'app. Con centinaia di etichette/pulsanti/tooltip tradotti
        in piu' punti, il modo robusto per essere certi che OGNI testo si
        aggiorni (e non solo quelli registrati singolarmente con _tr) e'
        ricostruire la sidebar e le 4 viste da zero: tk.StringVar/BooleanVar
        con lo stato dell'utente (motore, modello, formato immagine...) non
        sono widget e sopravvivono alla distruzione, quindi nulla si perde
        tranne il testo non ancora salvato nei campi liberi (es. il prompt
        che si stava scrivendo), che viene preservato esplicitamente qui sotto."""
        # Preserva il testo non salvato nei campi liberi, se i widget esistono ancora.
        pending_chat_input = ""
        try:
            if hasattr(self, "input"):
                pending_chat_input = self.input.get("1.0", "end-1c")
        except tk.TclError:
            pass
        pending_system_prompt = None
        try:
            if hasattr(self, "system_prompt_box"):
                pending_system_prompt = self.system_prompt_box.get("1.0", "end-1c")
        except tk.TclError:
            pass
        # Se il campo mostra ancora il system prompt PREDEFINITO (in una qualsiasi
        # lingua, non solo quella precedente), lo traduciamo nella nuova lingua
        # invece di lasciarlo fisso: l'utente non lo ha mai personalizzato, quindi
        # non stiamo sovrascrivendo nulla di suo. Se invece lo ha modificato, lo
        # lasciamo esattamente com'era (preservato sopra).
        if pending_system_prompt is not None and self._is_default_system_prompt(pending_system_prompt):
            pending_system_prompt = None  # verra' ricalcolato con la nuova lingua sotto
        if self._is_default_system_prompt(self.system_prompt):
            # self.system_prompt e' cio' che _build_settings_view legge per
            # popolare il campo: aggiornarlo qui fa apparire subito il nuovo
            # default tradotto, senza aspettare un salvataggio manuale.
            self.system_prompt = self.t("default_system_prompt")

        current_view = getattr(self, "view", "chat")

        # Distrugge tutto il contenuto della finestra principale (header, sidebar,
        # area contenuto) e lo ricostruisce: ogni widget rinasce con self.t(...)
        # valutato nella lingua ora corrente.
        for child in list(self.root.winfo_children()):
            try:
                child.destroy()
            except tk.TclError:
                pass
        self._translatable_widgets = []
        self._tooltips = []

        self._style()
        self._layout()
        self.load_history()
        self.update_engine_ui()
        self.update_image_studio_ui()
        self.refresh_trained_concepts_list()
        self._refresh_memory_facts_count()
        self._refresh_storage_info()

        # Ripristina il testo non salvato e la vista che l'utente stava guardando.
        if pending_chat_input:
            try:
                self.input.delete("1.0", "end")
                self.input.insert("1.0", pending_chat_input)
            except tk.TclError:
                pass
        if pending_system_prompt is not None:
            try:
                self.system_prompt_box.delete("1.0", "end")
                self.system_prompt_box.insert("1.0", pending_system_prompt)
            except tk.TclError:
                pass

        if current_view == "image_studio":
            self.show_image_view()
        elif current_view == "training":
            self.show_training_view()
        elif current_view == "settings":
            self.show_settings_view()
        else:
            self.show_chat_view()

    def nav_button(self, parent, text, command):
        return self.styled_button(parent, text, command, bg=PANEL2, anchor="w", padx=12, pady=10,
                                   font=("Helvetica", 10, "bold"))

    @staticmethod
    def _lighten(hex_color, amount=28):
        """Schiarisce un colore esadecimale di 'amount' per l'effetto hover."""
        hex_color = hex_color.lstrip("#")
        r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
        r = min(255, r + amount)
        g = min(255, g + amount)
        b = min(255, b + amount)
        return f"#{r:02x}{g:02x}{b:02x}"

    @staticmethod
    def _darken(hex_color, amount=28):
        """Scurisce un colore esadecimale di 'amount' per l'effetto "cliccato"."""
        hex_color = hex_color.lstrip("#")
        r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
        r = max(0, r - amount)
        g = max(0, g - amount)
        b = max(0, b - amount)
        return f"#{r:02x}{g:02x}{b:02x}"

    def styled_button(self, parent, text, command, bg=PANEL2, **kwargs):
        """
        Crea un tk.Button con:
        - testo sempre nero (anche da attivo/premuto);
        - stile 3D (relief raised con bordo rilevato);
        - evidenziazione al passaggio del mouse (hover piu' chiaro);
        - effetto visibile "cliccato": sfondo scurito, bordo "sunken" e un bordo
          verde acceso ben visibile mentre il tasto del mouse e' premuto sopra
          il pulsante (torna al bordo "di riposo" al rilascio: bianco se il
          pulsante e' marcato come selezionato con set_button_selected, altrimenti
          il bordo normale).
        Il colore bg puo' cambiare nel tempo (es. pulsanti di selezione attiva/inattiva):
        per questo hover/click leggono sempre bg_current da btn._current_bg.
        """
        defaults = dict(fg="black", activeforeground="black",
                        relief="raised", borderwidth=3, cursor="hand2",
                        highlightthickness=2, highlightbackground=PANEL2, highlightcolor=PANEL2)
        defaults.update(kwargs)
        btn = tk.Button(parent, text=text, command=command, bg=bg, activebackground=bg, **defaults)
        btn._current_bg = bg
        btn._selected = False  # aggiornato da set_button_selected()

        def rest_border_color():
            # Bordo "di riposo": bianco se il pulsante e' selezionato, altrimenti
            # torna al colore neutro del pannello.
            return "white" if btn._selected else PANEL2

        def on_enter(event):
            btn.configure(bg=self._lighten(btn._current_bg))

        def on_leave(event):
            c = rest_border_color()
            btn.configure(bg=btn._current_bg, relief="raised",
                          highlightbackground=c, highlightcolor=c)

        def on_press(event):
            btn.configure(bg=self._darken(btn._current_bg), relief="sunken",
                          highlightbackground=GREEN, highlightcolor=GREEN)

        def on_release(event):
            # Al rilascio il colore e il bordo tornano al loro stato "di riposo";
            # lo sfondo torna a quello "hover" se il mouse e' ancora sopra,
            # altrimenti al colore base.
            c = rest_border_color()
            btn.configure(relief="raised", highlightbackground=c, highlightcolor=c)
            x, y = event.x, event.y
            if 0 <= x <= btn.winfo_width() and 0 <= y <= btn.winfo_height():
                btn.configure(bg=self._lighten(btn._current_bg))
            else:
                btn.configure(bg=btn._current_bg)

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        btn.bind("<ButtonPress-1>", on_press)
        btn.bind("<ButtonRelease-1>", on_release)
        return btn

    def set_button_base_color(self, btn, color):
        """Aggiorna il colore 'base' di un pulsante creato con styled_button (per gli stati attivo/inattivo),
        mantenendo attivi hover ed effetto cliccato sul nuovo colore."""
        btn._current_bg = color
        btn.configure(bg=color, activebackground=color, fg="black", activeforeground="black")

    def set_button_selected(self, btn, selected, selected_color=BLUE, unselected_color=PANEL2):
        """Marca un pulsante come selezionato/non selezionato in modo inequivocabile:
        oltre al colore di sfondo, il pulsante selezionato riceve un bordo bianco spesso
        e sempre visibile (non solo durante hover/click) piu' una spunta davanti al testo,
        cosi' la selezione si distingue chiaramente anche dall'hover temporaneo."""
        base_text = getattr(btn, "_base_text", None)
        if base_text is None:
            base_text = btn.cget("text")
            btn._base_text = base_text
        btn._selected = bool(selected)
        color = selected_color if selected else unselected_color
        self.set_button_base_color(btn, color)
        if selected:
            btn.configure(text="\u2713 " + base_text, borderwidth=4,
                          highlightthickness=2, highlightbackground="white", highlightcolor="white")
        else:
            btn.configure(text=base_text, borderwidth=3,
                          highlightthickness=2, highlightbackground=PANEL2, highlightcolor=PANEL2)

    # ------------------------------------------------------------------
    # Layout principale: sidebar + area contenuto (chat o Image Studio)
    # ------------------------------------------------------------------
    def _layout(self):
        header = tk.Frame(self.root, bg=BG, padx=22, pady=16)
        header.pack(fill="x")
        brand = tk.Frame(header, bg=BG)
        brand.pack(side="left")
        tk.Label(brand, text="CARDITO", bg=BG, fg=TEXT,
                 font=("Helvetica", 22, "bold")).pack(side="left")
        tk.Label(brand, text=" AI", bg=BG, fg=PURPLE,
                 font=("Helvetica", 22, "bold")).pack(side="left")
        tk.Label(brand, text=self.t("ui2_002_2_0"), bg=BG, fg=MUTED,
                 font=("Helvetica", 12, "bold")).pack(side="left", padx=(6, 0))
        demo_tag = tk.Label(brand, text=self.t("demo_tag"), bg=RED, fg="white",
                            font=("Helvetica", 10, "bold"), padx=8, pady=2)
        demo_tag.pack(side="left", padx=(10, 0))
        self._tr(demo_tag, "demo_tag")
        self.demo_timer_label = self.label(header, "", 10, GREEN, True)
        self.demo_timer_label.pack(side="right", padx=(0, 16), pady=8)
        self.status = self.label(header, self.t("ui2_003_u25cf_pronto"), 10, GREEN, True)
        self.status.pack(side="right", pady=8)
        self._tr(self.status, "status_ready")
        self._update_demo_timer_label()

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=18, pady=(0, 18))
        sidebar = tk.Frame(body, bg=PANEL, width=255, padx=15, pady=16)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        self.new_chat_btn = self.styled_button(sidebar, self.t("new_chat"), self.new_chat,
                                               bg=BLUE, padx=10, pady=11, font=("Helvetica", 10, "bold"))
        self.new_chat_btn.pack(fill="x")
        self._tt(self.new_chat_btn, self.t("tooltip_000"))
        self._tr(self.new_chat_btn, "new_chat")

        sections_lbl = self.label(sidebar, self.t("sidebar_sections"), 9, MUTED, True)
        sections_lbl.pack(anchor="w", pady=(22, 8))
        self._tr(sections_lbl, "sidebar_sections")
        self.chat_section_btn = self.nav_button(sidebar, self.t("ui2_004_u0001f4ac_chat_ai"), self.show_chat_view)
        self.chat_section_btn.pack(fill="x", pady=3)
        self._tt(self.chat_section_btn, self.t("tooltip_001"))
        self._tr(self.chat_section_btn, "nav_chat")
        self.image_section_btn = self.nav_button(sidebar, self.t("ui2_005_u0001f5bc_image_studio"), self.show_image_view)
        self.image_section_btn.pack(fill="x", pady=3)
        self._tt(self.image_section_btn, self.t("tooltip_002"))
        self._tr(self.image_section_btn, "nav_image_studio")
        self.training_section_btn = self.nav_button(sidebar, self.t("ui2_006_u0001f393_addestramento_ai"), self.show_training_view)
        self.training_section_btn.pack(fill="x", pady=3)
        self._tt(self.training_section_btn, self.t("tooltip_003"))
        self._tr(self.training_section_btn, "nav_training")

        chat_engine_lbl = self.label(sidebar, self.t("sidebar_chat_engine"), 9, MUTED, True)
        chat_engine_lbl.pack(anchor="w", pady=(22, 8))
        self._tr(chat_engine_lbl, "sidebar_chat_engine")
        self.local_btn = self.styled_button(sidebar, self.t("ui2_007_u25c9_ai_locale"), lambda: self.set_engine("locale"),
                                            bg=PANEL2, anchor="w", padx=12, pady=10,
                                            font=("Helvetica", 10, "bold"))
        self.local_btn.pack(fill="x", pady=3)
        self._tt(self.local_btn, self.t("tooltip_004"))
        self._tr(self.local_btn, "engine_local")
        self.online_btn = self.styled_button(sidebar, self.t("ui2_008_u2601_ai_online"), lambda: self.set_engine("online"),
                                             bg=PANEL2, anchor="w", padx=12, pady=10,
                                             font=("Helvetica", 10, "bold"))
        self.online_btn.pack(fill="x", pady=3)
        self._tt(self.online_btn, self.t("tooltip_005"))
        self._tr(self.online_btn, "engine_online")

        config_lbl = self.label(sidebar, self.t("sidebar_config"), 9, MUTED, True)
        config_lbl.pack(anchor="w", pady=(22, 8))
        self._tr(config_lbl, "sidebar_config")
        self.settings_section_btn = self.nav_button(sidebar, self.t("ui2_009_u2699_impostazioni"), self.show_settings_view)
        self.settings_section_btn.pack(fill="x", pady=3)
        self._tt(self.settings_section_btn, self.t("tooltip_006"))
        self._tr(self.settings_section_btn, "nav_settings")
        clear_history_btn = self.styled_button(sidebar, self.t("ui2_010_u232b_cancella_cronologia_cha"), self.clear_history,
                           bg=PANEL2, anchor="w", padx=12, pady=10,
                           font=("Helvetica", 10))
        clear_history_btn.pack(fill="x", pady=(7, 0))
        self._tt(clear_history_btn, self.t("tooltip_007"))
        self._tr(clear_history_btn, "clear_history")

        privacy_title_lbl = self.label(sidebar, self.t("sidebar_privacy_title"), 9, MUTED, True)
        privacy_title_lbl.pack(anchor="w", pady=(24, 8))
        self._tr(privacy_title_lbl, "sidebar_privacy_title")
        privacy_text_lbl = self.label(sidebar,
                   self.t("sidebar_privacy_text"),
                   9, MUTED)
        privacy_text_lbl.pack(anchor="w")
        self._tr(privacy_text_lbl, "sidebar_privacy_text")
        version_lbl = self.label(sidebar, self.t("ui2_011_versione_2_0_u2022_macos_m1_u2"), 8, MUTED)
        version_lbl.pack(side="bottom", anchor="w")
        self._tr(version_lbl, "sidebar_version")

        # Area di contenuto: contiene sia la vista chat sia la vista Image Studio,
        # una delle due viene mostrata/nascosta con pack/pack_forget.
        self.content = tk.Frame(body, bg=BG)
        self.content.pack(side="left", fill="both", expand=True, padx=(16, 0))

        self._build_chat_view(self.content)
        self._build_image_studio_view(self.content)
        self._build_training_view(self.content)
        self._build_settings_view(self.content)

    # ------------------------------------------------------------------
    # Vista: Chat AI (identica alla v1, con piccoli adattamenti)
    # ------------------------------------------------------------------
    def _build_chat_view(self, parent):
        self.chat_view = tk.Frame(parent, bg=BG)

        titlebar = tk.Frame(self.chat_view, bg=BG)
        titlebar.pack(fill="x", pady=(0, 12))
        self.chat_title = self.label(titlebar, self.t("chat_title"), 16, TEXT, True)
        self.chat_title.pack(side="left")
        self._tr(self.chat_title, "chat_title")
        self.engine_hint = self.label(titlebar, "Ollama", 9, MUTED)
        self.engine_hint.pack(side="right", pady=5)

        # Stile "ChatGPT": sfondo uniforme, nessun riquadro perimetrale sul contenitore
        # del testo, e ogni messaggio e' una bolla (frame incorporato) allineata a
        # destra (utente) o a sinistra (assistente), invece di testo semplice con
        # etichetta colorata.
        CHAT_BG = "#0e1526"
        self.CHAT_BG = CHAT_BG
        self.BUBBLE_USER = "#2f6fed"
        self.BUBBLE_ASSISTANT = PANEL2

        # IMPORTANTE per il layout: il composer (campo di scrittura + pulsanti) viene
        # impacchettato PRIMA e sul lato "bottom", cosi' riceve sempre lo spazio di cui
        # ha bisogno (altezza minima garantita) ed e' sempre visibile indipendentemente
        # dall'altezza della finestra. L'area dei messaggi (chat_frame), impacchettata
        # DOPO con expand=True, occupa tutto lo spazio restante: se la finestra e'
        # bassa si riduce lei, non il composer.
        composer = tk.Frame(self.chat_view, bg=PANEL, padx=12, pady=10)
        composer.pack(side="bottom", fill="x", pady=(12, 0))

        chat_hint_lbl = self.label(self.chat_view, self.t("ui2_013_invio_per_spedire_u2022_maiusc"),
                   8, MUTED)
        chat_hint_lbl.pack(side="bottom", anchor="w", pady=(6, 0))
        self._tr(chat_hint_lbl, "chat_hint")

        # --- barra allegati: file in attesa di invio col prossimo messaggio ---
        self.pending_attachments = []  # lista di dict: {"path", "kind", "name"}
        self.attachments_bar = tk.Frame(composer, bg=PANEL)
        self.attachments_bar.pack(fill="x", pady=(0, 8))

        input_row = tk.Frame(composer, bg=PANEL)
        input_row.pack(fill="x")
        attach_btn = self.styled_button(input_row, self.t("ui2_014_u0001f4ce"), self.pick_chat_attachments,
                           bg=PANEL2, font=("Helvetica", 12), padx=10, pady=10,
                           borderwidth=2)
        attach_btn.pack(side="left", padx=(0, 8), anchor="s")
        self._tt(attach_btn, self.t("tooltip_008"))
        self.input = tk.Text(composer, height=3, bg=PANEL2, fg=TEXT, insertbackground=TEXT,
                             wrap="word", relief="flat", padx=12, pady=10,
                             font=("Helvetica", 11))
        self.input.pack(in_=input_row, side="left", fill="both", expand=True)
        self.input.bind("<Return>", self.enter_send)
        self.input.bind("<Shift-Return>", lambda e: None)
        self.send_btn = self.styled_button(input_row, self.t("ui2_015_invia_u27a4"), self.send,
                                           bg=PURPLE, padx=18, pady=12, font=("Helvetica", 10, "bold"))
        self.send_btn.pack(side="right", padx=(10, 0), anchor="s")
        self._tt(self.send_btn, self.t("tooltip_009"))
        self._tr(self.send_btn, "send_btn")
        self.compare_btn = self.styled_button(input_row, self.t("ui2_016_u2696_ufe0f_confronta"), self.open_compare_window,
                                              bg=PANEL2, padx=12, pady=12, font=("Helvetica", 9, "bold"))
        self.compare_btn.pack(side="right", padx=(0, 8), anchor="s")
        self._tt(self.compare_btn, self.t("tooltip_010"))
        self._tr(self.compare_btn, "compare_btn")

        # Area messaggi: impacchettata per ultima cosi' riceve lo spazio rimanente
        # (expand=True) senza mai rubarlo al composer qui sopra.
        # Area sotto il composer: la chat occupa lo spazio a sinistra, e se
        # "Spiegami cosa sta succedendo" e' attivo compare anche un pannello
        # a destra con le spiegazioni passo per passo (vedi _build_explain_panel).
        chat_columns = tk.Frame(self.chat_view, bg=BG)
        chat_columns.pack(fill="both", expand=True)

        chat_frame = tk.Frame(chat_columns, bg=CHAT_BG, highlightthickness=0)
        chat_frame.pack(side="left", fill="both", expand=True)
        self.chat = tk.Text(chat_frame, bg=CHAT_BG, fg=TEXT, insertbackground=TEXT,
                            wrap="word", relief="flat", padx=24, pady=18, bd=0,
                            font=("Helvetica", 11), spacing1=4, spacing3=16,
                            state="disabled", cursor="arrow", highlightthickness=0)
        scroll = ttk.Scrollbar(chat_frame, command=self.chat.yview)
        self.chat.configure(yscrollcommand=scroll.set)
        self.chat.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.chat.tag_configure("muted", foreground=MUTED, font=("Helvetica", 9))
        # Un tag per riga vuota usato per separare le bolle, e due tag di
        # allineamento del paragrafo che contiene la bolla incorporata:
        # "right" per l'utente, "left" per l'assistente (il widget Text non ha un
        # vero right-align per i window, si ottiene con un tab enorme + giustifica).
        self.chat.tag_configure("align_right", justify="right")
        self.chat.tag_configure("align_left", justify="left")
        self.chat_bubble_photos = []  # mantiene i riferimenti alle eventuali miniature nelle bolle

        self._build_explain_panel(chat_columns)
        self._update_explain_panel_visibility()

    # ------------------------------------------------------------------
    # Vista: Image Studio
    # ------------------------------------------------------------------
    def _build_explain_panel(self, parent):
        """Pannello laterale didattico 'Spiegami cosa sta succedendo': mostra,
        passo per passo e in parole semplicissime, cosa fa l'app quando manda
        un messaggio al modello. Pensato per chi vuole capire come funziona
        un'intelligenza artificiale, non solo usarla."""
        self.explain_panel = tk.Frame(parent, bg=PANEL, width=320)
        self.explain_panel.pack_propagate(False)

        header = tk.Frame(self.explain_panel, bg=PANEL, padx=14, pady=12)
        header.pack(fill="x")
        self.label(header, self.t("ui2_017_u0001f4a1_spiegami_cosa_sta_s"), 11, PURPLE, True).pack(anchor="w")
        self.label(header,
                   self.t("ui2_018_qui_vedi_passo_per_passo_e_in"),
                   8, MUTED, wraplength=280).pack(anchor="w", pady=(4, 0))

        steps_outer = tk.Frame(self.explain_panel, bg=PANEL)
        steps_outer.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        steps_canvas = tk.Canvas(steps_outer, bg=PANEL, highlightthickness=0)
        steps_scroll = ttk.Scrollbar(steps_outer, command=steps_canvas.yview)
        self.explain_steps_frame = tk.Frame(steps_canvas, bg=PANEL)
        steps_window_id = steps_canvas.create_window((0, 0), window=self.explain_steps_frame, anchor="nw")
        self.explain_steps_frame.bind(
            "<Configure>", lambda e: steps_canvas.configure(scrollregion=steps_canvas.bbox("all")))
        steps_canvas.bind("<Configure>", lambda e: steps_canvas.itemconfigure(steps_window_id, width=e.width))
        steps_canvas.configure(yscrollcommand=steps_scroll.set)
        steps_canvas.pack(side="left", fill="both", expand=True)
        steps_scroll.pack(side="right", fill="y")
        self._bind_mousewheel_scroll(steps_canvas)
        self._explain_steps_canvas = steps_canvas

        self._explain_placeholder = self.label(
            self.explain_steps_frame,
            self.t("ui2_019_manda_un_messaggio_in_chat_qui"), 9, MUTED, wraplength=280)
        self._explain_placeholder.pack(anchor="w", pady=(4, 0))

    def _update_explain_panel_visibility(self):
        """Mostra o nasconde il pannello spiegazioni in base all'interruttore
        nelle Impostazioni, senza bisogno di ricreare la vista chat."""
        if self.explain_mode_enabled.get():
            self.explain_panel.pack(side="right", fill="y", padx=(12, 0))
        else:
            self.explain_panel.pack_forget()

    def _explain_clear(self):
        """Svuota il pannello spiegazioni per iniziare un nuovo 'racconto'
        quando l'utente manda un nuovo messaggio."""
        for child in self.explain_steps_frame.winfo_children():
            child.destroy()

    def _explain(self, emoji, text):
        """Aggiunge un passo alla spiegazione corrente (una riga con icona).
        Non fa nulla se il pannello e' disattivato, cosi' si puo' chiamare
        ovunque nel flusso senza controllare ogni volta l'interruttore."""
        if not self.explain_mode_enabled.get():
            return
        row = tk.Frame(self.explain_steps_frame, bg=PANEL2, padx=10, pady=8)
        row.pack(fill="x", pady=(0, 6))
        self.label(row, f"{emoji}  {text}", 9, TEXT, wraplength=260).pack(anchor="w")
        # Scorre automaticamente in fondo, cosi' l'ultimo passo e' sempre visibile.
        self.explain_steps_frame.update_idletasks()
        self._explain_steps_canvas.yview_moveto(1.0)

    # ------------------------------------------------------------------
    # Vista: Image Studio
    # ------------------------------------------------------------------
    def _build_image_studio_view(self, parent):
        self.image_view = tk.Frame(parent, bg=BG)

        titlebar = tk.Frame(self.image_view, bg=BG)
        titlebar.pack(fill="x", pady=(0, 12))
        image_studio_title_lbl = self.label(titlebar, self.t("image_studio_title"), 16, TEXT, True)
        image_studio_title_lbl.pack(side="left")
        self._tr(image_studio_title_lbl, "image_studio_title")
        self.image_status = self.label(titlebar, "", 9, MUTED)
        self.image_status.pack(side="right", pady=5)
        self.image_spinner = self.label(titlebar, "", 13, PURPLE, True)
        self.image_spinner.pack(side="right", padx=(0, 10), pady=5)
        self.image_progress = ttk.Progressbar(titlebar, orient="horizontal",
                                              mode="determinate", maximum=100, length=140)
        self.image_progress.pack(side="right", padx=(0, 10), pady=5)
        self.image_progress_pct = self.label(titlebar, "", 9, MUTED)
        self.image_progress_pct.pack(side="right", padx=(0, 6), pady=5)
        self._spinner_job = None
        self._spinner_frames = ["\u25f7", "\u25f6", "\u25f5", "\u25f4"]  # quadrante che gira, effetto "clessidra/rotella"
        self._spinner_idx = 0

        columns = tk.Frame(self.image_view, bg=BG)
        columns.pack(fill="both", expand=True)

        # --- colonna sinistra: pannello di creazione (scrollabile con la rotella del mouse,
        # perche' con tutte le sezioni (prompt, immagine di riferimento, motore, provider,
        # formato, numero immagini, risoluzione, genera) il contenuto puo' superare l'altezza
        # disponibile sullo schermo) ---
        panel_outer = tk.Frame(columns, bg=PANEL, width=420)
        panel_outer.pack(side="left", fill="y")
        panel_outer.pack_propagate(False)

        panel_canvas = tk.Canvas(panel_outer, bg=PANEL, highlightthickness=0)
        panel_scroll = ttk.Scrollbar(panel_outer, command=panel_canvas.yview)
        panel = tk.Frame(panel_canvas, bg=PANEL, padx=16, pady=16)
        panel_window_id = panel_canvas.create_window((0, 0), window=panel, anchor="nw")
        panel.bind("<Configure>", lambda e: panel_canvas.configure(scrollregion=panel_canvas.bbox("all")))
        panel_canvas.bind("<Configure>", lambda e: panel_canvas.itemconfigure(panel_window_id, width=e.width))
        panel_canvas.configure(yscrollcommand=panel_scroll.set)
        panel_canvas.pack(side="left", fill="both", expand=True)
        panel_scroll.pack(side="right", fill="y")
        self._bind_mousewheel_scroll(panel_canvas)

        self.label(panel, self.t("ui2_020_crea_una_nuova_immagine"), 10, PURPLE, True).pack(anchor="w")
        self.label(panel, self.t("ui2_021_descrivi_l_immagine_che_vuoi_r"), 9, MUTED).pack(anchor="w", pady=(12, 4))
        self.prompt_box = tk.Text(panel, height=5, bg=PANEL2, fg=TEXT, insertbackground=TEXT,
                                  wrap="word", relief="flat", padx=10, pady=8, font=("Helvetica", 10))
        self.prompt_box.pack(fill="x")
        self.prompt_box.insert("1.0", "Un castello medievale immerso in una foresta, "
                                        "illuminato dalla luna, stile cinematografico realistico...")
        self.prompt_box.bind("<FocusIn>", self._clear_prompt_placeholder)
        self._tt(self.prompt_box, self.t("tooltip_011"))

        trained_tag_row = tk.Frame(panel, bg=PANEL)
        trained_tag_row.pack(fill="x", pady=(6, 0))
        self.label(trained_tag_row, self.t("ui2_022_soggetto_stile_addestrato"), 8, MUTED).pack(anchor="w")
        trained_tag_controls = tk.Frame(trained_tag_row, bg=PANEL)
        trained_tag_controls.pack(fill="x", pady=(4, 0))
        self.trained_tag_choice = tk.StringVar(value="")
        self.trained_tag_menu = ttk.Combobox(trained_tag_controls, textvariable=self.trained_tag_choice,
                                             state="readonly", font=("Helvetica", 8))
        self.trained_tag_menu.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self._tt(self.trained_tag_menu, self.t("tooltip_012"))
        insert_tag_btn = self.styled_button(trained_tag_controls, self.t("ui2_023_inserisci_nel_prompt"), self.insert_trained_tag_in_prompt,
                           bg=PANEL2, font=("Helvetica", 8), padx=8, pady=4,
                           borderwidth=1)
        insert_tag_btn.pack(side="left", fill="x")
        self._tt(insert_tag_btn, self.t("tooltip_013"))
        self._refresh_trained_tag_menu()

        DEFAULT_ANATOMY_NEGATIVE_PROMPT = (
            "mani deformi, dita in piu', dita mancanti, dita fuse, arti distorti, "
            "proporzioni scorrette, volto deformato, occhi asimmetrici, anatomia errata, "
            "bassa qualita', sfocato"
        )
        self.auto_anatomy_negative = tk.BooleanVar(
            value=get_setting("auto_anatomy_negative", "1") == "1")
        anatomy_check = tk.Checkbutton(
            panel, text=self.t("ui2_024_correggi_automaticamente_mani"),
            variable=self.auto_anatomy_negative, onvalue=True, offvalue=False,
            command=lambda: set_setting("auto_anatomy_negative", "1" if self.auto_anatomy_negative.get() else "0"),
            bg=PANEL, fg=MUTED, selectcolor=PANEL2, activebackground=PANEL,
            activeforeground=TEXT, highlightthickness=0, bd=0,
            font=("Helvetica", 8), anchor="w", justify="left", wraplength=220,
        )
        anatomy_check.pack(fill="x", pady=(10, 4))
        self._tt(anatomy_check, self.t("tooltip_014"))
        self.label(panel, self.t("ui2_025_negative_prompt_cosa_evitare_n"),
                   8, MUTED, wraplength=380).pack(anchor="w", pady=(2, 2))
        self.negative_prompt_box = tk.Text(panel, height=2, bg=PANEL2, fg=TEXT, insertbackground=TEXT,
                                           wrap="word", relief="flat", padx=10, pady=6, font=("Helvetica", 9))
        self.negative_prompt_box.insert("1.0", get_setting("negative_prompt_text", DEFAULT_ANATOMY_NEGATIVE_PROMPT))
        self.negative_prompt_box.pack(fill="x")
        self._tt(self.negative_prompt_box, self.t("tooltip_015"))
        self._default_anatomy_negative_prompt = DEFAULT_ANATOMY_NEGATIVE_PROMPT
        self.negative_prompt_box.bind(
            "<FocusOut>", lambda e: set_setting("negative_prompt_text", self.negative_prompt_box.get("1.0", "end").strip()))

        self.label(panel, self.t("ui2_026_immagine_di_riferimento_opzion"), 9, MUTED, True).pack(anchor="w", pady=(16, 6))
        self.label(panel, self.t("ui2_027_carica_un_immagine_per_prender"), 8, MUTED, False).pack(anchor="w")
        reference_row = tk.Frame(panel, bg=PANEL)
        reference_row.pack(fill="x", pady=(8, 0))
        self.reference_thumb_label = tk.Label(reference_row, bg=PANEL2, width=10, height=5,
                                              text=self.t("ui2_028_nessuna_immagine"), fg=MUTED, font=("Helvetica", 8))
        self.reference_thumb_label.pack(side="left", padx=(0, 8))
        reference_buttons_col = tk.Frame(reference_row, bg=PANEL)
        reference_buttons_col.pack(side="left", fill="x", expand=True)
        load_ref_btn = self.styled_button(reference_buttons_col, self.t("ui2_029_carica_immagine_u2026"), self.load_reference_image,
                           bg=PURPLE, font=("Helvetica", 8, "bold"), padx=8, pady=6,
                           borderwidth=2)
        load_ref_btn.pack(fill="x")
        self._tt(load_ref_btn, self.t("tooltip_016"))
        clear_ref_btn = self.styled_button(reference_buttons_col, self.t("ui2_030_rimuovi_riferimento"), self.clear_reference_image,
                           bg=PANEL2, font=("Helvetica", 8), padx=8, pady=6,
                           borderwidth=2)
        clear_ref_btn.pack(fill="x", pady=(5, 0))
        self._tt(clear_ref_btn, self.t("tooltip_017"))
        self.label(panel, self.t("ui2_031_strength_solo_con_immagine_di"),
                   8, MUTED, wraplength=380).pack(anchor="w", pady=(8, 2))
        self.reference_strength = tk.DoubleVar(value=0.6)
        strength_scale = tk.Scale(panel, from_=0.1, to=0.9, resolution=0.05, orient="horizontal",
                                  variable=self.reference_strength, bg=PANEL, fg=TEXT,
                                  troughcolor=PANEL2, highlightthickness=0, bd=0,
                                  activebackground=PURPLE, font=("Helvetica", 8))
        strength_scale.pack(fill="x")

        self.fast_img2img = tk.BooleanVar(value=get_setting("fast_img2img", "1") == "1")
        fast_check = tk.Checkbutton(
            panel, text=self.t("ui2_032_modalita_rapida_solo_motore_lo"),
            variable=self.fast_img2img, onvalue=True, offvalue=False,
            command=lambda: set_setting("fast_img2img", "1" if self.fast_img2img.get() else "0"),
            bg=PANEL, fg=MUTED, selectcolor=PANEL2, activebackground=PANEL,
            activeforeground=TEXT, highlightthickness=0, bd=0,
            font=("Helvetica", 8), anchor="w", justify="left", wraplength=220,
        )
        fast_check.pack(fill="x", pady=(6, 0))

        self.label(panel, self.t("ui2_033_step_di_diffusione_solo_motore"),
                   8, MUTED, wraplength=380).pack(anchor="w", pady=(10, 2))
        self.diffusion_steps = tk.IntVar(value=int(get_setting("diffusion_steps", "28")))
        steps_scale = tk.Scale(panel, from_=8, to=50, resolution=1, orient="horizontal",
                               variable=self.diffusion_steps, bg=PANEL, fg=TEXT,
                               troughcolor=PANEL2, highlightthickness=0, bd=0,
                               activebackground=PURPLE, font=("Helvetica", 8),
                               command=lambda v: set_setting("diffusion_steps", str(int(float(v)))))
        steps_scale.pack(fill="x")

        self.label(panel, self.t("ui2_034_motore_di_generazione"), 9, MUTED, True).pack(anchor="w", pady=(16, 6))
        engine_row = tk.Frame(panel, bg=PANEL)
        engine_row.pack(fill="x")
        self.img_local_btn = self.styled_button(engine_row, self.t("ui2_035_locale_mac_m1"), lambda: self.set_image_engine("locale"),
                                                bg=PANEL2, justify="left", padx=10, pady=10,
                                                font=("Helvetica", 9, "bold"))
        self.img_local_btn.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self._tt(self.img_local_btn, self.t("tooltip_018"))
        self.img_online_btn = self.styled_button(engine_row, self.t("ui2_036_online_api_esterna"), lambda: self.set_image_engine("online"),
                                                 bg=PANEL2, justify="left", padx=10, pady=10,
                                                 font=("Helvetica", 9, "bold"))
        self.img_online_btn.pack(side="left", fill="x", expand=True, padx=(5, 0))
        self._tt(self.img_online_btn, self.t("tooltip_019"))

        self.label(panel, self.t("ui2_037_provider_online"), 9, MUTED, True).pack(anchor="w", pady=(16, 6))
        provider_row = tk.Frame(panel, bg=PANEL)
        provider_row.pack(fill="x")
        self.provider_openai_btn = self.styled_button(provider_row, "OpenAI", lambda: self.set_image_provider("openai"),
                                                       bg=PANEL2, padx=8, pady=8, font=("Helvetica", 9, "bold"))
        self.provider_openai_btn.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self._tt(self.provider_openai_btn, self.t("tooltip_020"))
        self.provider_stability_btn = self.styled_button(provider_row, "Stability AI", lambda: self.set_image_provider("stability"),
                                                          bg=PANEL2, padx=8, pady=8, font=("Helvetica", 9, "bold"))
        self.provider_stability_btn.pack(side="left", fill="x", expand=True, padx=(5, 0))
        self._tt(self.provider_stability_btn, self.t("tooltip_021"))
        self.label(panel, self.t("ui2_040_entrambi_i_provider_sono_selez"),
                   8, MUTED, wraplength=380).pack(anchor="w", pady=(6, 0))

        self.label(panel, self.t("ui2_041_formato_immagine"), 9, MUTED, True).pack(anchor="w", pady=(16, 6))
        format_row = tk.Frame(panel, bg=PANEL)
        format_row.pack(fill="x")
        self.format_buttons = {}
        for fmt, caption in (("1:1", self.t("fmt_square")), ("16:9", self.t("fmt_horizontal")), ("9:16", self.t("fmt_vertical"))):
            b = self.styled_button(format_row, f"{fmt}\n{caption}", lambda f=fmt: self.set_image_format(f),
                                   bg=PANEL2, justify="left", padx=6, pady=8, font=("Helvetica", 9, "bold"))
            b.pack(side="left", fill="x", expand=True, padx=3)
            self.format_buttons[fmt] = b
            self._tt(b, f"Imposta il formato immagine su {caption} ({fmt}).")

        self.label(panel, self.t("ui2_042_numero_di_immagini"), 9, MUTED, True).pack(anchor="w", pady=(16, 6))
        count_row = tk.Frame(panel, bg=PANEL)
        count_row.pack(fill="x")
        self.count_buttons = {}
        for n in (1, 2, 4):
            b = self.styled_button(count_row, str(n), lambda n=n: self.set_image_count(n),
                                   bg=PANEL2, padx=10, pady=8, font=("Helvetica", 9, "bold"))
            b.pack(side="left", fill="x", expand=True, padx=3)
            self.count_buttons[n] = b
            self._tt(b, f"Genera {n} immagin{'e' if n == 1 else 'i'} per ogni richiesta.")

        self.label(panel, self.t("ui2_043_risoluzione_immagine"), 9, MUTED, True).pack(anchor="w", pady=(16, 6))
        self.label(panel, self.t("ui2_044_preset_rapido_usato_se_larghez"),
                   8, MUTED, wraplength=380).pack(anchor="w")
        resolution_row = tk.Frame(panel, bg=PANEL)
        resolution_row.pack(fill="x", pady=(4, 0))
        self.resolution_buttons = {}
        for preset, caption in (("bassa", self.t("res_low") + "\n512px"), ("media", self.t("res_medium") + "\n768px"), ("alta", self.t("res_high") + "\n1024px")):
            b = self.styled_button(resolution_row, caption, lambda p=preset: self.set_resolution_preset(p),
                                   bg=PANEL2, justify="left", padx=6, pady=8, font=("Helvetica", 9, "bold"))
            b.pack(side="left", fill="x", expand=True, padx=3)
            self.resolution_buttons[preset] = b
            self._tt(b, f"Imposta la risoluzione predefinita su {caption.replace(chr(10), ' ')}.")

        self.label(panel, self.t("ui2_045_oppure_imposta_larghezza_altez"),
                   8, MUTED, wraplength=380).pack(anchor="w", pady=(10, 4))
        custom_res_row = tk.Frame(panel, bg=PANEL)
        custom_res_row.pack(fill="x")
        self.custom_width = tk.StringVar(value="")
        self.custom_height = tk.StringVar(value="")
        width_entry = tk.Entry(custom_res_row, textvariable=self.custom_width, bg=PANEL2, fg=TEXT,
                               insertbackground=TEXT, relief="flat", width=8, justify="center")
        width_entry.pack(side="left", fill="x", expand=True, ipady=6)
        self._tt(width_entry, self.t("tooltip_022"))
        self.label(custom_res_row, self.t("ui2_046_u00d7"), 10, MUTED).pack(side="left", padx=6)
        height_entry = tk.Entry(custom_res_row, textvariable=self.custom_height, bg=PANEL2, fg=TEXT,
                                insertbackground=TEXT, relief="flat", width=8, justify="center")
        height_entry.pack(side="left", fill="x", expand=True, ipady=6)
        self._tt(height_entry, self.t("tooltip_023"))
        width_entry.bind("<KeyRelease>", lambda e: self.update_image_studio_ui())
        height_entry.bind("<KeyRelease>", lambda e: self.update_image_studio_ui())
        clear_res_btn = self.styled_button(panel, self.t("ui2_047_pulisci_dimensioni_manuali"), self.clear_custom_resolution,
                           bg=PANEL2, font=("Helvetica", 8), padx=8, pady=5,
                           borderwidth=2)
        clear_res_btn.pack(anchor="w", pady=(6, 0))
        self._tt(clear_res_btn, self.t("tooltip_024"))

        self.generate_btn = self.styled_button(panel, self.t("ui2_048_genera_immagini_u2728"), self.generate_images,
                                               bg=PURPLE, padx=14, pady=12, font=("Helvetica", 10, "bold"))
        self.generate_btn.pack(fill="x", pady=(18, 6))
        self._tt(self.generate_btn, self.t("tooltip_025"))
        self.label(panel,
                   self.t("ui2_049_nota_memoria_su_8_gb_di_ram_ch"),
                   8, MUTED, wraplength=380).pack(anchor="w")

        # --- colonna destra: galleria / anteprima ---
        gallery_wrap = tk.Frame(columns, bg=BG)
        gallery_wrap.pack(side="left", fill="both", expand=True, padx=(16, 0))
        self.label(gallery_wrap, self.t("ui2_050_galleria_delle_creazioni"), 12, TEXT, True).pack(anchor="w", pady=(0, 10))

        gallery_frame = tk.Frame(gallery_wrap, bg=PANEL, highlightthickness=1, highlightbackground="#263554")
        gallery_frame.pack(fill="both", expand=True)
        # Riga col canvas + scrollbar verticale, e scrollbar orizzontale sotto:
        # in alcune lingue le celle (miniatura + testo tradotto) possono essere
        # leggermente piu' larghe, e su finestre piu' piccole la terza colonna
        # puo' uscire dall'area visibile. Lo scroll orizzontale la rende
        # comunque raggiungibile, invece di tagliarla fuori senza via d'uscita.
        gallery_row = tk.Frame(gallery_frame, bg=PANEL)
        gallery_row.pack(fill="both", expand=True)
        canvas = tk.Canvas(gallery_row, bg=PANEL, highlightthickness=0)
        gscroll = ttk.Scrollbar(gallery_row, command=canvas.yview)
        gscroll_h = ttk.Scrollbar(gallery_frame, orient="horizontal", command=canvas.xview)
        self.gallery_grid = tk.Frame(canvas, bg=PANEL)
        self.gallery_grid.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.gallery_grid, anchor="nw")
        canvas.configure(yscrollcommand=gscroll.set, xscrollcommand=gscroll_h.set)
        canvas.pack(side="left", fill="both", expand=True)
        gscroll.pack(side="right", fill="y")
        gscroll_h.pack(fill="x", side="bottom")
        self.gallery_canvas = canvas
        self._bind_mousewheel_scroll(canvas)
        self._bind_horizontal_scroll(canvas)

        self.load_gallery()

    def _clear_prompt_placeholder(self, event):
        if self.prompt_box.get("1.0", "end").strip().startswith("Un castello medievale"):
            self.prompt_box.delete("1.0", "end")

    def load_reference_image(self):
        """Apre un selettore file per caricare un'immagine da usare come riferimento:
        la generazione successiva "prendera' spunto" da questa immagine (modalita'
        image-to-image), sia con il motore locale che con quello online."""
        if Image is None:
            messagebox.showerror(APP_NAME, self.t("msg_pillow_unavailable"))
            return
        path = filedialog.askopenfilename(
            title="Scegli un'immagine di riferimento",
            filetypes=[("Immagini", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Tutti i file", "*.*")],
        )
        if not path:
            return
        try:
            with Image.open(path) as im:
                self.reference_image = im.convert("RGB").copy()
        except Exception as e:
            messagebox.showerror(APP_NAME, self.t("msg_load_image_failed").format(e=e))
            return

        self.reference_image_path = path
        thumb = self.reference_image.copy()
        thumb.thumbnail((90, 90))
        self.reference_thumb_photo = ImageTk.PhotoImage(thumb)
        self.reference_thumb_label.configure(image=self.reference_thumb_photo, text="", width=90, height=90)
        self.image_status.configure(
            text=f"Immagine di riferimento caricata: {os.path.basename(path)}. "
                 f"La generazione prendera' spunto da questa immagine.")

    def clear_reference_image(self):
        """Rimuove l'immagine di riferimento: la generazione successiva torna
        a essere normale (solo testo, senza partire da un'immagine esistente)."""
        self.reference_image = None
        self.reference_image_path = None
        self.reference_thumb_photo = None
        self.reference_thumb_label.configure(image="", text=self.t("ui2_028_nessuna_immagine"), width=10, height=5)
        self.image_status.configure(text="Immagine di riferimento rimossa.")

    def _bind_mousewheel_scroll(self, canvas):
        """Abilita lo scroll con la rotellina del mouse su un Canvas scrollabile
        (usato sia per la galleria delle creazioni sia per il pannello di creazione,
        quando il suo contenuto supera l'altezza disponibile sullo schermo).
        Il binding e' attivo solo mentre il puntatore e' sopra l'area del canvas
        (bind/unbind su <Enter>/<Leave>), cosi' non interferisce con lo scroll di
        altri widget (es. la chat o il campo del prompt) quando il mouse e' altrove.
        Gestisce sia macOS/Windows (<MouseWheel>) sia Linux (<Button-4>/<Button-5>)."""

        def on_mousewheel(event):
            if event.num == 4:          # Linux: rotella verso l'alto
                canvas.yview_scroll(-3, "units")
            elif event.num == 5:        # Linux: rotella verso il basso
                canvas.yview_scroll(3, "units")
            else:                       # macOS / Windows: event.delta
                step = -1 if event.delta > 0 else 1
                canvas.yview_scroll(step * 3, "units")

        def bind_wheel(event):
            canvas.bind_all("<MouseWheel>", on_mousewheel)
            canvas.bind_all("<Button-4>", on_mousewheel)
            canvas.bind_all("<Button-5>", on_mousewheel)

        def unbind_wheel(event):
            canvas.unbind_all("<MouseWheel>")
            canvas.unbind_all("<Button-4>")
            canvas.unbind_all("<Button-5>")

        canvas.bind("<Enter>", bind_wheel)
        canvas.bind("<Leave>", unbind_wheel)

    def _bind_horizontal_scroll(self, canvas):
        """Abilita lo scroll ORIZZONTALE con Maiusc+rotellina (convenzione
        standard su macOS/Windows) e con lo swipe laterale del trackpad, sul
        Canvas passato. Usato dalla galleria di Image Studio: a schermo
        piccolo, o con testo tradotto piu' lungo che allarga leggermente le
        celle, la terza colonna di immagini puo' superare la larghezza
        visibile. Con questo + la scrollbar orizzontale sotto la galleria,
        resta sempre raggiungibile invece di restare tagliata fuori."""

        def on_shift_mousewheel(event):
            if event.num == 4:
                canvas.xview_scroll(-3, "units")
            elif event.num == 5:
                canvas.xview_scroll(3, "units")
            else:
                step = -1 if event.delta > 0 else 1
                canvas.xview_scroll(step * 3, "units")

        def bind_wheel(event):
            canvas.bind_all("<Shift-MouseWheel>", on_shift_mousewheel)
            canvas.bind_all("<Shift-Button-4>", on_shift_mousewheel)
            canvas.bind_all("<Shift-Button-5>", on_shift_mousewheel)

        def unbind_wheel(event):
            canvas.unbind_all("<Shift-MouseWheel>")
            canvas.unbind_all("<Shift-Button-4>")
            canvas.unbind_all("<Shift-Button-5>")

        canvas.bind("<Enter>", bind_wheel, add="+")
        canvas.bind("<Leave>", unbind_wheel, add="+")

    # ------------------------------------------------------------------
    # Vista: Addestramento AI (Textual Inversion guidata, senza Terminale)
    # ------------------------------------------------------------------
    def _build_training_view(self, parent):
        self.training_view = tk.Frame(parent, bg=BG)

        titlebar = tk.Frame(self.training_view, bg=BG)
        titlebar.pack(fill="x", pady=(0, 12))
        training_title_lbl = self.label(titlebar, self.t("training_title"), 16, TEXT, True)
        training_title_lbl.pack(side="left")
        self._tr(training_title_lbl, "training_title")
        self.training_status = self.label(titlebar, "", 9, MUTED)
        self.training_status.pack(side="right", pady=5)

        outer = tk.Frame(self.training_view, bg=BG)
        outer.pack(fill="both", expand=True)

        # --- colonna sinistra: nuovo addestramento (scrollabile come Image Studio) ---
        panel_outer = tk.Frame(outer, bg=PANEL, width=520)
        panel_outer.pack(side="left", fill="y")
        panel_outer.pack_propagate(False)

        panel_canvas = tk.Canvas(panel_outer, bg=PANEL, highlightthickness=0)
        panel_scroll = ttk.Scrollbar(panel_outer, command=panel_canvas.yview)
        panel = tk.Frame(panel_canvas, bg=PANEL, padx=16, pady=16)
        panel_window_id = panel_canvas.create_window((0, 0), window=panel, anchor="nw")
        panel.bind("<Configure>", lambda e: panel_canvas.configure(scrollregion=panel_canvas.bbox("all")))
        panel_canvas.bind("<Configure>", lambda e: panel_canvas.itemconfigure(panel_window_id, width=e.width))
        panel_canvas.configure(yscrollcommand=panel_scroll.set)
        panel_canvas.pack(side="left", fill="both", expand=True)
        panel_scroll.pack(side="right", fill="y")
        self._bind_mousewheel_scroll(panel_canvas)

        self.label(panel, self.t("ui2_051_insegna_un_soggetto_o_uno_stil"), 10, PURPLE, True).pack(anchor="w")
        self.label(panel,
                   self.t("ui2_052_carica_alcune_immagini_dello_s"),
                   8, MUTED, wraplength=470).pack(anchor="w", pady=(8, 14))

        self.label(panel, self.t("ui2_053_nome_del_soggetto_stile_solo_l"),
                   9, MUTED, True).pack(anchor="w")
        self.training_concept_name = tk.StringVar(value="")
        name_entry = tk.Entry(panel, textvariable=self.training_concept_name, bg=PANEL2, fg=TEXT,
                              insertbackground=TEXT, relief="flat", font=("Helvetica", 10))
        name_entry.pack(fill="x", ipady=7, pady=(6, 14))
        self._tt(name_entry, self.t("tooltip_026"))

        self.label(panel, self.t("ui2_054_immagini_di_esempio"), 9, MUTED, True).pack(anchor="w", pady=(0, 6))
        self.label(panel,
                   f"Minimo {image_engine.TRAINING_LIMITS['min_images']}, "
                   f"massimo {image_engine.TRAINING_LIMITS['max_images']} immagini "
                   "(limite impostato per restare gestibile su Mac M1 8GB).",
                   8, MUTED, wraplength=470).pack(anchor="w")
        self.training_image_paths = []
        self.training_thumb_photos = []  # mantiene i riferimenti PhotoImage (altrimenti il GC li elimina)
        self.training_images_label = self.label(panel, self.t("ui2_055_nessuna_immagine_selezionata"), 9, MUTED)
        self.training_images_label.pack(anchor="w", pady=(8, 6))
        pick_images_btn = self.styled_button(panel, self.t("ui2_056_scegli_immagini_u2026"), self.pick_training_images,
                           bg=PURPLE, font=("Helvetica", 9, "bold"), padx=10, pady=8,
                           borderwidth=2)
        pick_images_btn.pack(fill="x")
        self._tt(pick_images_btn, self.t("tooltip_027"))
        self.training_thumbs_grid = tk.Frame(panel, bg=PANEL)
        self.training_thumbs_grid.pack(fill="x", pady=(10, 0))

        self.label(panel, self.t("ui2_057_step_di_addestramento"), 9, MUTED, True).pack(anchor="w", pady=(16, 2))
        self.label(panel,
                   self.t("ui2_058_piu_step_risultato_piu_fedele") +
                   f"Limite: {image_engine.TRAINING_LIMITS['min_steps']}\u2013"
                   f"{image_engine.TRAINING_LIMITS['max_steps']} "
                   f"(predefinito {image_engine.TRAINING_LIMITS['default_steps']}, prudente per 8GB di RAM).",
                   8, MUTED, wraplength=470).pack(anchor="w", pady=(2, 4))
        self.training_steps = tk.IntVar(value=image_engine.TRAINING_LIMITS["default_steps"])
        training_steps_scale = tk.Scale(
            panel, from_=image_engine.TRAINING_LIMITS["min_steps"],
            to=image_engine.TRAINING_LIMITS["max_steps"], resolution=50, orient="horizontal",
            variable=self.training_steps, bg=PANEL, fg=TEXT, troughcolor=PANEL2,
            highlightthickness=0, bd=0, activebackground=PURPLE, font=("Helvetica", 8))
        training_steps_scale.pack(fill="x")
        self._tt(training_steps_scale, self.t("tooltip_028"))

        self.label(panel, self.t("ui2_059_risoluzione_di_addestramento"), 9, MUTED, True).pack(anchor="w", pady=(16, 2))
        self.label(panel,
                   self.t("ui2_060_piu_bassa_molto_piu_leggera_in"),
                   8, MUTED, wraplength=470).pack(anchor="w", pady=(2, 6))
        self.training_resolution_preset = tk.StringVar(
            value=get_setting("training_resolution_preset", "bassa"))
        training_res_row = tk.Frame(panel, bg=PANEL)
        training_res_row.pack(fill="x")
        self.training_resolution_buttons = {}
        for preset, caption in (("minima", self.t("res_minimal") + "\n192px"), ("bassa", self.t("res_low") + "\n256px"),
                                ("media", self.t("res_medium") + "\n384px"), ("alta", self.t("res_high") + "\n512px")):
            b = self.styled_button(
                training_res_row, caption, lambda p=preset: self.set_training_resolution_preset(p),
                bg=PANEL2, justify="left", padx=6, pady=8, font=("Helvetica", 9, "bold"))
            b.pack(side="left", fill="x", expand=True, padx=3)
            self.training_resolution_buttons[preset] = b
            self._tt(b, f"Addestra a risoluzione {caption.replace(chr(10), ' ')}: piu' bassa, meno memoria usata.")
        self.label(panel,
                   self.t("ui2_061_consiglio_su_mac_m1_8gb_parti"),
                   8, MUTED, wraplength=470).pack(anchor="w", pady=(6, 0))
        self._update_training_resolution_buttons()

        self.label(panel,
                   self.t("ui2_062_nota_l_addestramento_usa_il_mo"),
                   8, MUTED, wraplength=470).pack(anchor="w", pady=(14, 10))

        self.train_btn = self.styled_button(panel, self.t("ui2_063_avvia_addestramento"), self.start_training,
                                            bg=GREEN, padx=14, pady=12, font=("Helvetica", 10, "bold"))
        self.train_btn.pack(fill="x")
        self._tt(self.train_btn, self.t("tooltip_029"))
        progress_row = tk.Frame(panel, bg=PANEL)
        progress_row.pack(fill="x", pady=(10, 0))
        self.training_progress = ttk.Progressbar(progress_row, orient="horizontal",
                                                  mode="determinate", maximum=100)
        self.training_progress.pack(side="left", fill="x", expand=True)
        self.training_progress_pct = self.label(progress_row, "", 9, MUTED)
        self.training_progress_pct.pack(side="left", padx=(10, 0))
        self.training_spinner = self.label(panel, "", 9, MUTED)
        self.training_spinner.pack(anchor="w", pady=(8, 0))
        self.training_loss_label = self.label(panel, "", 9, MUTED)
        self.training_loss_label.pack(anchor="w", pady=(4, 0))

        # --- colonna destra: concetti gia' addestrati ---
        right = tk.Frame(outer, bg=BG, padx=18)
        right.pack(side="left", fill="both", expand=True)
        self.label(right, self.t("ui2_064_i_tuoi_soggetti_stili_addestra"), 10, PURPLE, True).pack(anchor="w", pady=(0, 10))
        self.label(right,
                   self.t("ui2_065_usa_la_parola_tra_parentesi_an"),
                   9, MUTED, wraplength=470).pack(anchor="w", pady=(0, 12))
        self.trained_concepts_list = tk.Frame(right, bg=BG)
        self.trained_concepts_list.pack(fill="both", expand=True)

    def set_training_resolution_preset(self, preset):
        self.training_resolution_preset.set(preset)
        set_setting("training_resolution_preset", preset)
        self._update_training_resolution_buttons()

    def _update_training_resolution_buttons(self):
        current = self.training_resolution_preset.get()
        for preset, btn in self.training_resolution_buttons.items():
            self.set_button_selected(btn, preset == current)

    def pick_training_images(self):
        if Image is None or ImageTk is None:
            messagebox.showerror(APP_NAME, self.t("msg_pillow_unavailable"))
            return
        paths = filedialog.askopenfilenames(
            title="Scegli le immagini di esempio",
            filetypes=[("Immagini", "*.png *.jpg *.jpeg *.webp *.bmp")])
        if not paths:
            return
        max_images = image_engine.TRAINING_LIMITS["max_images"]
        combined = self.training_image_paths + [p for p in paths if p not in self.training_image_paths]
        if len(combined) > max_images:
            messagebox.showwarning(
                APP_NAME, self.t("msg_max_images_training").format(max_images=max_images))
            combined = combined[:max_images]
        self.training_image_paths = combined
        self._refresh_training_thumbnails()

    def remove_training_image(self, path):
        self.training_image_paths = [p for p in self.training_image_paths if p != path]
        self._refresh_training_thumbnails()

    def _refresh_training_thumbnails(self):
        for child in self.training_thumbs_grid.winfo_children():
            child.destroy()
        self.training_thumb_photos = []

        n = len(self.training_image_paths)
        if n == 0:
            self.training_images_label.configure(text=self.t("ui2_055_nessuna_immagine_selezionata"))
            return
        self.training_images_label.configure(text=f"{n} immagini selezionate")

        cols = 4
        for i, path in enumerate(self.training_image_paths):
            cell = tk.Frame(self.training_thumbs_grid, bg=PANEL)
            cell.grid(row=i // cols, column=i % cols, padx=4, pady=4)
            try:
                with Image.open(path) as im:
                    thumb = im.convert("RGB").copy()
                thumb.thumbnail((70, 70))
                photo = ImageTk.PhotoImage(thumb)
            except Exception:
                photo = None
            self.training_thumb_photos.append(photo)
            thumb_label = tk.Label(cell, image=photo, bg=PANEL2, width=70, height=70,
                                   text="" if photo else "Errore", fg=MUTED, font=("Helvetica", 7))
            thumb_label.pack()
            remove_thumb_btn = self.styled_button(cell, self.t("ui2_066_u2715"), lambda p=path: self.remove_training_image(p),
                               bg=PANEL2, font=("Helvetica", 7, "bold"), padx=4, pady=2,
                               borderwidth=1)
            remove_thumb_btn.pack(fill="x", pady=(2, 0))
            self._tt(remove_thumb_btn, self.t("tooltip_030"))

    def start_training(self):
        if self.busy:
            messagebox.showinfo(APP_NAME, self.t("msg_wait_operation"))
            return
        if self._check_demo_lock():
            self._show_demo_expired_dialog()
            return
        concept_name = self.training_concept_name.get().strip()
        if not concept_name:
            messagebox.showwarning(APP_NAME, self.t("msg_choose_concept_name"))
            return
        if not self.training_image_paths:
            messagebox.showwarning(APP_NAME, self.t("msg_select_sample_images"))
            return
        if not messagebox.askyesno(
                APP_NAME,
                f"L'addestramento di '{concept_name}' occupera' il Mac per diversi minuti "
                "(anche oltre un'ora) usando il motore locale. Continuare?"):
            return

        self.busy = True
        self.train_btn.configure(state="disabled", text="Addestramento in corso\u2026")
        self.training_status.configure(text="Avvio addestramento\u2026")
        steps = self.training_steps.get()
        image_paths = list(self.training_image_paths)
        resolution = image_engine.TRAINING_RESOLUTION_PRESETS.get(
            self.training_resolution_preset.get(), 256)
        threading.Thread(target=self._training_worker,
                         args=(concept_name, image_paths, steps, resolution),
                         daemon=True).start()

    def _training_worker(self, concept_name, image_paths, steps, resolution):
        try:
            result = image_engine.train_textual_inversion(
                self.local_image_engine, concept_name, image_paths, APP_DIR,
                steps=steps, status_callback=self.set_training_status_safe,
                resolution=resolution,
                progress_callback=self.set_training_progress_safe,
                loss_callback=self.set_training_loss_safe,
            )
            self.root.after(0, lambda: self._show_training_result(concept_name, result))
        except Exception as e:
            error_msg = str(e)
            self.root.after(0, lambda: messagebox.showerror(APP_NAME, self.t("msg_training_failed").format(error_msg=error_msg)))
        finally:
            def done():
                self.busy = False
                self.train_btn.configure(state="normal", text=self.t("ui2_063_avvia_addestramento"))
                self.training_status.configure(text="")
                self.training_progress["value"] = 0
                self.training_progress_pct.configure(text="")
                self.training_loss_label.configure(text="")
                self.refresh_trained_concepts_list()
            self.root.after(0, done)

    def set_training_status_safe(self, msg):
        self.root.after(0, lambda: self.training_status.configure(text=msg))

    def set_training_loss_safe(self, step, total, loss_value):
        """Aggiorna a video l'andamento della loss durante l'addestramento: se la loss
        tende a scendere con gli step, il modello sta effettivamente imparando qualcosa
        sul soggetto/stile fornito; se resta piatta o sale, e' un segnale di problema
        (es. troppo pochi step, immagini di esempio poco coerenti tra loro)."""
        def update():
            self.training_loss_label.configure(text=f"Loss attuale: {loss_value:.4f} (step {step}/{total})")
        self.root.after(0, update)

    def _show_training_result(self, concept_name, result):
        """Mostra un riepilogo subito dopo l'addestramento: se la loss e' effettivamente
        scesa (buon segno che il training ha funzionato) e dove trovare l'immagine di
        verifica generata automaticamente con il nuovo token, per un controllo visivo
        immediato senza dover aprire manualmente Image Studio."""
        improved = result.get("loss_improved")
        test_image_path = result.get("test_image_path")
        if improved:
            esito = "La loss e' diminuita durante l'addestramento: buon segno, il modello ha probabilmente imparato."
        else:
            esito = ("La loss non e' diminuita: il risultato potrebbe non essere affidabile. "
                     "Prova con piu' step o immagini di esempio piu' coerenti tra loro.")
        msg = f"Addestramento di '{concept_name}' completato.\n\n{esito}"
        if test_image_path and os.path.exists(test_image_path):
            msg += "\n\nUn'immagine di verifica e' stata generata automaticamente: " \
                   "la trovi nell'elenco a destra, confrontala con le immagini di esempio fornite."
        messagebox.showinfo(APP_NAME, msg)

    def set_training_progress_safe(self, step, total):
        pct = int(step * 100 / max(1, total))
        def update():
            self.training_progress.configure(value=pct)
            self.training_progress_pct.configure(text=f"{pct}% ({step}/{total})")
        self.root.after(0, update)

    def refresh_trained_concepts_list(self):
        for child in self.trained_concepts_list.winfo_children():
            child.destroy()
        self.trained_concepts_thumb_photos = []  # mantiene i riferimenti PhotoImage (altrimenti il GC li elimina)
        concepts = image_engine.list_trained_concepts(APP_DIR)
        if not concepts:
            self.label(self.trained_concepts_list, self.t("ui2_067_nessun_addestramento_effettuat"),
                       9, MUTED).pack(anchor="w")
            return
        for name in concepts:
            row = tk.Frame(self.trained_concepts_list, bg=PANEL, padx=10, pady=8)
            row.pack(fill="x", pady=4)
            info = image_engine.get_trained_concept_info(APP_DIR, name)

            # Miniatura dell'immagine di verifica generata a fine addestramento (se presente):
            # permette un controllo visivo immediato di "cosa" il modello ha imparato,
            # senza dover riaprire Image Studio e generare una nuova immagine apposta.
            test_path = info.get("test_image_path") if info else None
            if test_path and os.path.exists(test_path) and Image is not None and ImageTk is not None:
                try:
                    with Image.open(test_path) as im:
                        thumb = im.convert("RGB").copy()
                    thumb.thumbnail((56, 56))
                    photo = ImageTk.PhotoImage(thumb)
                    self.trained_concepts_thumb_photos.append(photo)
                    tk.Label(row, image=photo, bg=PANEL2, width=56, height=56).pack(side="left", padx=(0, 10))
                except Exception:
                    pass

            text_col = tk.Frame(row, bg=PANEL)
            text_col.pack(side="left", fill="x", expand=True)
            self.label(text_col, f"<{name}>", 10, TEXT, True).pack(anchor="w")

            # Esito del training in base all'andamento della loss: un riscontro rapido
            # se il modello ha probabilmente imparato qualcosa oppure no, senza dover
            # generare una nuova immagine per capirlo.
            if info and info.get("loss_improved") is not None:
                if info["loss_improved"]:
                    esito_txt = f"Loss {info['loss_start']:.3f} -> {info['loss_end']:.3f} (in diminuzione)"
                    esito_color = GREEN
                else:
                    esito_txt = f"Loss {info['loss_start']:.3f} -> {info['loss_end']:.3f} (non in diminuzione)"
                    esito_color = RED
                self.label(text_col, esito_txt, 8, esito_color).pack(anchor="w", pady=(2, 0))
            else:
                self.label(text_col, self.t("ui2_068_nessun_dato_di_verifica_dispon"),
                           8, MUTED).pack(anchor="w", pady=(2, 0))

            delete_training_btn = self.styled_button(row, self.t("ui2_069_elimina"), lambda n=name: self.delete_training(n),
                               bg=PANEL2, font=("Helvetica", 8), padx=8, pady=5,
                               borderwidth=2)
            delete_training_btn.pack(side="right")
            self._tt(delete_training_btn, f"Elimina l'addestramento <{name}> (chiede conferma).")
        self._refresh_trained_tag_menu()

    def _refresh_trained_tag_menu(self):
        """Aggiorna il menu a tendina in Image Studio con l'elenco dei soggetti/stili
        addestrati finora, cosi' l'utente puo' inserirli nel prompt senza doverli
        scrivere a mano (evitando errori come dimenticare le parentesi angolari)."""
        concepts = image_engine.list_trained_concepts(APP_DIR)
        self.trained_tag_menu["values"] = concepts
        if concepts and self.trained_tag_choice.get() not in concepts:
            self.trained_tag_choice.set(concepts[0])
        elif not concepts:
            self.trained_tag_choice.set("")

    def insert_trained_tag_in_prompt(self):
        name = self.trained_tag_choice.get()
        if not name:
            messagebox.showinfo(APP_NAME, self.t("msg_no_training_yet"))
            return
        self._clear_prompt_placeholder(None)
        self.prompt_box.insert("insert", f"<{name}> ")

    def delete_training(self, name):
        if not messagebox.askyesno(APP_NAME, f"Eliminare l'addestramento '{name}'?"):
            return
        image_engine.delete_trained_concept(APP_DIR, name)
        self.refresh_trained_concepts_list()

    # ------------------------------------------------------------------
    # Navigazione tra Chat AI e Image Studio

    def show_chat_view(self):
        self.view = "chat"
        self._hide_all_views()
        self.chat_view.pack(fill="both", expand=True)
        self._update_section_buttons()
        # Se stavamo usando il motore locale immagini e si torna alla chat locale,
        # liberiamo la RAM del modello Stable Diffusion non appena possibile.
        self._maybe_free_ram_for_chat()

    def show_image_view(self):
        self.view = "image_studio"
        self._hide_all_views()
        self.image_view.pack(fill="both", expand=True)
        self._update_section_buttons()
        self.update_image_studio_ui()

    def show_training_view(self):
        self.view = "training"
        self._hide_all_views()
        self.training_view.pack(fill="both", expand=True)
        self._update_section_buttons()
        self.refresh_trained_concepts_list()

    def show_settings_view(self):
        self.view = "settings"
        self._hide_all_views()
        self.settings_view.pack(fill="both", expand=True)
        self._update_section_buttons()

    def _hide_all_views(self):
        for v in (self.chat_view, self.image_view, self.training_view, self.settings_view):
            v.pack_forget()

    def _update_section_buttons(self):
        chat_active = self.view == "chat"
        image_active = self.view == "image_studio"
        training_active = self.view == "training"
        settings_active = self.view == "settings"
        self.set_button_selected(self.chat_section_btn, chat_active)
        self.set_button_selected(self.image_section_btn, image_active)
        self.set_button_selected(self.training_section_btn, training_active)
        self.set_button_selected(self.settings_section_btn, settings_active)

    def _maybe_free_ram_for_chat(self):
        # Gestione memoria 8 GB: se il motore chat locale (Ollama) sta per essere
        # usato, scarichiamo il modello Stable Diffusion dalla RAM se era caricato.
        if self.engine.get() == "locale" and self.local_image_engine.is_loaded():
            threading.Thread(target=self.local_image_engine.unload, daemon=True).start()

    # ------------------------------------------------------------------
    # Chat AI (logica invariata rispetto alla v1)
    # ------------------------------------------------------------------
    def append(self, who, content, engine="", attachments=None, is_user=None):
        """Aggiunge un messaggio in chat come una vera 'bolla' (stile ChatGPT):
        un frame con sfondo colorato incorporato nel widget Text, allineato a
        destra per l'utente e a sinistra per l'assistente, invece del precedente
        testo semplice con etichetta colorata.
        `is_user` indica esplicitamente il lato della bolla: non si deduce piu'
        dal testo di `who` (che ora puo' essere tradotto, es. "You"/"Tu"/"Vous"),
        per non rompere l'allineamento quando l'interfaccia cambia lingua.
        Se omesso, ricade sul confronto con l'etichetta tradotta corrente (utile
        per le chiamate non ancora aggiornate)."""
        self.chat.configure(state="normal")
        if is_user is None:
            is_user = who == self.t("chat_you_label")
        bubble_bg = self.BUBBLE_USER if is_user else self.BUBBLE_ASSISTANT
        bubble_fg = "#ffffff" if is_user else TEXT

        # Riga vuota di separazione prima della bolla (tranne la primissima).
        if self.chat.index("end-1c") != "1.0":
            self.chat.insert("end", "\n")

        align_tag = "align_right" if is_user else "align_left"
        line_start = self.chat.index("end-1c")

        outer = tk.Frame(self.chat, bg=self.CHAT_BG)
        bubble = tk.Frame(outer, bg=bubble_bg, padx=14, pady=10)
        bubble.pack(side="right" if is_user else "left")

        header_txt = who + (f"  \u00b7  {engine}" if engine else "")
        tk.Label(bubble, text=header_txt, bg=bubble_bg, fg=bubble_fg if is_user else PURPLE,
                font=("Helvetica", 8, "bold"), justify="left", anchor="w").pack(anchor="w")

        # Eventuali allegati: miniatura per le immagini, chip con nome file per gli altri.
        for att in (attachments or []):
            self._render_attachment_in_bubble(bubble, att, bubble_bg, bubble_fg)

        if content.strip():
            tk.Label(bubble, text=content.strip(), bg=bubble_bg, fg=bubble_fg,
                    font=("Helvetica", 11), justify="left", anchor="w",
                    wraplength=620).pack(anchor="w", pady=(4, 0))

        # La larghezza del contenitore esterno deve coprire tutta la riga di testo
        # disponibile, altrimenti l'allineamento a destra/sinistra non ha spazio
        # entro cui spostarsi: lo aggiorniamo ad ogni ridimensionamento del Text.
        def _sync_width(event=None, outer=outer):
            try:
                outer.configure(width=self.chat.winfo_width() - 50)
            except Exception:
                pass
        self.chat.bind("<Configure>", _sync_width, add="+")
        self.chat.after(1, _sync_width)

        self.chat.window_create("end", window=outer, stretch=False)
        self.chat.insert("end", "\n")
        self.chat.tag_add(align_tag, line_start, "end-1c")
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _render_attachment_in_bubble(self, bubble, att, bubble_bg, bubble_fg):
        """Mostra un allegato dentro una bolla: miniatura per le immagini,
        altrimenti una piccola 'etichetta' col nome del file e il tipo."""
        kind = att.get("kind")
        path = att.get("path")
        name = att.get("name", os.path.basename(path or ""))
        if kind == "image" and Image is not None and ImageTk is not None and path and os.path.exists(path):
            try:
                with Image.open(path) as im:
                    thumb = im.convert("RGB").copy()
                thumb.thumbnail((180, 180))
                photo = ImageTk.PhotoImage(thumb)
                self.chat_bubble_photos.append(photo)
                tk.Label(bubble, image=photo, bg=bubble_bg).pack(anchor="w", pady=(6, 0))
                return
            except Exception:
                pass
        icon = {"image": "\U0001f5bc", "zip": "\U0001f5c4", "document": "\U0001f4c4", "text": "\U0001f4dd", "pdf": "\U0001f4d5", "word": "\U0001f4d8"}.get(kind, self.t("ui2_014_u0001f4ce"))
        tk.Label(bubble, text=f"{icon}  {name}", bg=bubble_bg, fg=bubble_fg,
                font=("Helvetica", 9, "bold"), justify="left", anchor="w").pack(anchor="w", pady=(6, 0))

    def load_history(self):
        with db() as c:
            rows = c.execute("SELECT role,content,engine FROM messages ORDER BY id").fetchall()
        if not rows:
            self.append("CARDITO AI", self.t("chat_welcome_message"), is_user=False)
        else:
            for role, content, engine in rows:
                self.append(self.t("chat_you_label") if role == "user" else "CARDITO AI", content, engine, is_user=(role == "user"))

    def save_message(self, role, content, engine):
        with db() as c:
            c.execute("INSERT INTO messages(role,content,engine,created_at) VALUES(?,?,?,?)",
                      (role, content, engine, datetime.now().isoformat(timespec="seconds")))

    def set_engine(self, engine):
        if engine == "locale" and not is_ollama_running():
            # Ollama non risponde: guida l'utente all'installazione invece
            # di cambiare motore e lasciarlo scoprire l'errore solo in chat.
            self._show_ollama_setup_dialog()
        self.engine.set(engine)
        set_setting("engine", engine)
        self.update_engine_ui()
        if self.view == "chat":
            self._maybe_free_ram_for_chat()

    def update_engine_ui(self):
        local = self.engine.get() == "locale"
        self.set_button_selected(self.local_btn, local)
        self.set_button_selected(self.online_btn, not local)
        self.engine_hint.configure(text=("Locale \u2022 " + self.local_model.get()) if local
                                    else ("Online \u2022 " + self.online_model.get()))

    def enter_send(self, event):
        if not (event.state & 0x1):
            self.send()
            return "break"

    # ------------------------------------------------------------------
    # Allegati in chat: immagini, testi, documenti, file .zip
    # ------------------------------------------------------------------
    # Estensioni riconosciute come testo leggibile direttamente (codice, markup, dati).
    TEXT_EXTENSIONS = {
        ".txt", ".md", ".markdown", ".csv", ".json", ".yaml", ".yml", ".xml",
        ".py", ".js", ".ts", ".html", ".htm", ".css", ".log", ".ini", ".cfg",
    }
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
    # PDF e Word (.docx) vengono letti davvero tramite pypdf/python-docx (vedi
    # requirements.txt). Gli altri formati documento (.doc vecchio formato binario,
    # .pptx, .xlsx) restano senza estrazione: li alleghiamo comunque per riferimento
    # visivo, ma avvisiamo che il testo non verra' letto.
    PDF_EXTENSIONS = {".pdf"}
    WORD_EXTENSIONS = {".docx"}
    UNSUPPORTED_DOCUMENT_EXTENSIONS = {".doc", ".pptx", ".xlsx"}

    def pick_chat_attachments(self):
        paths = filedialog.askopenfilenames(
            title="Allega file alla chat",
            filetypes=[("Tutti i file supportati",
                        "*.png *.jpg *.jpeg *.webp *.bmp *.gif *.txt *.md *.csv *.json "
                        "*.yaml *.yml *.xml *.py *.js *.ts *.html *.htm *.css *.log *.zip "
                        "*.pdf *.docx *.doc *.pptx *.xlsx"),
                       ("Tutti i file", "*.*")])
        if not paths:
            return
        for p in paths:
            ext = os.path.splitext(p)[1].lower()
            if ext in self.IMAGE_EXTENSIONS:
                kind = "image"
            elif ext == ".zip":
                kind = "zip"
            elif ext in self.PDF_EXTENSIONS:
                kind = "pdf"
            elif ext in self.WORD_EXTENSIONS:
                kind = "word"
            elif ext in self.UNSUPPORTED_DOCUMENT_EXTENSIONS:
                kind = "document"
            else:
                kind = "text"
            self.pending_attachments.append({"path": p, "kind": kind, "name": os.path.basename(p)})
        self._refresh_attachments_bar()

    def _remove_pending_attachment(self, att):
        self.pending_attachments = [a for a in self.pending_attachments if a is not att]
        self._refresh_attachments_bar()

    def _refresh_attachments_bar(self):
        for child in self.attachments_bar.winfo_children():
            child.destroy()
        if not self.pending_attachments:
            return
        icon = {"image": "\U0001f5bc", "zip": "\U0001f5c4", "document": "\U0001f4c4", "text": "\U0001f4dd", "pdf": "\U0001f4d5", "word": "\U0001f4d8"}
        for att in self.pending_attachments:
            chip = tk.Frame(self.attachments_bar, bg=PANEL2, padx=8, pady=4)
            chip.pack(side="left", padx=(0, 6), pady=2)
            chip_icon = icon.get(att["kind"], self.t("ui2_014_u0001f4ce"))
            tk.Label(chip, text=f"{chip_icon}  {att['name']}", bg=PANEL2, fg=TEXT,
                    font=("Helvetica", 8, "bold")).pack(side="left")
            remove_att_btn = tk.Button(chip, text=self.t("ui2_066_u2715"), command=lambda a=att: self._remove_pending_attachment(a),
                     bg=PANEL2, fg=MUTED, relief="flat", bd=0, cursor="hand2",
                     font=("Helvetica", 8, "bold"))
            remove_att_btn.pack(side="left", padx=(6, 0))
            self._tt(remove_att_btn, f"Rimuove l'allegato \u201c{att['name']}\u201d dal prossimo messaggio.")

    def _extract_attachment_text(self, att):
        """Estrae il contenuto testuale di un allegato da includere nel prompt mandato
        al modello. Restituisce una stringa descrittiva (mai None), anche quando il
        contenuto non e' estraibile (in tal caso lo dice esplicitamente, cosi' l'utente
        capisce perche' il modello non ha 'visto' il file)."""
        path, kind, name = att["path"], att["kind"], att["name"]
        try:
            if kind == "text":
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
                if len(content) > 12000:
                    content = content[:12000] + "\n\n[...contenuto troncato...]"
                return f"--- File allegato: {name} ---\n{content}\n--- Fine file {name} ---"
            elif kind == "zip":
                import zipfile
                parts = [f"--- Archivio allegato: {name} ---"]
                with zipfile.ZipFile(path) as z:
                    names = [n for n in z.namelist() if not n.startswith("__MACOSX") and not n.endswith("/")]
                    parts.append(f"Contiene {len(names)} file:")
                    parts.append("\n".join(f"  - {n}" for n in names[:60]))
                    if len(names) > 60:
                        parts.append(f"  ... e altri {len(names) - 60} file")
                    # Estrae anche il testo dei file testuali dentro lo zip (fino a un limite
                    # ragionevole), cosi' il modello puo' leggerne davvero il contenuto.
                    extracted = 0
                    for n in names:
                        if extracted >= 5:
                            parts.append("  [...altri file di testo nello zip non estratti per limite...]")
                            break
                        if os.path.splitext(n)[1].lower() in self.TEXT_EXTENSIONS:
                            try:
                                with z.open(n) as zf:
                                    text = zf.read().decode("utf-8", errors="replace")
                                if len(text) > 4000:
                                    text = text[:4000] + "\n[...troncato...]"
                                parts.append(f"\n--- Contenuto di {n} (dentro {name}) ---\n{text}")
                                extracted += 1
                            except Exception:
                                pass
                parts.append(f"--- Fine archivio {name} ---")
                return "\n".join(parts)
            elif kind == "image":
                return (f"--- Immagine allegata: {name} ---\n"
                        f"[L'utente ha allegato un'immagine. Il motore di chat attuale potrebbe non "
                        f"supportare la visione (serve un modello multimodale, es. online con gpt-4o "
                        f"oppure locale con un modello Ollama come llava/qwen2.5-vl): se non puoi "
                        f"vedere immagini, dillo chiaramente invece di inventare un contenuto.]")
            elif kind == "pdf":
                try:
                    from pypdf import PdfReader
                except ImportError as e:
                    return (f"--- Documento PDF allegato: {name} ---\n"
                            f"[Libreria 'pypdf' non installata: esegui 'pip3 install pypdf' per leggere "
                            f"il contenuto dei PDF. Dettaglio: {e}]")
                reader = PdfReader(path)
                text_parts = []
                for page in reader.pages[:40]:  # limite pagine per non appesantire troppo il prompt
                    text_parts.append(page.extract_text() or "")
                content = "\n".join(text_parts).strip()
                if len(content) > 15000:
                    content = content[:15000] + "\n\n[...contenuto troncato...]"
                if not content:
                    content = "[Nessun testo estraibile: il PDF potrebbe contenere solo immagini scansionate.]"
                return f"--- Documento PDF allegato: {name} ({len(reader.pages)} pagine) ---\n{content}\n--- Fine documento {name} ---"
            elif kind == "word":
                try:
                    import docx as _docx
                except ImportError as e:
                    return (f"--- Documento Word allegato: {name} ---\n"
                            f"[Libreria 'python-docx' non installata: esegui 'pip3 install python-docx' "
                            f"per leggere il contenuto dei file .docx. Dettaglio: {e}]")
                document = _docx.Document(path)
                content = "\n".join(p.text for p in document.paragraphs if p.text.strip())
                if len(content) > 15000:
                    content = content[:15000] + "\n\n[...contenuto troncato...]"
                if not content:
                    content = "[Nessun testo estraibile dal documento.]"
                return f"--- Documento Word allegato: {name} ---\n{content}\n--- Fine documento {name} ---"
            else:  # document non supportato (pdf/docx/pptx/xlsx)
                return (f"--- Documento allegato: {name} ---\n"
                        f"[Questa versione dell'app non riesce a estrarre il testo da questo formato "
                        f"({os.path.splitext(name)[1]}). Il file e' stato mostrato all'utente nella chat, "
                        f"ma il suo contenuto non e' stato letto: dillo chiaramente se ti viene chiesto "
                        f"qualcosa sul suo contenuto.]")
        except Exception as e:
            return f"--- File allegato: {name} ---\n[Impossibile leggere il file: {e}]"

    def send(self):
        if self.busy:
            return
        if self._check_demo_lock():
            self._show_demo_expired_dialog()
            return
        if self.engine.get() == "locale" and not is_ollama_running():
            # Rete di sicurezza: Ollama potrebbe essersi spento dopo la
            # selezione del motore locale, non solo prima di scegliere.
            self._show_ollama_setup_dialog()
            return
        prompt = self.input.get("1.0", "end").strip()
        attachments = list(self.pending_attachments)
        if not prompt and not attachments:
            return
        self.input.delete("1.0", "end")
        self.pending_attachments = []
        self._refresh_attachments_bar()
        engine = self.engine.get()
        engine_name = "Locale / " + self.local_model.get() if engine == "locale" else "Online / " + self.online_model.get()
        self.append(self.t("chat_you_label"), prompt, engine_name, attachments=attachments, is_user=True)

        # --- "Spiegami cosa sta succedendo": racconto passo per passo, in
        # parole semplici, per chi vuole capire come funziona un'AI. ---
        self._explain_clear()
        self._explain_start_time = time.time()
        self._explain("\U0001f4dd", self.t("explain_user_wrote").format(prompt=(prompt[:80] + ("..." if len(prompt) > 80 else ""))))
        if engine == "locale":
            self._explain("\U0001f3e0", self.t("explain_engine_local").format(model=self.local_model.get()))
        else:
            self._explain("\u2601\ufe0f", self.t("explain_engine_online").format(model=self.online_model.get()))
        n_context = self.context_messages_limit()
        self._explain("\U0001f4d6", self.t("explain_context").format(n_context=n_context))
        facts_text = self.get_memory_facts_text()
        if facts_text:
            n_facts = len([f for f in facts_text.split(chr(10)) if f.strip()])
            self._explain("\U0001f9e9", self.t("explain_memory_facts").format(n_facts=n_facts))
        self._explain("\U0001f3ad", self.t("explain_system_prompt"))
        self._explain("\u2699\ufe0f", self.t("explain_generating"))

        # Il testo effettivamente mandato al modello e salvato nel DB include anche
        # il contenuto estratto dagli allegati, cosi' il modello puo' leggerlo nella
        # cronologia della conversazione senza bisogno di una tabella/colonna separata.
        full_prompt = prompt
        if attachments:
            attachment_text = "\n\n".join(self._extract_attachment_text(a) for a in attachments)
            full_prompt = (prompt + "\n\n" if prompt else "") + attachment_text

        self.save_message("user", full_prompt, engine_name)
        self.busy = True
        self.send_btn.configure(state="disabled", text="Attendi\u2026")
        self.status.configure(text="\u25cf Sto elaborando\u2026", fg=PURPLE)
        threading.Thread(target=self.chat_worker, args=(full_prompt, engine, engine_name), daemon=True).start()

    def chat_worker(self, prompt, engine, engine_name):
        try:
            if engine == "locale":
                answer = self.ask_ollama(prompt)
            else:
                answer = self.ask_online(prompt)
            self.root.after(0, self.finish_chat, answer, engine_name, None)
        except Exception as e:
            self.root.after(0, self.finish_chat, "", engine_name, str(e))

    # ------------------------------------------------------------------
    # Memoria a lungo termine: estrazione periodica di fatti dalla conversazione
    # ------------------------------------------------------------------
    def _extract_memory_facts_worker(self):
        """Chiede al motore attivo (locale o online) di estrarre dagli ultimi scambi
        i fatti importanti da ricordare (dati sull'utente, preferenze, decisioni),
        poi li salva in memory_facts. Gira in un thread separato e in caso di errore
        non disturba l'utente: la memoria e' un arricchimento, non una funzione critica."""
        try:
            limit = self.context_messages_limit()
            with db() as c:
                rows = c.execute("SELECT role,content FROM messages ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            rows = list(reversed(rows))
            if not rows:
                return
            transcript = "\n".join(f"{'Utente' if role == 'user' else 'Assistente'}: {text}" for role, text in rows)
            existing_facts = self.get_memory_facts_text()

            extraction_prompt = (
                "Analizza questa porzione di conversazione ed estrai SOLO i fatti utili da ricordare "
                "per il futuro su questo utente (es. nome, preferenze, progetto su cui lavora, decisioni "
                "prese, dettagli tecnici del suo setup). Presta particolare attenzione a frasi dirette come "
                "\"mi chiamo...\", \"sono...\", \"lavoro su...\", \"preferisco...\": sono quasi sempre fatti da "
                "salvare. Esempio: se l'utente scrive \"mi chiamo Riccardo\", il fatto da estrarre e' "
                "\"L'utente si chiama Riccardo\". Non includere richieste generiche o informazioni "
                "gia' presenti in questo elenco di fatti noti:\n"
                f"{existing_facts or '(nessuno finora)'}\n\n"
                "Rispondi con un elenco puntato di fatti brevi (uno per riga, massimo 10 righe), "
                "oppure scrivi esattamente NESSUN FATTO NUOVO se non c'e' nulla di rilevante da aggiungere.\n\n"
                f"Conversazione:\n{transcript}"
            )
            messages = [
                {"role": "system", "content": "Sei un modulo di estrazione fatti: rispondi solo con l'elenco richiesto, senza commenti."},
                {"role": "user", "content": extraction_prompt},
            ]
            engine = self.engine.get()
            if engine == "locale":
                payload = {"model": self.local_model.get(), "messages": messages, "stream": False}
                req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = json.loads(r.read().decode())
                result = data.get("message", {}).get("content", "").strip()
            else:
                api_key = keychain_get(CHAT_API_KEY_SERVICE)
                if not api_key:
                    return
                payload = {"model": self.online_model.get(), "messages": messages, "temperature": 0.2}
                req = urllib.request.Request(self.online_url.get().strip(), data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key})
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = json.loads(r.read().decode())
                result = data["choices"][0]["message"]["content"].strip()

            if "NESSUN FATTO NUOVO" in result.upper():
                return
            new_facts = [l.strip("-* \t") for l in result.splitlines() if l.strip("-* \t")]
            if new_facts:
                with db() as c:
                    now = datetime.now().isoformat(timespec="seconds")
                    c.executemany("INSERT INTO memory_facts(fact,created_at) VALUES(?,?)",
                                  [(f, now) for f in new_facts[:10]])
                if hasattr(self, "memory_facts_count_label"):
                    self.root.after(0, self._refresh_memory_facts_count)
        except Exception as e:
            # La memoria e' un arricchimento opzionale: un errore qui non deve interrompere
            # la chat normale, ma lo registriamo (es. nello stato) per poter capire perche'
            # un fatto detto dall'utente non e' stato salvato, invece di fallire in silenzio.
            self._last_memory_extract_error = str(e)
            print(f"[CARDITO AI] Estrazione memoria non riuscita: {e}")

    def context_messages_limit(self):
        """Quanti messaggi recenti mandare al modello come contesto immediato:
        di piu' in modalita' normale, meno in modalita' 'Poca RAM' (vedi Impostazioni)."""
        return self.context_messages_low_ram if self.low_ram_mode.get() else self.context_messages_normal

    def memory_extract_every(self):
        """Ogni quanti messaggi utente aggiornare la memoria a lungo termine:
        piu' spesso in modalita' normale, piu' raramente in modalita' 'Poca RAM'
        (ogni aggiornamento richiede una chiamata extra al modello)."""
        return self.memory_extract_every_low_ram if self.low_ram_mode.get() else self.memory_extract_every_normal

    def get_memory_facts_text(self):
        """Restituisce i fatti di memoria a lungo termine salvati finora, come testo
        unico da inserire nel prompt di sistema (nessuna chiamata al modello: solo
        lettura dal database)."""
        with db() as c:
            rows = c.execute("SELECT fact FROM memory_facts ORDER BY id").fetchall()
        return "\n".join(f"- {r[0]}" for r in rows)

    def conversation_messages(self, prompt):
        limit = self.context_messages_limit()
        with db() as c:
            rows = c.execute("SELECT role,content FROM messages ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        # L'AI risponde nella stessa lingua scelta per l'interfaccia (Impostazioni >
        # Lingua dell'interfaccia): questa frase si aggiunge al system prompt
        # dell'utente, senza sovrascriverlo.
        system_text = self.system_prompt + "\n\n" + i18n.get_language_instruction(self.ui_lang.get())
        facts_text = self.get_memory_facts_text()
        if facts_text:
            system_text += (
                "\n\nMemoria a lungo termine su questo utente/conversazione (fatti appresi "
                "in sessioni precedenti, usali se rilevanti senza doverli richiedere di nuovo):\n"
                + facts_text
            )
        history = [{"role": "system", "content": system_text}]
        for role, content in reversed(rows):
            history.append({"role": role, "content": content})
        return history

    def ask_ollama(self, prompt):
        payload = {"model": self.local_model.get(), "messages": self.conversation_messages(prompt), "stream": False}
        req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read().decode())
            return data.get("message", {}).get("content", "").strip() or "Il modello non ha restituito una risposta."
        except urllib.error.URLError as e:
            raise RuntimeError("Non riesco a raggiungere Ollama. Installa e avvia Ollama, poi scarica il modello "
                               + self.local_model.get() + ". Dettaglio: " + str(e))

    def ask_online(self, prompt):
        api_key = keychain_get(CHAT_API_KEY_SERVICE)
        if not api_key:
            raise RuntimeError("Manca la chiave API. Apri Impostazioni e inserisci la chiave del provider online.")
        url = self.online_url.get().strip()
        payload = {"model": self.online_model.get(), "messages": self.conversation_messages(prompt), "temperature": 0.7}
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode())
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:700]
            raise RuntimeError(f"Errore API online ({e.code}): {detail}")
        except urllib.error.URLError as e:
            raise RuntimeError("Connessione al provider online non riuscita: " + str(e))

    def finish_chat(self, answer, engine_name, error):
        self.busy = False
        self.send_btn.configure(state="normal", text=self.t("ui2_015_invia_u27a4"))
        elapsed = time.time() - self._explain_start_time if hasattr(self, "_explain_start_time") else None
        if error:
            self.append("CARDITO AI", self.t("chat_could_not_complete") + "\n\n" + error, engine_name, is_user=False)
            self.status.configure(text="\u25cf Controlla configurazione", fg=RED)
            self._explain("\u26a0\ufe0f", self.t("explain_error"))
        else:
            self.append("CARDITO AI", answer, engine_name, is_user=False)
            self.save_message("assistant", answer, engine_name)
            self.status.configure(text=self.t("ui2_003_u25cf_pronto"), fg=GREEN)
            tempo_txt = f" in {elapsed:.1f} secondi" if elapsed is not None else ""
            self._explain("\u2705", self.t("explain_done").format(tempo_txt=tempo_txt))
            # Ogni N scambi (vedi memory_extract_every) aggiorna la memoria a lungo
            # termine in background, senza bloccare l'interfaccia: una chiamata extra
            # al modello che estrae solo i fatti nuovi rilevanti da ricordare.
            self._messages_since_last_extract += 1
            if self._messages_since_last_extract >= self.memory_extract_every():
                self._messages_since_last_extract = 0
                threading.Thread(target=self._extract_memory_facts_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Confronto locale vs online: stesso messaggio a entrambi i motori,
    # risposte affiancate, per vedere subito le differenze reali (velocita',
    # qualita', privacy). Non tocca la cronologia salvata della chat.
    # ------------------------------------------------------------------
    def open_compare_window(self):
        prompt = self.input.get("1.0", "end").strip()
        if not prompt:
            messagebox.showinfo(APP_NAME, self.t("msg_write_message_first"))
            return

        win = tk.Toplevel(self.root)
        win.title("Confronto locale vs online \u2022 " + APP_NAME)
        win.configure(bg=BG)
        win.geometry("980x600")
        win.transient(self.root)

        header = tk.Frame(win, bg=BG, padx=16, pady=14)
        header.pack(fill="x")
        self.label(header, self.t("ui2_070_confronto_stesso_messaggio_due"), 14, TEXT, True).pack(anchor="w")
        prompt_preview = prompt if len(prompt) <= 160 else prompt[:157] + "..."
        self.label(header, f"\u201c{prompt_preview}\u201d", 9, MUTED, wraplength=900).pack(anchor="w", pady=(4, 0))

        columns = tk.Frame(win, bg=BG, padx=16, pady=16)
        columns.pack(fill="both", expand=True)

        def build_column(title_text, subtitle_text):
            col = tk.Frame(columns, bg=PANEL, padx=14, pady=12)
            col.pack(side="left", fill="both", expand=True, padx=6)
            self.label(col, title_text, 11, PURPLE, True).pack(anchor="w")
            self.label(col, subtitle_text, 8, MUTED, wraplength=400).pack(anchor="w", pady=(2, 8))
            status_lbl = self.label(col, self.t("ui2_071_u25cf_in_corso_u2026"), 9, PURPLE, True)
            status_lbl.pack(anchor="w", pady=(0, 8))
            text_box = tk.Text(col, bg=PANEL2, fg=TEXT, insertbackground=TEXT, wrap="word",
                               relief="flat", padx=10, pady=8, font=("Helvetica", 10), state="disabled")
            text_box.pack(fill="both", expand=True)
            return status_lbl, text_box

        local_status, local_box = build_column(
            "\U0001f3e0 Locale", f"Modello {self.local_model.get()} \u2014 resta sul tuo Mac, nessun dato esce.")
        online_status, online_box = build_column(
            "\u2601\ufe0f Online", f"Modello {self.online_model.get()} \u2014 il messaggio viene inviato a Internet.")

        close_row = tk.Frame(win, bg=BG, padx=16, pady=14)
        close_row.pack(fill="x")
        close_btn = self.styled_button(close_row, self.t("ui2_072_chiudi"), win.destroy, bg=PANEL2, padx=14, pady=8,
                                       font=("Helvetica", 9, "bold"))
        close_btn.pack(side="right")
        win.bind("<Escape>", lambda e: win.destroy())

        def set_box_text(box, text):
            try:
                box.configure(state="normal")
                box.delete("1.0", "end")
                box.insert("1.0", text)
                box.configure(state="disabled")
            except tk.TclError:
                pass  # la finestra potrebbe essere stata chiusa nel frattempo

        def run_local():
            start = time.time()
            try:
                answer = self.ask_ollama(prompt)
                elapsed = time.time() - start
                self.root.after(0, lambda: (
                    local_status.configure(text=f"\u2705 Risposto in {elapsed:.1f}s", fg=GREEN),
                    set_box_text(local_box, answer)))
            except Exception as e:
                err_msg = str(e)
                self.root.after(0, lambda: (
                    local_status.configure(text="\u26a0\ufe0f Errore", fg=RED),
                    set_box_text(local_box, err_msg)))

        def run_online():
            start = time.time()
            try:
                answer = self.ask_online(prompt)
                elapsed = time.time() - start
                self.root.after(0, lambda: (
                    online_status.configure(text=f"\u2705 Risposto in {elapsed:.1f}s", fg=GREEN),
                    set_box_text(online_box, answer)))
            except Exception as e:
                err_msg = str(e)
                self.root.after(0, lambda: (
                    online_status.configure(text="\u26a0\ufe0f Non disponibile", fg=RED),
                    set_box_text(online_box, err_msg)))

        threading.Thread(target=run_local, daemon=True).start()
        threading.Thread(target=run_online, daemon=True).start()

    # ------------------------------------------------------------------
    # Introduzione guidata (onboarding) per chi non ha mai usato un'AI:
    # appare al primo avvio assoluto, e resta sempre rivedibile da Impostazioni.
    # ------------------------------------------------------------------
    def _get_onboarding_slides(self):
        """Costruisce le schermate dell'introduzione guidata leggendo le
        traduzioni nella lingua corrente, cosi' l'onboarding si vede anche
        in una lingua diversa dall'italiano."""
        return [
            {"emoji": "\U0001f916", "title": self.t("onb1_title"), "body": self.t("onb1_body")},
            {"emoji": "\U0001f3e0\u2601\ufe0f", "title": self.t("onb2_title"), "body": self.t("onb2_body")},
            {"emoji": "\U0001f4dd", "title": self.t("onb3_title"), "body": self.t("onb3_body")},
            {"emoji": "\U0001f5bc", "title": self.t("onb4_title"), "body": self.t("onb4_body")},
            {"emoji": "\U0001f393", "title": self.t("onb5_title"), "body": self.t("onb5_body")},
        ]


    def _maybe_show_onboarding(self):
        """Mostra l'introduzione guidata solo se non e' mai stata vista prima
        su questo Mac (o in questa posizione dati)."""
        if get_setting("onboarding_seen", "0") != "1":
            self._show_onboarding()

    def _show_onboarding(self):
        """Apre la finestra dell'introduzione guidata: un piccolo 'carosello'
        con pulsanti Avanti/Indietro/Salta, pensato per chi non ha mai usato
        un'intelligenza artificiale."""
        slides = self._get_onboarding_slides()
        state = {"index": 0}

        win = tk.Toplevel(self.root)
        win.title("Benvenuto in " + APP_NAME)
        win.configure(bg=PANEL)
        win.geometry("560x480")
        win.transient(self.root)
        win.grab_set()  # modale: guida l'attenzione sull'introduzione prima di usare l'app

        content_frame = tk.Frame(win, bg=PANEL, padx=28, pady=24)
        content_frame.pack(fill="both", expand=True)

        emoji_lbl = self.label(content_frame, "", 32, TEXT)
        emoji_lbl.pack(anchor="center", pady=(0, 10))
        title_lbl = self.label(content_frame, "", 15, TEXT, True, wraplength=480)
        title_lbl.pack(anchor="center")
        body_lbl = self.label(content_frame, "", 10, MUTED, wraplength=480)
        body_lbl.pack(anchor="w", pady=(16, 0))

        progress_lbl = self.label(content_frame, "", 8, MUTED)
        progress_lbl.pack(side="bottom", pady=(14, 0))

        nav_row = tk.Frame(win, bg=PANEL, padx=20, pady=16)
        nav_row.pack(fill="x", side="bottom")

        def mark_seen_and_close():
            set_setting("onboarding_seen", "1")
            win.destroy()

        def render():
            i = state["index"]
            slide = slides[i]
            emoji_lbl.configure(text=slide["emoji"])
            title_lbl.configure(text=slide["title"])
            body_lbl.configure(text=slide["body"])
            progress_lbl.configure(text=f"{i + 1} di {len(slides)}")
            back_btn.configure(state="normal" if i > 0 else "disabled")
            is_last = i == len(slides) - 1
            next_btn.configure(text="Inizia \u2728" if is_last else self.t("ui2_075_avanti_u2192"))

        def go_back():
            if state["index"] > 0:
                state["index"] -= 1
                render()

        def go_next():
            if state["index"] < len(slides) - 1:
                state["index"] += 1
                render()
            else:
                mark_seen_and_close()

        skip_btn = self.styled_button(nav_row, self.t("ui2_073_salta"), mark_seen_and_close, bg=PANEL2,
                                      padx=12, pady=8, font=("Helvetica", 9))
        skip_btn.pack(side="left")
        back_btn = self.styled_button(nav_row, self.t("ui2_074_u2190_indietro"), go_back, bg=PANEL2,
                                      padx=12, pady=8, font=("Helvetica", 9))
        back_btn.pack(side="right", padx=(0, 8))
        next_btn = self.styled_button(nav_row, self.t("ui2_075_avanti_u2192"), go_next, bg=PURPLE,
                                      padx=14, pady=8, font=("Helvetica", 9, "bold"))
        next_btn.pack(side="right")

        win.protocol("WM_DELETE_WINDOW", mark_seen_and_close)
        render()

    def new_chat(self):
        if messagebox.askyesno(APP_NAME, "Iniziare una nuova conversazione? La cronologia attuale verr\u00e0 cancellata."):
            self.clear_history(confirm=False)

    def clear_history(self, confirm=True):
        if confirm and not messagebox.askyesno(APP_NAME, "Cancellare tutta la cronologia salvata?"):
            return
        with db() as c:
            has_messages = c.execute("SELECT COUNT(*) FROM messages").fetchone()[0] > 0

        def _do_clear():
            with db() as c:
                c.execute("DELETE FROM messages")
            self.chat.configure(state="normal"); self.chat.delete("1.0", "end"); self.chat.configure(state="disabled")
            self._messages_since_last_extract = 0
            self.append("CARDITO AI", self.t("chat_new_conversation_greeting"), is_user=False)
            self.status.configure(text=self.t("ui2_003_u25cf_pronto"), fg=GREEN)

        if not has_messages:
            _do_clear()
            return

        # Prima di cancellare, estrae un'ultima volta eventuali fatti dalla conversazione
        # che sta per andare perduta (es. "mi chiamo Riccardo" detto da poco, prima che la
        # soglia periodica scattasse): senza questo passaggio quei fatti andrebbero persi
        # per sempre non appena la cronologia viene svuotata.
        self.status.configure(text="\u25cf Salvo la memoria prima di cancellare\u2026", fg=PURPLE)

        def worker():
            try:
                self._extract_memory_facts_worker()
            finally:
                self.root.after(0, _do_clear)

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Image Studio - selezioni UI
    # ------------------------------------------------------------------
    def set_image_engine(self, engine):
        self.image_engine_choice.set(engine)
        set_setting("image_engine", engine)
        self.update_image_studio_ui()

    def set_image_provider(self, provider):
        self.image_provider.set(provider)
        set_setting("image_provider", provider)
        self.update_image_studio_ui()

    def set_image_format(self, fmt):
        self.image_format.set(fmt)
        set_setting("image_format", fmt)
        self.update_image_studio_ui()

    def set_image_count(self, n):
        self.image_count.set(n)
        set_setting("image_count", str(n))
        self.update_image_studio_ui()

    def set_resolution_preset(self, preset):
        self.resolution_preset.set(preset)
        set_setting("resolution_preset", preset)
        # Scegliere un preset azzera eventuali dimensioni manuali, cosi' il preset si applica subito.
        self.clear_custom_resolution(refresh=False)
        self.update_image_studio_ui()

    def clear_custom_resolution(self, refresh=True):
        self.custom_width.set("")
        self.custom_height.set("")
        if refresh:
            self.update_image_studio_ui()

    def get_selected_resolution_params(self):
        """Restituisce (preset, custom_width, custom_height) da passare al motore di generazione.
        custom_width/custom_height sono None se non validi o non compilati entrambi."""
        preset = self.resolution_preset.get()
        try:
            w = int(self.custom_width.get().strip())
            h = int(self.custom_height.get().strip())
            if w > 0 and h > 0:
                return preset, w, h
        except (ValueError, AttributeError):
            pass
        return preset, None, None

    def update_image_studio_ui(self):
        local = self.image_engine_choice.get() == "locale"
        self.set_button_selected(self.img_local_btn, local)
        self.set_button_selected(self.img_online_btn, not local)

        provider_openai = self.image_provider.get() == "openai"
        self.set_button_selected(self.provider_openai_btn, provider_openai, selected_color=PURPLE)
        self.provider_openai_btn.configure(state=("disabled" if local else "normal"))
        self.set_button_selected(self.provider_stability_btn, not provider_openai, selected_color=PURPLE)
        self.provider_stability_btn.configure(state=("disabled" if local else "normal"))

        for fmt, btn in self.format_buttons.items():
            active = fmt == self.image_format.get()
            self.set_button_selected(btn, active)

        for n, btn in self.count_buttons.items():
            active = n == self.image_count.get()
            self.set_button_selected(btn, active)

        for preset, btn in self.resolution_buttons.items():
            active = preset == self.resolution_preset.get() and not self._has_custom_resolution()
            self.set_button_selected(btn, active)

        if local:
            self.image_status.configure(
                text="Motore locale: la generazione usa la RAM del Mac; evita di generare mentre la chat locale \u00e8 attiva.")
        else:
            self.image_status.configure(text=f"Motore online: provider {('OpenAI' if provider_openai else 'Stability AI')}.")

    def _has_custom_resolution(self):
        """Vero se l'utente ha inserito manualmente sia larghezza che altezza (hanno precedenza sul preset)."""
        try:
            w = int(self.custom_width.get().strip())
            h = int(self.custom_height.get().strip())
            return w > 0 and h > 0
        except (ValueError, AttributeError):
            return False

    def set_image_status_safe(self, msg):
        # chiamata da un thread secondario: aggiorna la UI sul thread principale
        self.root.after(0, lambda: self.image_status.configure(text=msg))

    def set_image_progress_safe(self, done, total):
        pct = int(done * 100 / max(1, total))
        def update():
            self.image_progress.configure(value=pct)
            self.image_progress_pct.configure(text=f"{pct}% ({done}/{total})")
        self.root.after(0, update)

    def _start_spinner(self):
        """Avvia l'animazione (rotella/clessidra che gira) mentre l'app genera le immagini."""
        self._spinner_idx = 0

        def tick():
            frame = self._spinner_frames[self._spinner_idx % len(self._spinner_frames)]
            self.image_spinner.configure(text=f"{frame} Generazione in corso\u2026")
            self._spinner_idx += 1
            self._spinner_job = self.root.after(220, tick)

        tick()

    def _stop_spinner(self):
        """Ferma l'animazione di caricamento e pulisce l'indicatore."""
        if self._spinner_job is not None:
            self.root.after_cancel(self._spinner_job)
            self._spinner_job = None
        self.image_spinner.configure(text="")
        self.image_progress["value"] = 0
        self.image_progress_pct.configure(text="")

    # ------------------------------------------------------------------
    # Image Studio - generazione
    # ------------------------------------------------------------------
    def generate_images(self):
        if self.busy:
            messagebox.showinfo(APP_NAME, self.t("msg_wait_operation"))
            return
        if self._check_demo_lock():
            self._show_demo_expired_dialog()
            return
        prompt = self.prompt_box.get("1.0", "end").strip()
        if not prompt or prompt.startswith("Un castello medievale"):
            messagebox.showwarning(APP_NAME, self.t("msg_describe_image_first"))
            return

        engine = self.image_engine_choice.get()
        img_format = self.image_format.get()
        n_images = self.image_count.get()
        resolution_preset, custom_width, custom_height = self.get_selected_resolution_params()
        reference_image = self.reference_image  # None se non caricata
        strength = self.reference_strength.get()
        diffusion_steps = self.diffusion_steps.get()
        negative_prompt = ""
        if self.auto_anatomy_negative.get():
            negative_prompt = self.negative_prompt_box.get("1.0", "end").strip()

        if engine == "locale" and self.engine.get() == "locale" and self.busy:
            # Evita sovrapposizione chat locale + generazione locale quando la RAM e' limitata.
            if not messagebox.askyesno(APP_NAME,
                    "La chat locale e la generazione locale condividono la RAM del Mac M1.\n"
                    "Continuare comunque?"):
                return

        self.busy = True
        self.generate_btn.configure(state="disabled", text="Generazione in corso\u2026")
        self.image_status.configure(
            text="Avvio generazione da immagine di riferimento\u2026" if reference_image
            else "Avvio generazione\u2026")
        self._start_spinner()
        threading.Thread(target=self._image_worker,
                         args=(engine, prompt, img_format, n_images, resolution_preset, custom_width, custom_height,
                               reference_image, strength, diffusion_steps, negative_prompt),
                         daemon=True).start()

    def _image_worker(self, engine, prompt, img_format, n_images, resolution_preset=None,
                       custom_width=None, custom_height=None, reference_image=None, strength=0.6,
                       diffusion_steps=28, negative_prompt=""):
        try:
            if engine == "locale":
                # Libera la RAM della chat locale prima di avviare SD, se necessario.
                if reference_image is not None:
                    images = self.local_image_engine.generate_img2img(
                        prompt, reference_image, strength=strength, n_images=n_images, steps=diffusion_steps,
                        img_format=img_format, resolution_preset=resolution_preset or "media",
                        custom_width=custom_width, custom_height=custom_height,
                        fast_mode=self.fast_img2img.get(), negative_prompt=negative_prompt,
                    )
                else:
                    images = self.local_image_engine.generate(
                        prompt, img_format=img_format, n_images=n_images, steps=diffusion_steps,
                        resolution_preset=resolution_preset or "media",
                        custom_width=custom_width, custom_height=custom_height, negative_prompt=negative_prompt,
                    )
                image_bytes_list = []
                for img in images:
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    image_bytes_list.append(buf.getvalue())
                provider_label = "Stable Diffusion 1.5 (locale)"
                if reference_image is not None:
                    provider_label += " \u2022 da immagine di riferimento"
            else:
                provider = self.image_provider.get()
                api_key = keychain_get(
                    OPENAI_IMAGE_KEY_SERVICE if provider == "openai" else STABILITY_IMAGE_KEY_SERVICE)
                if reference_image is not None:
                    image_bytes_list = image_engine.generate_online_img2img(
                        provider, prompt, api_key, reference_image, img_format=img_format, n_images=n_images,
                        openai_model=self.openai_image_model.get(),
                        stability_endpoint=self.stability_endpoint.get(),
                        strength=strength, resolution_preset=resolution_preset or "media",
                        custom_width=custom_width, custom_height=custom_height,
                    )
                else:
                    image_bytes_list = image_engine.generate_online(
                        provider, prompt, api_key, img_format=img_format, n_images=n_images,
                        openai_model=self.openai_image_model.get(),
                        stability_endpoint=self.stability_endpoint.get(),
                        resolution_preset=resolution_preset or "media",
                        custom_width=custom_width, custom_height=custom_height,
                    )
                provider_label = "OpenAI" if provider == "openai" else "Stability AI"
                if reference_image is not None:
                    provider_label += " \u2022 da immagine di riferimento"

            saved_paths = self._save_images_to_gallery(image_bytes_list, prompt, engine, provider_label, img_format)
            self.root.after(0, self._finish_image_generation, saved_paths, provider_label, None)
        except (image_engine.LocalEngineUnavailable, image_engine.OnlineEngineError, RuntimeError) as e:
            self.root.after(0, self._finish_image_generation, [], "", str(e))
        except Exception as e:
            self.root.after(0, self._finish_image_generation, [], "", f"Errore imprevisto: {e}")

    def _save_images_to_gallery(self, image_bytes_list, prompt, engine, provider_label, img_format):
        saved_paths = []
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        with db() as c:
            for i, data in enumerate(image_bytes_list):
                filename = f"cardito_{stamp}_{i+1}.png"
                path = os.path.join(GALLERY_DIR, filename)
                with open(path, "wb") as f:
                    f.write(data)
                c.execute(
                    "INSERT INTO gallery(file_path,prompt,engine,provider,format,created_at) VALUES(?,?,?,?,?,?)",
                    (path, prompt, engine, provider_label, img_format, datetime.now().isoformat(timespec="seconds")))
                saved_paths.append(path)
        return saved_paths

    def _finish_image_generation(self, saved_paths, provider_label, error):
        self.busy = False
        self._stop_spinner()
        self.generate_btn.configure(state="normal", text=self.t("ui2_048_genera_immagini_u2728"))
        if error:
            messagebox.showerror(APP_NAME, "Generazione non riuscita.\n\n" + error)
            self.image_status.configure(text="Errore nella generazione. Controlla la configurazione.")
        else:
            self.image_status.configure(text=f"{len(saved_paths)} immagini generate con {provider_label}.")
            self.load_gallery()

    # ------------------------------------------------------------------
    # Image Studio - galleria
    # ------------------------------------------------------------------
    def load_gallery(self):
        for child in self.gallery_grid.winfo_children():
            child.destroy()
        self.image_thumbnails = []

        with db() as c:
            rows = c.execute(
                "SELECT id, file_path, prompt, provider, format, created_at FROM gallery ORDER BY id DESC LIMIT 60"
            ).fetchall()

        if not rows:
            self.label(self.gallery_grid, self.t("ui2_076_nessuna_immagine_generata_fino"),
                       10, MUTED).grid(row=0, column=0, padx=20, pady=20, sticky="w")
            return

        columns = 3
        for idx, (gallery_id, path, prompt, provider, fmt, created_at) in enumerate(rows):
            r, col = divmod(idx, columns)
            cell = tk.Frame(self.gallery_grid, bg=PANEL2, padx=8, pady=8)
            cell.grid(row=r, column=col, padx=8, pady=8, sticky="n")

            thumb_label = tk.Label(cell, bg=PANEL2, cursor="hand2")
            thumb_label.pack()
            if Image is not None and os.path.exists(path):
                try:
                    with Image.open(path) as im:
                        im = im.copy()
                        im.thumbnail((190, 190))
                        photo = ImageTk.PhotoImage(im)
                        self.image_thumbnails.append(photo)
                        thumb_label.configure(image=photo)
                except Exception:
                    thumb_label.configure(text="(anteprima non disponibile)", fg=MUTED, font=("Helvetica", 8))
            else:
                thumb_label.configure(text="(anteprima non disponibile)", fg=MUTED, font=("Helvetica", 8))
            # Clic sulla miniatura: apre l'immagine ingrandita in una finestra a parte.
            thumb_label.bind("<Button-1>", lambda e, p=path, pr=prompt: self.open_image_preview(p, pr))
            self._tt(thumb_label, self.t("tooltip_031"))

            caption = prompt if len(prompt) <= 60 else prompt[:57] + "..."
            caption_label = tk.Label(cell, text=caption, bg=PANEL2, fg=TEXT, font=("Helvetica", 8), wraplength=190,
                                     justify="left", cursor="hand2")
            caption_label.pack(anchor="w", pady=(6, 0))
            caption_label.bind("<Button-1>", lambda e, p=path, pr=prompt: self.open_image_preview(p, pr))
            self._tt(caption_label, self.t("tooltip_032"))
            tk.Label(cell, text=f"{provider} \u2022 {fmt}", bg=PANEL2, fg=MUTED,
                     font=("Helvetica", 7)).pack(anchor="w")

            actions_row = tk.Frame(cell, bg=PANEL2)
            actions_row.pack(fill="x", pady=(6, 0))
            reuse_btn = self.styled_button(actions_row, self.t("ui2_077_riusa_prompt"), lambda p=prompt: self.reuse_prompt(p),
                               bg=PURPLE, font=("Helvetica", 7), padx=6, pady=4,
                               borderwidth=2)
            reuse_btn.pack(side="left")
            self._tt(reuse_btn, self.t("tooltip_033"))
            export_btn = self.styled_button(actions_row, self.t("ui2_078_esporta_u2026"), lambda p=path: self.export_image(p),
                               bg=PANEL, font=("Helvetica", 7), padx=6, pady=4,
                               borderwidth=2)
            export_btn.pack(side="left", padx=(6, 0))
            self._tt(export_btn, self.t("tooltip_034"))
            delete_img_btn = self.styled_button(actions_row, self.t("ui2_069_elimina"), lambda gid=gallery_id, p=path: self.delete_image(gid, p),
                               bg=RED, font=("Helvetica", 7), padx=6, pady=4,
                               borderwidth=2)
            delete_img_btn.pack(side="left", padx=(6, 0))
            self._tt(delete_img_btn, self.t("tooltip_035"))

    def reuse_prompt(self, prompt):
        """Rimette il prompt di un'immagine della galleria nel campo di testo,
        cosi' l'utente puo' generarla di nuovo o usarla come base per variazioni."""
        self.prompt_box.delete("1.0", "end")
        self.prompt_box.insert("1.0", prompt)
        self.prompt_box.focus_set()
        self.image_status.configure(text="Prompt riutilizzato: modifica il testo e premi Genera immagini per riprovare.")

    def open_image_preview(self, path, prompt):
        """Apre l'immagine a dimensione piena (adattata allo schermo) in una finestra
        separata, per vederla meglio rispetto alla piccola miniatura in galleria."""
        if Image is None or not os.path.exists(path):
            messagebox.showerror(APP_NAME, self.t("msg_image_not_available_preview"))
            return

        win = tk.Toplevel(self.root)
        win.title("Anteprima immagine \u2022 CARDITO AI")
        win.configure(bg=BG)
        win.transient(self.root)

        try:
            with Image.open(path) as im:
                im = im.copy()
                max_w = int(self.root.winfo_screenwidth() * 0.85)
                max_h = int(self.root.winfo_screenheight() * 0.8)
                im.thumbnail((max_w, max_h))
                photo = ImageTk.PhotoImage(im)
        except Exception as e:
            win.destroy()
            messagebox.showerror(APP_NAME, self.t("msg_cannot_open_image").format(e=e))
            return

        # Manteniamo un riferimento sulla finestra stessa, altrimenti il garbage
        # collector elimina l'immagine e la finestra resta vuota.
        win._preview_photo = photo
        tk.Label(win, image=photo, bg=BG).pack(padx=16, pady=(16, 8))
        caption = prompt if len(prompt) <= 140 else prompt[:137] + "..."
        self.label(win, caption, 9, MUTED).pack(padx=16, pady=(0, 10))
        close_preview_btn = self.styled_button(win, self.t("ui2_072_chiudi"), win.destroy, bg=PANEL2, padx=14, pady=8,
                           font=("Helvetica", 9, "bold"))
        close_preview_btn.pack(pady=(0, 16))
        self._tt(close_preview_btn, self.t("tooltip_036"))
        win.bind("<Escape>", lambda e: win.destroy())

        win.update_idletasks()
        win.geometry(f"+{self.root.winfo_rootx()+60}+{self.root.winfo_rooty()+40}")

    def delete_image(self, gallery_id, file_path):
        """Elimina un'immagine dalla galleria (database + file su disco), con conferma dell'utente."""
        if not messagebox.askyesno(APP_NAME, "Eliminare definitivamente questa immagine dalla galleria?"):
            return
        with db() as c:
            c.execute("DELETE FROM gallery WHERE id=?", (gallery_id,))
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception as e:
            messagebox.showwarning(APP_NAME, self.t("msg_image_removed_disk_fail").format(e=e))
        self.load_gallery()

    def export_image(self, source_path):
        if not os.path.exists(source_path):
            messagebox.showerror(APP_NAME, self.t("msg_image_file_not_found"))
            return
        dest = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
            initialfile=os.path.basename(source_path),
        )
        if not dest:
            return
        try:
            if Image is not None and dest.lower().endswith((".jpg", ".jpeg")):
                with Image.open(source_path) as im:
                    im.convert("RGB").save(dest, "JPEG", quality=92)
            else:
                with open(source_path, "rb") as src, open(dest, "wb") as out:
                    out.write(src.read())
            messagebox.showinfo(APP_NAME, self.t("msg_image_exported_ok"))
        except Exception as e:
            messagebox.showerror(APP_NAME, self.t("msg_export_failed").format(e=e))

    # ------------------------------------------------------------------
    # Vista: Impostazioni (chat + Image Studio) - integrata nella sidebar,
    # stessa struttura scrollabile usata in Image Studio/Addestramento AI.
    # ------------------------------------------------------------------
    def _build_settings_view(self, parent):
        self.settings_view = tk.Frame(parent, bg=BG)

        titlebar = tk.Frame(self.settings_view, bg=BG)
        titlebar.pack(fill="x", pady=(0, 12))
        settings_title_lbl = self.label(titlebar, self.t("settings_title"), 16, TEXT, True)
        settings_title_lbl.pack(side="left")
        self._tr(settings_title_lbl, "settings_title")

        outer = tk.Frame(self.settings_view, bg=PANEL, highlightthickness=0)
        outer.pack(fill="both", expand=True)

        panel_canvas = tk.Canvas(outer, bg=PANEL, highlightthickness=0)
        panel_scroll = ttk.Scrollbar(outer, command=panel_canvas.yview)
        notebook_frame = tk.Frame(panel_canvas, bg=PANEL, padx=22, pady=20)
        panel_window_id = panel_canvas.create_window((0, 0), window=notebook_frame, anchor="nw")
        notebook_frame.bind("<Configure>", lambda e: panel_canvas.configure(scrollregion=panel_canvas.bbox("all")))
        panel_canvas.bind("<Configure>", lambda e: panel_canvas.itemconfigure(panel_window_id, width=e.width))
        panel_canvas.configure(yscrollcommand=panel_scroll.set)
        panel_canvas.pack(side="left", fill="both", expand=True)
        panel_scroll.pack(side="right", fill="y")
        self._bind_mousewheel_scroll(panel_canvas)

        # --- Sezione: Lingua dell'interfaccia ---
        self.label(notebook_frame, self.t("ui2_079_lingua_dell_interfaccia"), 10, PURPLE, True).pack(anchor="w")
        self.label(notebook_frame,
                   self.t("ui2_080_cambia_subito_la_lingua_di_men"),
                   8, MUTED, wraplength=470).pack(anchor="w", pady=(8, 8))
        lang_row = tk.Frame(notebook_frame, bg=PANEL)
        lang_row.pack(fill="x", pady=(0, 16))
        self._lang_code_by_name = {name: code for code, name in i18n.LANGUAGE_NAMES.items()}
        self._lang_name_by_code = dict(i18n.LANGUAGE_NAMES)
        self.lang_choice_name = tk.StringVar(
            value=self._lang_name_by_code.get(self.ui_lang.get(), i18n.LANGUAGE_NAMES["it"]))
        lang_combo = ttk.Combobox(lang_row, textvariable=self.lang_choice_name, state="readonly",
                                  values=list(i18n.LANGUAGE_NAMES.values()), font=("Helvetica", 9), width=24)
        lang_combo.pack(side="left")
        self._tt(lang_combo, self.t("tooltip_037"))

        def apply_chosen_language():
            chosen_name = self.lang_choice_name.get()
            code = self._lang_code_by_name.get(chosen_name, "it")
            self.ui_lang.set(code)
            set_setting("ui_lang", code)
            self._apply_language()
            self.lang_confirm_label.configure(text="\u2713 " + self.t("lang_applied"))
            self.root.after(2500, lambda: self.lang_confirm_label.configure(text=""))

        def on_language_change(_event=None):
            # Il cambio e' gia' immediato alla selezione dal menu: il pulsante
            # "Convalida lingua" serve come conferma esplicita e come modo per
            # ri-applicare la lingua (es. dopo aver riaperto le Impostazioni).
            apply_chosen_language()

        lang_combo.bind("<<ComboboxSelected>>", on_language_change)

        confirm_lang_btn = self.styled_button(lang_row, self.t("confirm_language_btn"), apply_chosen_language,
                                              bg=PURPLE, font=("Helvetica", 9, "bold"), padx=10, pady=6)
        confirm_lang_btn.pack(side="left", padx=(8, 0))
        self._tt(confirm_lang_btn, self.t("confirm_language_tooltip"))

        self.lang_confirm_label = self.label(lang_row, "", 9, GREEN, True)
        self.lang_confirm_label.pack(side="left", padx=(10, 0))

        # --- Sezione: System prompt / personalita' dell'assistente ---
        self.label(notebook_frame, self.t("ui2_081_personalita_dell_assistente_sy"), 10, PURPLE, True).pack(anchor="w")
        self.label(notebook_frame,
                   self.t("ui2_082_istruzioni_date_al_modello_pri"),
                   8, MUTED, wraplength=470).pack(anchor="w", pady=(8, 8))
        self.system_prompt_box = tk.Text(notebook_frame, height=5, bg=PANEL2, fg=TEXT,
                                         insertbackground=TEXT, wrap="word", relief="flat",
                                         padx=10, pady=8, font=("Helvetica", 10))
        self.system_prompt_box.insert("1.0", self.system_prompt)
        self.system_prompt_box.pack(fill="x")
        self._tt(self.system_prompt_box, self.t("tooltip_038"))
        reset_prompt_btn = self.styled_button(notebook_frame, self.t("ui2_083_ripristina_system_prompt_prede"),
                           self.reset_system_prompt, bg=PANEL2, font=("Helvetica", 8),
                           padx=8, pady=5, borderwidth=1)
        reset_prompt_btn.pack(anchor="w", pady=(6, 0))
        self._tt(reset_prompt_btn, self.t("tooltip_039"))

        # --- Sezione: AI locale (chat) ---
        self.label(notebook_frame, self.t("ui2_084_configurazione_chat_locale"), 10, PURPLE, True).pack(anchor="w", pady=(16, 0))
        self.label(notebook_frame, self.t("ui2_085_modello_ollama_es_qwen2_5_3b"), 9, MUTED).pack(anchor="w", pady=(10, 3))
        local_entry = tk.Entry(notebook_frame, textvariable=self.local_model, bg=PANEL2, fg=TEXT,
                               insertbackground=TEXT, relief="flat", width=52)
        local_entry.pack(fill="x", ipady=7)
        self._tt(local_entry, self.t("tooltip_040"))
        copy_cmd_btn = self.styled_button(notebook_frame, self.t("ui2_086_copia_comando_per_scaricare_il"), self.copy_command,
                           bg=PANEL2, padx=10, pady=7)
        copy_cmd_btn.pack(anchor="w", pady=8)
        self._tt(copy_cmd_btn, self.t("tooltip_041"))

        # --- Sezione: AI online (chat) ---
        self.label(notebook_frame, self.t("ui2_087_configurazione_chat_online"), 10, PURPLE, True).pack(anchor="w", pady=(16, 0))
        self.label(notebook_frame, self.t("ui2_088_endpoint_api_compatibile_opena"), 9, MUTED).pack(anchor="w", pady=(10, 3))
        url_entry = tk.Entry(notebook_frame, textvariable=self.online_url, bg=PANEL2, fg=TEXT,
                             insertbackground=TEXT, relief="flat", width=52)
        url_entry.pack(fill="x", ipady=7)
        self._tt(url_entry, self.t("tooltip_042"))
        self.label(notebook_frame, self.t("ui2_089_modello_online_dipende_dal_pro"), 9, MUTED).pack(anchor="w", pady=(10, 3))
        model_entry = tk.Entry(notebook_frame, textvariable=self.online_model, bg=PANEL2, fg=TEXT,
                               insertbackground=TEXT, relief="flat", width=52)
        model_entry.pack(fill="x", ipady=7)
        self._tt(model_entry, self.t("tooltip_043"))
        self.label(notebook_frame, self.t("ui2_090_chiave_api_chat_salvata_nel_po"), 9, MUTED).pack(anchor="w", pady=(10, 3))
        self.chat_key_entry = tk.Entry(notebook_frame, show="\u2022", bg=PANEL2, fg=TEXT, insertbackground=TEXT,
                                  relief="flat", width=52)
        self.chat_key_entry.pack(fill="x", ipady=7)
        self._tt(self.chat_key_entry, self.t("tooltip_044"))

        # --- Sezione: Image Studio ---
        self.label(notebook_frame, self.t("ui2_091_image_studio_u2022_provider_on"), 10, PURPLE, True).pack(anchor="w", pady=(16, 0))
        self.label(notebook_frame, self.t("ui2_092_modello_immagini_openai_es_gpt"), 9, MUTED).pack(anchor="w", pady=(10, 3))
        openai_model_entry = tk.Entry(notebook_frame, textvariable=self.openai_image_model, bg=PANEL2, fg=TEXT,
                                      insertbackground=TEXT, relief="flat", width=52)
        openai_model_entry.pack(fill="x", ipady=7)
        self._tt(openai_model_entry, self.t("tooltip_045"))
        self.label(notebook_frame, self.t("ui2_093_chiave_api_openai_immagini"), 9, MUTED).pack(anchor="w", pady=(10, 3))
        self.openai_key_entry = tk.Entry(notebook_frame, show="\u2022", bg=PANEL2, fg=TEXT, insertbackground=TEXT,
                                    relief="flat", width=52)
        self.openai_key_entry.pack(fill="x", ipady=7)
        self._tt(self.openai_key_entry, self.t("tooltip_046"))

        self.label(notebook_frame, self.t("ui2_094_endpoint_stability_ai"), 9, MUTED).pack(anchor="w", pady=(10, 3))
        stability_endpoint_entry = tk.Entry(notebook_frame, textvariable=self.stability_endpoint, bg=PANEL2, fg=TEXT,
                                            insertbackground=TEXT, relief="flat", width=52)
        stability_endpoint_entry.pack(fill="x", ipady=7)
        self._tt(stability_endpoint_entry, self.t("tooltip_047"))
        self.label(notebook_frame, self.t("ui2_095_chiave_api_stability_ai"), 9, MUTED).pack(anchor="w", pady=(10, 3))
        self.stability_key_entry = tk.Entry(notebook_frame, show="\u2022", bg=PANEL2, fg=TEXT, insertbackground=TEXT,
                                       relief="flat", width=52)
        self.stability_key_entry.pack(fill="x", ipady=7)
        self._tt(self.stability_key_entry, self.t("tooltip_048"))
        self.label(notebook_frame, self.t("ui2_096_tutte_le_chiavi_api_vengono_sa"),
                   8, MUTED).pack(anchor="w", pady=(5, 0))

        # --- Sezione: Memoria chat ---
        self.label(notebook_frame, self.t("ui2_097_memoria_chat"), 10, PURPLE, True).pack(anchor="w", pady=(16, 0))
        self.label(notebook_frame,
                   f"Contesto immediato: ultimi {self.context_messages_normal} messaggi mandati al modello "
                   f"({self.context_messages_low_ram} in modalita' Poca RAM). In aggiunta, ogni "
                   f"{self.memory_extract_every_normal} messaggi ({self.memory_extract_every_low_ram} in "
                   "modalita' Poca RAM) l'app chiede al modello di riassumere i fatti importanti della "
                   "conversazione e li salva come memoria a lungo termine, cosi' restano disponibili "
                   "anche dopo aver cancellato la cronologia o in conversazioni future.",
                   8, MUTED, wraplength=470).pack(anchor="w", pady=(8, 10))

        low_ram_check = tk.Checkbutton(
            notebook_frame, text=self.t("ui2_098_modalita_poca_ram_consigliata"),
            variable=self.low_ram_mode, onvalue=True, offvalue=False,
            command=lambda: set_setting("low_ram_mode", "1" if self.low_ram_mode.get() else "0"),
            bg=PANEL, fg=MUTED, selectcolor=PANEL2, activebackground=PANEL,
            activeforeground=TEXT, highlightthickness=0, bd=0,
            font=("Helvetica", 9), anchor="w", justify="left", wraplength=460,
        )
        low_ram_check.pack(fill="x", pady=(0, 10))
        self._tt(low_ram_check, self.t("tooltip_049"))

        self.memory_facts_count_label = self.label(notebook_frame, "", 8, MUTED)
        self.memory_facts_count_label.pack(anchor="w")
        self._refresh_memory_facts_count()
        clear_memory_btn = self.styled_button(notebook_frame, self.t("ui2_099_svuota_memoria_a_lungo_termine"), self.clear_memory_facts,
                           bg=PANEL2, padx=10, pady=7)
        clear_memory_btn.pack(anchor="w", pady=(8, 0))
        self._tt(clear_memory_btn, self.t("tooltip_050"))

        # --- Spazio di archiviazione e posizione dei dati (es. disco esterno) ---
        self.label(notebook_frame, self.t("ui2_100_spazio_di_archiviazione"), 9, MUTED, True).pack(anchor="w", pady=(18, 4))
        self.storage_size_label = self.label(notebook_frame, "", 9, TEXT)
        self.storage_size_label.pack(anchor="w")
        self.storage_location_label = self.label(notebook_frame, "", 8, MUTED, wraplength=460)
        self.storage_location_label.pack(anchor="w", pady=(2, 8))

        self.label(notebook_frame,
                   self.t("ui2_101_scegli_dove_l_ai_deve_salvare"),
                   8, MUTED, wraplength=470).pack(anchor="w", pady=(0, 8))
        storage_choice_row = tk.Frame(notebook_frame, bg=PANEL)
        storage_choice_row.pack(fill="x")
        self.storage_internal_btn = self.styled_button(
            storage_choice_row, self.t("ui2_102_u0001f4bb_memoria_interna_n_c"),
            lambda: self.set_storage_location("internal"),
            bg=PANEL2, justify="left", padx=10, pady=10, font=("Helvetica", 9, "bold"))
        self.storage_internal_btn.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self._tt(self.storage_internal_btn, self.t("tooltip_051"))
        self.storage_external_btn = self.styled_button(
            storage_choice_row, self.t("ui2_103_u0001f4be_memoria_esterna_n_d"),
            lambda: self.set_storage_location("external"),
            bg=PANEL2, justify="left", padx=10, pady=10, font=("Helvetica", 9, "bold"))
        self.storage_external_btn.pack(side="left", fill="x", expand=True, padx=(5, 0))
        self._tt(self.storage_external_btn, self.t("tooltip_052"))
        self._refresh_storage_info()

        # --- Sezione: Suggerimenti (tooltip) sui comandi ---
        self.label(notebook_frame, self.t("ui2_104_aiuto_e_spiegazioni"), 9, MUTED, True).pack(anchor="w", pady=(18, 4))
        self.label(notebook_frame,
                   self.t("ui2_105_mostra_un_breve_suggerimento_q"),
                   8, MUTED, wraplength=470).pack(anchor="w", pady=(0, 8))
        tooltips_check = tk.Checkbutton(
            notebook_frame, text=self.t("ui2_106_mostra_i_suggerimenti_tooltip"),
            variable=self.tooltips_enabled, onvalue=True, offvalue=False,
            command=lambda: set_setting("tooltips_enabled", "1" if self.tooltips_enabled.get() else "0"),
            bg=PANEL, fg=MUTED, selectcolor=PANEL2, activebackground=PANEL,
            activeforeground=TEXT, highlightthickness=0, bd=0,
            font=("Helvetica", 9), anchor="w", justify="left", wraplength=460,
        )
        tooltips_check.pack(fill="x", pady=(0, 10))
        self._tt(tooltips_check, self.t("tooltip_053"))

        self.label(notebook_frame,
                   self.t("ui2_107_mostra_accanto_alla_chat_un_pa"),
                   8, MUTED, wraplength=470).pack(anchor="w", pady=(8, 8))
        explain_check = tk.Checkbutton(
            notebook_frame, text=self.t("ui2_108_mostra_u201cspiegami_cosa_sta"),
            variable=self.explain_mode_enabled, onvalue=True, offvalue=False,
            command=lambda: (set_setting("explain_mode_enabled", "1" if self.explain_mode_enabled.get() else "0"),
                             self._update_explain_panel_visibility()),
            bg=PANEL, fg=MUTED, selectcolor=PANEL2, activebackground=PANEL,
            activeforeground=TEXT, highlightthickness=0, bd=0,
            font=("Helvetica", 9), anchor="w", justify="left", wraplength=460,
        )
        explain_check.pack(fill="x", pady=(0, 10))
        self._tt(explain_check, self.t("tooltip_054"))

        reonboard_btn = self.styled_button(notebook_frame, self.t("ui2_109_u0001f531_rivedi_l_introduzio"),
                           self._show_onboarding, bg=PANEL2, font=("Helvetica", 8), padx=8, pady=5, borderwidth=1)
        reonboard_btn.pack(anchor="w", pady=(0, 10))
        self._tt(reonboard_btn, self.t("tooltip_055"))

        self.settings_save_status = self.label(notebook_frame, "", 9, GREEN)
        self.settings_save_status.pack(anchor="w", pady=(10, 0))

        save_settings_btn = self.styled_button(notebook_frame, self.t("ui2_110_salva_impostazioni"), self.save_settings, bg=PURPLE,
                           padx=15, pady=9, font=("Helvetica", 10, "bold"))
        save_settings_btn.pack(fill="x", pady=(18, 0))
        self._tt(save_settings_btn, self.t("tooltip_056"))

    def _refresh_memory_facts_count(self):
        with db() as c:
            n = c.execute("SELECT COUNT(*) FROM memory_facts").fetchone()[0]
        if n == 0:
            self.memory_facts_count_label.configure(text="Nessun fatto salvato finora nella memoria a lungo termine.")
        else:
            self.memory_facts_count_label.configure(text=f"{n} fatti salvati nella memoria a lungo termine.")

    def clear_memory_facts(self):
        if not messagebox.askyesno(APP_NAME, "Svuotare tutta la memoria a lungo termine? "
                                              "I fatti appresi finora verranno eliminati."):
            return
        with db() as c:
            c.execute("DELETE FROM memory_facts")
        self._refresh_memory_facts_count()

    def _warn_if_storage_fallback(self):
        """Mostra un avviso visibile se all'avvio era configurata una memoria esterna
        ma non era raggiungibile (es. disco scollegato): l'app e' comunque partita
        normalmente usando la memoria interna, ma l'utente deve saperlo, altrimenti
        potrebbe credere di vedere i dati del disco esterno quando invece sta
        lavorando su una copia precedente nella memoria interna."""
        if STORAGE_RESOLUTION_STATUS == "fallback":
            messagebox.showwarning(
                APP_NAME,
                self.t("msg_external_storage_not_found").format(storage_dir=STORAGE_RESOLUTION_CONFIGURED_DIR))

    def _refresh_storage_info(self):
        """Aggiorna a video la dimensione dell'archivio sia nella memoria interna sia
        in quella esterna (se configurata), quale delle due e' effettivamente in uso
        in questa sessione, e quale dei due pulsanti appare selezionato. Mostrare
        entrambe le dimensioni (non solo quella attiva) serve a vedere quanto spazio
        occupa l'archivio esterno anche quando quel disco non e' collegato in questo
        momento (in tal caso lo spazio non e' calcolabile e viene segnalato)."""
        is_internal = os.path.abspath(APP_DIR) == os.path.abspath(DEFAULT_APP_DIR)

        internal_size = folder_size_bytes(DEFAULT_APP_DIR)
        lines = [f"Memoria interna: {format_bytes(internal_size)}"]

        configured_external_dir = None
        if os.path.exists(LOCATION_CONFIG_FILE):
            with open(LOCATION_CONFIG_FILE, "r", encoding="utf-8") as f:
                configured_external_dir = f.read().strip() or None
        if configured_external_dir:
            if os.path.isdir(configured_external_dir):
                ext_size = folder_size_bytes(configured_external_dir)
                lines.append(f"Memoria esterna: {format_bytes(ext_size)}  ({configured_external_dir})")
            else:
                lines.append(f"Memoria esterna: non raggiungibile ora  ({configured_external_dir})")
        self.storage_size_label.configure(text="\n".join(lines))

        if is_internal:
            where = (f"L'AI sta lavorando esclusivamente sulla memoria interna: tutta la "
                     f"cronologia, la memoria a lungo termine, la galleria e gli addestramenti "
                     f"vengono letti e salvati solo in {APP_DIR}.")
        else:
            where = (f"L'AI sta lavorando esclusivamente sulla memoria esterna: tutta la "
                     f"cronologia, la memoria a lungo termine, la galleria e gli addestramenti "
                     f"vengono letti e salvati solo in {APP_DIR}. La memoria interna non viene "
                     f"toccata finche' resti in questa modalita'.")
        self.storage_location_label.configure(text=where)
        self.set_button_selected(self.storage_internal_btn, is_internal)
        self.set_button_selected(self.storage_external_btn, not is_internal)

    def set_storage_location(self, choice):
        """Selettore a due stati richiamato dai pulsanti 'Memoria interna'/'Memoria
        esterna': gestisce sia il caso banale (si e' gia' in quella modalita', non fa
        nulla) sia il passaggio da una modalita' all'altra (copia i dati e aggiorna
        la configurazione, senza mai eliminare l'originale)."""
        is_internal = os.path.abspath(APP_DIR) == os.path.abspath(DEFAULT_APP_DIR)
        if choice == "internal":
            if is_internal:
                return  # gia' in modalita' interna, nulla da fare
            if not messagebox.askyesno(
                    APP_NAME,
                    "Tornare a usare la memoria interna (cartella sul Mac) dal prossimo avvio? "
                    "I dati nella memoria esterna attuale non verranno eliminati."):
                return
            try:
                if os.path.exists(LOCATION_CONFIG_FILE):
                    os.remove(LOCATION_CONFIG_FILE)
            except Exception as e:
                messagebox.showerror(APP_NAME, self.t("msg_config_update_failed").format(e=e))
                return
            messagebox.showinfo(APP_NAME, self.t("msg_restart_for_internal"))
            # L'etichetta/pulsante restano coerenti con il percorso ANCORA in uso in questa
            # sessione (il cambio effettivo richiede il riavvio): non aggiorniamo lo stato
            # selezionato finche' l'app non riparte con il nuovo percorso.
            return

        # choice == "external"
        if not is_internal:
            return  # gia' in modalita' esterna, nulla da fare
        chosen = filedialog.askdirectory(
            title="Scegli la cartella su disco esterno dove l'AI dovra' salvare i dati")
        if not chosen:
            return
        if not messagebox.askyesno(
                APP_NAME,
                f"Usare da ora la memoria esterna in '{chosen}'? L'intero archivio attuale "
                "(cronologia chat, memoria, galleria, addestramenti) verra' copiato li'. "
                "I dati nella memoria interna resteranno anche nella posizione originale come "
                "backup. Dopo la copia sara' necessario riavviare l'app."):
            return
        try:
            new_dir = move_app_data(chosen)
        except Exception as e:
            messagebox.showerror(APP_NAME, self.t("msg_external_storage_use_failed").format(e=e))
            return
        messagebox.showinfo(
            APP_NAME,
            self.t("msg_data_copied_restart").format(new_dir=new_dir))
        # Aggiorna subito la dimensione mostrata per la memoria esterna appena configurata
        # (il cambio di modalita' OPERATIVA effettiva resta comunque legato al riavvio).
        self._refresh_storage_info()

    def save_settings(self):
        new_system_prompt = self.system_prompt_box.get("1.0", "end").strip() or self.default_system_prompt
        self.system_prompt = new_system_prompt
        set_setting("system_prompt", new_system_prompt)
        set_setting("local_model", self.local_model.get().strip())
        set_setting("online_model", self.online_model.get().strip())
        set_setting("online_url", self.online_url.get().strip())
        set_setting("openai_image_model", self.openai_image_model.get().strip())
        set_setting("stability_endpoint", self.stability_endpoint.get().strip())
        try:
            if self.chat_key_entry.get().strip():
                keychain_set(CHAT_API_KEY_SERVICE, self.chat_key_entry.get().strip())
                self.chat_key_entry.delete(0, "end")
            if self.openai_key_entry.get().strip():
                keychain_set(OPENAI_IMAGE_KEY_SERVICE, self.openai_key_entry.get().strip())
                self.openai_key_entry.delete(0, "end")
            if self.stability_key_entry.get().strip():
                keychain_set(STABILITY_IMAGE_KEY_SERVICE, self.stability_key_entry.get().strip())
                self.stability_key_entry.delete(0, "end")
        except Exception as e:
            messagebox.showerror(APP_NAME, str(e))
            return
        self.update_engine_ui()
        self.update_image_studio_ui()
        self.settings_save_status.configure(text="\u2713 Impostazioni salvate.")
        self.root.after(2500, lambda: self.settings_save_status.configure(text=""))

    def reset_system_prompt(self):
        """Ripristina nel campo (non ancora salvato finche' non si preme 'Salva
        impostazioni') il system prompt predefinito dell'app."""
        self.system_prompt_box.delete("1.0", "end")
        self.system_prompt_box.insert("1.0", self.default_system_prompt)

    def copy_command(self):
        cmd = "ollama pull " + self.local_model.get().strip()
        self.root.clipboard_clear(); self.root.clipboard_append(cmd)
        messagebox.showinfo(APP_NAME, "Comando copiato:\n" + cmd + "\n\nIncollalo nell'app Terminale.")

    def on_close(self):
        # Salva il tempo trascorso in questa sessione nel totale cumulativo
        # prima di chiudere, cosi' una chiusura "normale" non perde nemmeno
        # i secondi maturati dall'ultimo tick periodico.
        elapsed = time.time() - self._demo_session_start
        if elapsed > 0:
            add_demo_seconds_used(elapsed)
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = CarditoAI(root)
    root.mainloop()
