#!/usr/bin/env python3
"""
CARDITO AI - modulo Image Studio
Generazione immagini: motore locale (Stable Diffusion 1.5 via diffusers,
ottimizzato per Apple Silicon) e motore online (OpenAI, Stability AI).

Questo modulo e' isolato dall'app principale: il modello locale viene
caricato (lazy load) solo alla prima generazione locale richiesta, cosi'
l'avvio di CARDITO AI resta leggero sugli 8 GB di RAM del Mac M1.
"""
import base64
import io
import json
import os
import urllib.request
import urllib.error
from PIL import Image

# Compatibile sia con Pillow recenti (Image.Resampling.LANCZOS) sia con
# versioni piu' vecchie (solo Image.LANCZOS).
try:
    _LANCZOS = Image.Resampling.LANCZOS
except AttributeError:
    _LANCZOS = Image.LANCZOS

# ---------------------------------------------------------------------------
# Costanti
# ---------------------------------------------------------------------------
SD15_MODEL_ID = "runwayml/stable-diffusion-v1-5"

FORMAT_SIZES = {
    "1:1": (512, 512),      # Quadrato - dimensione nativa SD1.5, la piu' leggera
    "16:9": (768, 448),     # Orizzontale (arrotondato a multipli di 8)
    "9:16": (448, 768),     # Verticale
}

# Dimensioni richieste alle API online (seguono le proporzioni consentite dai provider)
ONLINE_FORMAT_SIZES = {
    "1:1": "1024x1024",
    "16:9": "1792x1024",
    "9:16": "1024x1792",
}

STABILITY_ASPECT_RATIOS = {
    "1:1": "1:1",
    "16:9": "16:9",
    "9:16": "9:16",
}


# ---------------------------------------------------------------------------
# Risoluzione immagine: preset rapidi + possibilita' di inserimento manuale
# ---------------------------------------------------------------------------
RESOLUTION_PRESETS = {
    "bassa": 512,
    "media": 768,
    "alta": 1024,
}


def _snap_to_multiple_of_8(value):
    """SD1.5 richiede dimensioni multiple di 8; arrotonda al multiplo piu' vicino (min 64)."""
    value = max(64, int(value))
    return max(64, (value // 8) * 8)


def resolve_resolution(img_format="1:1", preset="media", custom_width=None, custom_height=None):
    """
    Calcola (width, height) finali per la generazione, sia locale che online.
    - Se custom_width/custom_height sono forniti (> 0), hanno la precedenza assoluta
      e vengono usati entrambi (arrotondati a multipli di 8 per compatibilita' con SD1.5).
    - Altrimenti si usa il preset (bassa/media/alta) come lato lungo, mantenendo le
      proporzioni del formato scelto (1:1, 16:9, 9:16).
    """
    if custom_width and custom_height:
        return _snap_to_multiple_of_8(custom_width), _snap_to_multiple_of_8(custom_height)

    base = RESOLUTION_PRESETS.get(preset, RESOLUTION_PRESETS["media"])
    if img_format == "16:9":
        w, h = base, round(base * 9 / 16)
    elif img_format == "9:16":
        w, h = round(base * 9 / 16), base
    else:
        w, h = base, base
    return _snap_to_multiple_of_8(w), _snap_to_multiple_of_8(h)


class LocalEngineUnavailable(RuntimeError):
    """Il motore locale non e' installato o non e' disponibile sull'hardware corrente."""


class OnlineEngineError(RuntimeError):
    """Errore nella generazione online (rete, chiave API, provider)."""


# ---------------------------------------------------------------------------
# Motore locale - Stable Diffusion 1.5 (diffusers), ottimizzato per Apple Silicon
# ---------------------------------------------------------------------------
class LocalImageEngine:
    """
    Carica e mantiene in memoria una singola pipeline Stable Diffusion 1.5
    text-to-image, e una pipeline img2img (per la modifica guidata da
    un'immagine di riferimento) creata a partire dai pesi gia' caricati,
    senza duplicare il consumo di RAM.
    Il caricamento avviene solo alla prima chiamata a generate()/generate_img2img()
    (lazy load). Chiamare unload() per liberare la RAM quando il motore locale
    non serve (es. mentre si usa la chat con un modello Ollama pesante).
    """

    def __init__(self, status_callback=None, progress_callback=None):
        self._pipe = None
        self._img2img_pipe = None
        self._status_callback = status_callback or (lambda msg: None)
        self._progress_callback = progress_callback or (lambda done, total: None)

    def _report(self, msg):
        self._status_callback(msg)

    def _report_progress(self, done, total):
        self._progress_callback(done, total)

    def is_loaded(self):
        return self._pipe is not None

    def _load(self):
        if self._pipe is not None:
            return
        self._report("Caricamento modello Stable Diffusion 1.5 (prima esecuzione, puo' richiedere tempo)...")
        try:
            import torch
            from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
        except ImportError as e:
            raise LocalEngineUnavailable(
                "Dipendenze per la generazione locale non installate. "
                "Esegui: pip3 install torch diffusers transformers accelerate safetensors "
                "(dettaglio: " + str(e) + ")"
            )

        # Apple Silicon: usa il backend Metal (mps) se disponibile, altrimenti CPU.
        if torch.backends.mps.is_available():
            device = "mps"
            dtype = torch.float16
        else:
            device = "cpu"
            dtype = torch.float32
            self._report("Backend Metal (mps) non disponibile: la generazione su CPU sara' piu' lenta.")

        pipe = StableDiffusionPipeline.from_pretrained(
            SD15_MODEL_ID,
            torch_dtype=dtype,
            safety_checker=None,          # risparmia RAM; mantiene comunque le linee guida dei provider online
        )
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe = pipe.to(device)

        # Ottimizzazioni specifiche per RAM limitata (8 GB):
        # Ogni chiamata e' protetta da try/except: alcune versioni di diffusers
        # non espongono tutti questi metodi sulla pipeline, e in tal caso
        # l'ottimizzazione viene semplicemente saltata senza bloccare la generazione.
        try:
            pipe.enable_attention_slicing()   # riduce il picco di memoria durante l'attenzione
        except Exception:
            pass
        try:
            pipe.enable_vae_slicing()         # decodifica il VAE a blocchi
        except Exception:
            pass
        try:
            pipe.enable_vae_tiling()          # utile per i formati non quadrati (16:9 / 9:16)
        except Exception:
            pass

        self._pipe = pipe
        self._device = device
        self._report("Modello locale pronto.")

    def _load_img2img(self):
        """Crea la pipeline img2img a partire dai componenti gia' caricati da _load()
        (stesso UNet/VAE/text encoder): from_pipe non duplica i pesi in RAM, costruisce
        solo il wrapper con la logica image-to-image."""
        self._load()
        if self._img2img_pipe is not None:
            return
        from diffusers import StableDiffusionImg2ImgPipeline
        self._img2img_pipe = StableDiffusionImg2ImgPipeline.from_pipe(self._pipe)
        self._report("Modello locale (modalita' image-to-image) pronto.")

    def unload(self):
        """Libera la RAM occupata dal modello locale (es. prima di usare una chat pesante)."""
        if self._img2img_pipe is not None:
            del self._img2img_pipe
            self._img2img_pipe = None
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            try:
                import torch
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass
            self._report("Modello locale scaricato dalla memoria.")

    def generate(self, prompt, img_format="1:1", n_images=4, steps=22, guidance=7.0, negative_prompt="",
                 resolution_preset="media", custom_width=None, custom_height=None):
        """
        Genera n_images immagini PIL.Image per il prompt indicato.
        steps=22 e guidance=7.0 sono un compromesso qualita'/velocita' pensato per M1 8GB;
        su formati non quadrati le immagini vengono generate una alla volta per contenere la RAM.

        La risoluzione finale e' decisa da resolve_resolution(): se custom_width/custom_height
        sono specificati hanno la precedenza, altrimenti si usa il preset bassa/media/alta.
        Attenzione: risoluzioni "alta" o personalizzate elevate aumentano molto il tempo di
        generazione e l'uso di RAM su un Mac M1 con 8 GB.
        """
        self._load()
        width, height = resolve_resolution(img_format, resolution_preset, custom_width, custom_height)

        images = []
        # Generiamo le immagini una per una (batch=1): e' piu' lento rispetto a un batch
        # unico, ma mantiene il picco di RAM sotto controllo su una macchina da 8 GB.
        for i in range(n_images):
            self._report(f"Generazione locale: immagine {i + 1} di {n_images}...")
            result = self._pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance,
                num_images_per_prompt=1,
            )
            images.append(result.images[0])
            self._report_progress(i + 1, n_images)
        self._report("Generazione locale completata.")
        return images

    def generate_img2img(self, prompt, reference_image, strength=0.6, n_images=4, steps=28, guidance=7.0,
                          negative_prompt="", img_format="1:1", resolution_preset="media",
                          custom_width=None, custom_height=None, fast_mode=True,
                          fast_mode_scale=0.65, fast_mode_steps_factor=0.7, fast_mode_min_steps=14):
        """
        Genera n_images varianti PIL.Image partendo da un'immagine di riferimento
        (reference_image: PIL.Image) e dal prompt indicato ("prendi spunto da questa
        immagine ed applica queste modifiche/stile").

        strength (0.0-1.0) controla quanto ci si allontana dall'immagine originale:
        valori bassi (es. 0.3) restano molto fedeli all'originale, valori alti
        (es. 0.8) lasciano piu' liberta' creativa al prompt. 0.6 e' un compromesso
        ragionevole tra somiglianza e capacita' di seguire il prompt.

        fast_mode (default True): la generazione vera e propria avviene a una
        risoluzione interna ridotta (width/height finali moltiplicati per
        fast_mode_scale, arrotondati a multipli di 8), poi il risultato viene
        riportato alla risoluzione finale richiesta con un upscale di qualita'
        (Lanczos). Anche il numero di step viene ridotto (steps * fast_mode_steps_factor,
        mai sotto fast_mode_min_steps). Disattivabile passando fast_mode=False per
        avere la massima nitidezza/qualita' nativa del motore SD.
        """
        self._load_img2img()
        target_width, target_height = resolve_resolution(
            img_format, resolution_preset, custom_width, custom_height
        )

        if fast_mode:
            gen_width = _snap_to_multiple_of_8(target_width * fast_mode_scale)
            gen_height = _snap_to_multiple_of_8(target_height * fast_mode_scale)
            effective_steps = max(fast_mode_min_steps, round(steps * fast_mode_steps_factor))
        else:
            gen_width, gen_height = target_width, target_height
            effective_steps = steps

        init_image = reference_image.convert("RGB").resize((gen_width, gen_height))

        images = []
        for i in range(n_images):
            self._report(f"Generazione locale (da immagine di riferimento): {i + 1} di {n_images}...")
            result = self._img2img_pipe(
                prompt=prompt,
                negative_prompt=negative_prompt or None,
                image=init_image,
                strength=strength,
                num_inference_steps=effective_steps,
                guidance_scale=guidance,
                num_images_per_prompt=1,
            )
            out_image = result.images[0]
            if fast_mode and (gen_width, gen_height) != (target_width, target_height):
                out_image = out_image.resize((target_width, target_height), _LANCZOS)
            images.append(out_image)
            self._report_progress(i + 1, n_images)
        self._report("Generazione locale da immagine di riferimento completata.")
        return images


# ---------------------------------------------------------------------------
# Motore online - provider multipli (OpenAI, Stability AI)
# ---------------------------------------------------------------------------
def generate_openai(prompt, api_key, img_format="1:1", n_images=4, model="gpt-image-1",
                     resolution_preset="media", custom_width=None, custom_height=None):
    """Genera immagini tramite l'API immagini di OpenAI. Restituisce una lista di bytes PNG/JPEG."""
    if not api_key:
        raise OnlineEngineError("Manca la chiave API OpenAI. Inseriscila in Impostazioni > Image Studio.")
    if custom_width and custom_height:
        # L'API OpenAI accetta solo alcune dimensioni fisse: scegliamo quella piu' vicina
        # alle dimensioni personalizzate richieste, mantenendo l'orientamento.
        if custom_width == custom_height:
            size = "1024x1024"
        elif custom_width > custom_height:
            size = "1792x1024"
        else:
            size = "1024x1792"
    else:
        size = ONLINE_FORMAT_SIZES.get(img_format, "1024x1024")
    url = "https://api.openai.com/v1/images/generations"
    payload = {
        "model": model,
        "prompt": prompt,
        "size": size,
        "n": min(n_images, 4),  # alcuni modelli limitano n a 1-4 per richiesta
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:700]
        raise OnlineEngineError(f"Errore API OpenAI ({e.code}): {detail}")
    except urllib.error.URLError as e:
        raise OnlineEngineError("Connessione a OpenAI non riuscita: " + str(e))

    out = []
    for item in data.get("data", []):
        if "b64_json" in item:
            out.append(base64.b64decode(item["b64_json"]))
        elif "url" in item:
            with urllib.request.urlopen(item["url"], timeout=60) as img_r:
                out.append(img_r.read())
    if not out:
        raise OnlineEngineError("OpenAI non ha restituito immagini valide.")
    return out


def generate_stability(prompt, api_key, img_format="1:1", n_images=4,
                        model_endpoint="https://api.stability.ai/v2beta/stable-image/generate/core",
                        custom_width=None, custom_height=None):
    """Genera immagini tramite l'API di Stability AI. Restituisce una lista di bytes immagine."""
    if not api_key:
        raise OnlineEngineError("Manca la chiave API Stability AI. Inseriscila in Impostazioni > Image Studio.")
    aspect_ratio = STABILITY_ASPECT_RATIOS.get(img_format, "1:1")

    out = []
    # L'endpoint "core" di Stability restituisce un'immagine per chiamata:
    # per ottenere N varianti si effettuano N richieste.
    for _ in range(n_images):
        boundary = "----CarditoAIBoundary"
        fields = {"prompt": prompt, "aspect_ratio": aspect_ratio, "output_format": "png"}
        if custom_width and custom_height:
            # L'endpoint "core" non accetta width/height espliciti: la risoluzione
            # personalizzata viene applicata in post-elaborazione (ridimensionamento)
            # lato app dopo il download, mantenuta qui solo come informazione.
            pass
        body = io.BytesIO()
        for key, value in fields.items():
            body.write(f"--{boundary}\r\n".encode())
            body.write(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
            body.write(f"{value}\r\n".encode())
        body.write(f"--{boundary}--\r\n".encode())

        req = urllib.request.Request(
            model_endpoint, data=body.getvalue(),
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Authorization": "Bearer " + api_key,
                "Accept": "image/*",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out.append(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:700]
            raise OnlineEngineError(f"Errore API Stability AI ({e.code}): {detail}")
        except urllib.error.URLError as e:
            raise OnlineEngineError("Connessione a Stability AI non riuscita: " + str(e))
    return out


def _pil_to_png_bytes(pil_image):
    """Serializza un'immagine PIL in bytes PNG, in RGBA (richiesto dall'endpoint edits di OpenAI)."""
    buf = io.BytesIO()
    pil_image.convert("RGBA").save(buf, format="PNG")
    return buf.getvalue()


def generate_openai_img2img(prompt, api_key, reference_image, img_format="1:1", n_images=4,
                             model="gpt-image-1", resolution_preset="media",
                             custom_width=None, custom_height=None):
    """
    Genera immagini 'prendendo spunto' da un'immagine di riferimento tramite l'endpoint
    di modifica immagini di OpenAI (images/edits): l'immagine di riferimento viene inviata
    insieme al prompt, che descrive lo stile/le modifiche da applicare.
    reference_image: PIL.Image.
    """
    if not api_key:
        raise OnlineEngineError("Manca la chiave API OpenAI. Inseriscila in Impostazioni > Image Studio.")
    if custom_width and custom_height:
        if custom_width == custom_height:
            size = "1024x1024"
        elif custom_width > custom_height:
            size = "1792x1024"
        else:
            size = "1024x1792"
    else:
        size = ONLINE_FORMAT_SIZES.get(img_format, "1024x1024")

    image_bytes = _pil_to_png_bytes(reference_image)
    url = "https://api.openai.com/v1/images/edits"
    boundary = "----CarditoAIBoundary"
    body = io.BytesIO()

    def write_field(name, value):
        body.write(f"--{boundary}\r\n".encode())
        body.write(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.write(f"{value}\r\n".encode())

    write_field("model", model)
    write_field("prompt", prompt)
    write_field("size", size)
    write_field("n", str(min(n_images, 4)))

    body.write(f"--{boundary}\r\n".encode())
    body.write(b'Content-Disposition: form-data; name="image"; filename="reference.png"\r\n')
    body.write(b"Content-Type: image/png\r\n\r\n")
    body.write(image_bytes)
    body.write(b"\r\n")
    body.write(f"--{boundary}--\r\n".encode())

    req = urllib.request.Request(
        url, data=body.getvalue(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                 "Authorization": "Bearer " + api_key},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:700]
        raise OnlineEngineError(f"Errore API OpenAI (modifica immagine, {e.code}): {detail}")
    except urllib.error.URLError as e:
        raise OnlineEngineError("Connessione a OpenAI non riuscita: " + str(e))

    out = []
    for item in data.get("data", []):
        if "b64_json" in item:
            out.append(base64.b64decode(item["b64_json"]))
        elif "url" in item:
            with urllib.request.urlopen(item["url"], timeout=60) as img_r:
                out.append(img_r.read())
    if not out:
        raise OnlineEngineError("OpenAI non ha restituito immagini valide per la modifica.")
    return out


def generate_stability_img2img(prompt, api_key, reference_image, strength=0.65, n_images=4,
                                model_endpoint="https://api.stability.ai/v2beta/stable-image/generate/core"):
    """
    Genera immagini 'prendendo spunto' da un'immagine di riferimento tramite l'endpoint
    image-to-image di Stability AI (SDXL): usa lo stesso endpoint "core" ma passa anche
    l'immagine di partenza e lo "strength" (quanto allontanarsi dall'originale).
    reference_image: PIL.Image.
    """
    if not api_key:
        raise OnlineEngineError("Manca la chiave API Stability AI. Inseriscila in Impostazioni > Image Studio.")

    image_bytes = _pil_to_png_bytes(reference_image)
    out = []
    for _ in range(n_images):
        boundary = "----CarditoAIBoundary"
        fields = {"prompt": prompt, "strength": str(strength), "output_format": "png", "mode": "image-to-image"}
        body = io.BytesIO()
        for key, value in fields.items():
            body.write(f"--{boundary}\r\n".encode())
            body.write(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
            body.write(f"{value}\r\n".encode())
        body.write(f"--{boundary}\r\n".encode())
        body.write(b'Content-Disposition: form-data; name="image"; filename="reference.png"\r\n')
        body.write(b"Content-Type: image/png\r\n\r\n")
        body.write(image_bytes)
        body.write(b"\r\n")
        body.write(f"--{boundary}--\r\n".encode())

        req = urllib.request.Request(
            model_endpoint, data=body.getvalue(),
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Authorization": "Bearer " + api_key,
                "Accept": "image/*",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out.append(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:700]
            raise OnlineEngineError(f"Errore API Stability AI (image-to-image, {e.code}): {detail}")
        except urllib.error.URLError as e:
            raise OnlineEngineError("Connessione a Stability AI non riuscita: " + str(e))
    return out


def generate_online(provider, prompt, api_key, img_format="1:1", n_images=4,
                     openai_model="gpt-image-1", stability_endpoint=None,
                     resolution_preset="media", custom_width=None, custom_height=None):
    """Punto di ingresso unico per il motore online; sceglie il provider configurato."""
    if provider == "openai":
        return generate_openai(prompt, api_key, img_format, n_images, model=openai_model,
                                resolution_preset=resolution_preset,
                                custom_width=custom_width, custom_height=custom_height)
    elif provider == "stability":
        kwargs = {}
        if stability_endpoint:
            kwargs["model_endpoint"] = stability_endpoint
        if custom_width and custom_height:
            kwargs["custom_width"] = custom_width
            kwargs["custom_height"] = custom_height
        return generate_stability(prompt, api_key, img_format, n_images, **kwargs)
    else:
        raise OnlineEngineError(f"Provider online non riconosciuto: {provider}")


def generate_online_img2img(provider, prompt, api_key, reference_image, img_format="1:1", n_images=4,
                             openai_model="gpt-image-1", stability_endpoint=None, strength=0.6,
                             resolution_preset="media", custom_width=None, custom_height=None):
    """Punto di ingresso unico per la modifica guidata da immagine di riferimento online;
    sceglie il provider configurato. reference_image: PIL.Image."""
    if provider == "openai":
        return generate_openai_img2img(prompt, api_key, reference_image, img_format, n_images,
                                        model=openai_model, resolution_preset=resolution_preset,
                                        custom_width=custom_width, custom_height=custom_height)
    elif provider == "stability":
        kwargs = {}
        if stability_endpoint:
            kwargs["model_endpoint"] = stability_endpoint
        return generate_stability_img2img(prompt, api_key, reference_image, strength=strength,
                                           n_images=n_images, **kwargs)
    else:
        raise OnlineEngineError(f"Provider online non riconosciuto: {provider}")



# ---------------------------------------------------------------------------
# Addestramento personalizzato (Textual Inversion) - "insegna" un soggetto o
# uno stile al modello locale, a partire da poche immagini di esempio.
# Pensato per essere lanciato dall'interfaccia (sezione "Addestramento AI"),
# non da riga di comando: tutta la logica resta qui, l'app chiama solo
# train_textual_inversion() da un thread in background.
# ---------------------------------------------------------------------------

# Limiti prudenti di default: pensati per restare gestibili su un Mac M1 8GB
# senza che un utente poco esperto blocchi il computer per troppo tempo.
# Volutamente conservativi: un utente avanzato puo' comunque alzarli, ma il
# valore di partenza nell'interfaccia resta sempre dentro questi limiti.
TRAINING_LIMITS = {
    "max_images": 20,
    "min_images": 3,
    "max_steps": 1500,
    "min_steps": 100,
    "default_steps": 800,
    "default_resolution": 384,  # valore di partenza prudente, piu' leggero del 512 nativo SD1.5
}

# Preset di risoluzione per il training: piu' basso = molto piu' leggero in RAM/VRAM
# ma il modello apprende meno dettaglio del soggetto/stile. 256px e' pensato apposta
# per Mac con 8GB di RAM che vanno in errore di memoria anche a 384/512px.
TRAINING_RESOLUTION_PRESETS = {
    "minima": 192,
    "bassa": 256,
    "media": 384,
    "alta": 512,
}


class TrainingError(RuntimeError):
    """Errore durante l'addestramento personalizzato (Textual Inversion)."""


def _embeddings_dir(app_support_dir):
    path = os.path.join(app_support_dir, "embeddings")
    os.makedirs(path, exist_ok=True)
    return path


def list_trained_concepts(app_support_dir):
    """Elenca i nomi dei concetti (soggetti/stili) gia' addestrati e salvati su disco."""
    folder = _embeddings_dir(app_support_dir)
    names = []
    for fname in os.listdir(folder):
        if fname.endswith(".pt"):
            names.append(os.path.splitext(fname)[0])
    return sorted(names)


def get_trained_concept_info(app_support_dir, concept_name):
    """
    Legge i metadati salvati per un concetto gia' addestrato, SENZA caricare il
    modello Stable Diffusion e SENZA generare alcuna immagine: serve a mostrare
    nell'interfaccia se il training e' andato bene (andamento della loss) e dove
    si trova l'eventuale immagine di verifica generata a fine addestramento.

    Restituisce un dizionario con: placeholder_token, steps, resolution, n_images,
    loss_start, loss_end, loss_improved, loss_history, test_image_path, trained_at.
    Le voci assenti (es. embedding salvati con una versione precedente di questo
    modulo, prima dell'introduzione di questi metadati) sono restituite come None.
    """
    import torch
    path = os.path.join(_embeddings_dir(app_support_dir), f"{concept_name}.pt")
    if not os.path.exists(path):
        return None
    data = torch.load(path, map_location="cpu")
    keys = ["placeholder_token", "steps", "resolution", "n_images", "loss_start",
            "loss_end", "loss_improved", "loss_history", "test_image_path", "trained_at"]
    return {k: data.get(k) for k in keys}


def delete_trained_concept(app_support_dir, concept_name):
    path = os.path.join(_embeddings_dir(app_support_dir), f"{concept_name}.pt")
    test_path = os.path.join(_embeddings_dir(app_support_dir), f"{concept_name}_test.png")
    if os.path.exists(path):
        os.remove(path)
    if os.path.exists(test_path):
        os.remove(test_path)


def train_textual_inversion(local_engine, concept_name, image_paths, app_support_dir,
                             steps=None, status_callback=None, progress_callback=None,
                             resolution=None, loss_callback=None, run_test_generation=True,
                             test_prompt_template="una foto di {token}"):
    """
    Addestra un nuovo "embedding" (Textual Inversion) che insegna al modello locale
    un soggetto/stile a partire da alcune immagini di esempio, riusando i pesi gia'
    caricati da LocalImageEngine (stesso modello usato per generare le immagini),
    cosi' da non raddoppiare l'uso di RAM.

    - local_engine: istanza di LocalImageEngine (verra' caricata se non lo e' gia').
    - resolution: dimensione (in pixel, lato quadrato) usata per il training.
      Valori piu' bassi (es. 256) riducono molto il picco di memoria GPU, utile
      su Mac con 8GB di RAM che incontrano errori "Insufficient Memory" durante
      l'addestramento, a scapito della quantita' di dettaglio che il modello
      riesce ad apprendere. Se non specificato usa TRAINING_LIMITS["default_resolution"].

      appreso (es. "miostile"). Deve essere un singolo token semplice.
    - image_paths: lista di percorsi alle immagini di esempio (3-20 immagini).
    - app_support_dir: cartella dati dell'app, dove viene salvato il file embedding
      risultante (in una sottocartella "embeddings/").
    - steps: numero di step di addestramento; se non specificato usa il default
      prudente. Viene sempre vincolato dentro TRAINING_LIMITS per sicurezza.
    - progress_callback: funzione opzionale chiamata a ogni step come
      progress_callback(step_corrente, step_totali), per aggiornare una barra di
      avanzamento nell'interfaccia senza dover analizzare i messaggi di testo.
    - loss_callback: funzione opzionale chiamata a ogni step come
      loss_callback(step_corrente, step_totali, loss_valore), per poter disegnare
      un grafico/andamento della loss nell'interfaccia e capire se il training
      sta effettivamente convergendo (loss che tende a scendere) o non sta
      imparando nulla (loss stabile/piatta o che risale).
    - run_test_generation: se True (default), al termine dell'addestramento genera
      automaticamente un'immagine di verifica usando il token appena imparato,
      cosi' si vede subito "cosa" il modello ha effettivamente appreso senza
      dover aprire manualmente Image Studio dopo.
    - test_prompt_template: prompt usato per l'immagine di verifica; "{token}"
      viene sostituito con il placeholder appreso (es. "<miostile>").

    Restituisce un dizionario con: path (file .pt), loss_history (lista di
    valori di loss, uno per step), test_image_path (percorso dell'immagine di
    verifica generata, o None se run_test_generation=False).
    """
    report = status_callback or (lambda msg: None)
    report_progress = progress_callback or (lambda step, total: None)
    report_loss = loss_callback or (lambda step, total, loss: None)

    if not concept_name or not concept_name.strip().isalnum():
        raise TrainingError("Il nome del soggetto/stile deve essere una singola parola (solo lettere/numeri).")

    n_images = len(image_paths)
    if n_images < TRAINING_LIMITS["min_images"]:
        raise TrainingError(
            f"Servono almeno {TRAINING_LIMITS['min_images']} immagini di esempio (fornite: {n_images}).")
    if n_images > TRAINING_LIMITS["max_images"]:
        raise TrainingError(
            f"Troppe immagini: il limite e' {TRAINING_LIMITS['max_images']} per addestramento "
            f"(fornite: {n_images}). Riduci il numero di immagini selezionate.")

    steps = TRAINING_LIMITS["default_steps"] if steps is None else steps
    steps = max(TRAINING_LIMITS["min_steps"], min(TRAINING_LIMITS["max_steps"], int(steps)))

    try:
        import torch
        import torch.nn.functional as F
        from torchvision import transforms
    except ImportError as e:
        raise TrainingError(
            "Dipendenze per l'addestramento non installate. Esegui: "
            "pip3 install torch torchvision (dettaglio: " + str(e) + ")"
        )

    local_engine._load()  # riusa la pipeline text-to-image gia' caricata (stessi pesi, niente RAM raddoppiata)
    pipe = local_engine._pipe
    device = local_engine._device

    report(f"Preparazione addestramento per \'{concept_name}\' ({n_images} immagini, {steps} step)...")

    placeholder_token = f"<{concept_name}>"
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder

    num_added = tokenizer.add_tokens(placeholder_token)
    if num_added == 0:
        raise TrainingError(
            f"Il nome \'{concept_name}\' e' gia' stato usato per un addestramento precedente. "
            "Scegli un altro nome, oppure elimina prima quello esistente."
        )
    placeholder_id = tokenizer.convert_tokens_to_ids(placeholder_token)

    # Inizializza il nuovo embedding partendo da un token generico esistente ("oggetto"),
    # cosi' l'addestramento parte da un punto ragionevole invece che da rumore puro.
    text_encoder.resize_token_embeddings(len(tokenizer))
    init_token_id = tokenizer.convert_tokens_to_ids(tokenizer.tokenize("oggetto")[0])
    with torch.no_grad():
        text_encoder.get_input_embeddings().weight[placeholder_id] = \
            text_encoder.get_input_embeddings().weight[init_token_id].clone()

    embedding_layer = text_encoder.get_input_embeddings()
    embedding_layer.weight.requires_grad_(True)
    optimizer = torch.optim.AdamW([embedding_layer.weight], lr=5e-4)

    resolution = resolution or TRAINING_LIMITS["default_resolution"]
    preprocess = transforms.Compose([
        transforms.Resize((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    from PIL import Image as PILImage
    # Codifica le immagini UNA ALLA VOLTA (non in un unico batch) per contenere il
    # picco di memoria GPU durante l'encoding VAE: su Mac M1 8GB, codificare tutte le
    # immagini insieme puo' saturare la memoria MPS disponibile. I latent risultanti
    # vengono tenuti in CPU e spostati sul device solo quando servono nel ciclo sotto.
    latents_cpu = []
    for p in image_paths:
        img = PILImage.open(p).convert("RGB")
        single_pixel_values = preprocess(img).unsqueeze(0).to(device, dtype=pipe.vae.dtype)
        with torch.no_grad():
            single_latent = pipe.vae.encode(single_pixel_values).latent_dist.sample() * pipe.vae.config.scaling_factor
        latents_cpu.append(single_latent.detach().cpu())
        del single_pixel_values, single_latent
        if device == "mps":
            torch.mps.empty_cache()

    caption = f"una foto di {placeholder_token}"

    loss_history = []
    for step in range(steps):
        idx = step % n_images
        latent = latents_cpu[idx].to(device, dtype=pipe.vae.dtype)
        noise = torch.randn_like(latent)
        timesteps = torch.randint(0, pipe.scheduler.config.num_train_timesteps, (1,), device=device)
        noisy_latent = pipe.scheduler.add_noise(latent, noise, timesteps)

        text_inputs = tokenizer(caption, padding="max_length", truncation=True,
                                 max_length=tokenizer.model_max_length, return_tensors="pt").to(device)
        encoder_hidden_states = text_encoder(text_inputs.input_ids)[0]

        model_pred = pipe.unet(noisy_latent, timesteps, encoder_hidden_states).sample
        loss = F.mse_loss(model_pred, noise)

        optimizer.zero_grad()
        loss.backward()
        # Congela il gradiente di tutti i token tranne il nuovo: e' l'essenza della
        # Textual Inversion, si impara solo il nuovo embedding, non tutto il modello.
        grad_mask = torch.zeros_like(embedding_layer.weight.grad)
        grad_mask[placeholder_id] = 1.0
        embedding_layer.weight.grad *= grad_mask
        optimizer.step()

        # Libera periodicamente la cache MPS: su 8GB di RAM i tensori intermedi
        # (gradiente, stati dell'optimizer, attivazioni) possono accumularsi nel
        # corso di centinaia di step e portare a un errore di memoria insufficiente.
        if device == "mps" and step % 25 == 0:
            torch.mps.empty_cache()

        loss_value = loss.item()
        loss_history.append(loss_value)
        report_loss(step + 1, steps, loss_value)
        report_progress(step + 1, steps)

        if step % max(1, steps // 20) == 0 or step == steps - 1:
            report(f"Addestramento '{concept_name}': step {step + 1} di {steps} (loss {loss.item():.4f})...")

    learned_embedding = embedding_layer.weight[placeholder_id].detach().cpu().clone()
    out_path = os.path.join(_embeddings_dir(app_support_dir), f"{concept_name}.pt")

    # Indicatore semplice di convergenza: confronta la loss media della prima
    # decima parte degli step con quella dell'ultima decima parte. Se scende,
    # il training ha probabilmente imparato qualcosa; se resta piatta o sale,
    # e' un segnale che qualcosa non ha funzionato (step troppo pochi, learning
    # rate non adatto, immagini di esempio poco coerenti tra loro, ecc.).
    tenth = max(1, len(loss_history) // 10)
    loss_start = sum(loss_history[:tenth]) / tenth
    loss_end = sum(loss_history[-tenth:]) / tenth
    improved = loss_end < loss_start

    report(
        f"Andamento loss: inizio {loss_start:.4f} -> fine {loss_end:.4f} "
        f"({'in diminuzione, buon segno' if improved else 'non in diminuzione, verifica il risultato'})."
    )

    test_image_path = None
    if run_test_generation:
        report(f"Genero un'immagine di verifica con \'{placeholder_token}\' per controllare cosa e' stato appreso...")
        try:
            test_prompt = test_prompt_template.format(token=placeholder_token)
            test_images = local_engine.generate(
                prompt=test_prompt, img_format="1:1", n_images=1, steps=22, guidance=7.0,
                resolution_preset="bassa",
            )
            test_image_path = os.path.join(_embeddings_dir(app_support_dir), f"{concept_name}_test.png")
            test_images[0].save(test_image_path)
            report(f"Immagine di verifica salvata: confrontala con le immagini di esempio fornite.")
        except Exception as e:
            report(f"Immagine di verifica non riuscita ({e}); l'embedding e' comunque stato salvato.")

    torch.save({
        "placeholder_token": placeholder_token,
        "embedding": learned_embedding,
        "steps": steps,
        "resolution": resolution,
        "n_images": n_images,
        "loss_start": loss_start,
        "loss_end": loss_end,
        "loss_improved": improved,
        "loss_history": loss_history,
        "test_image_path": test_image_path,
        "trained_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
    }, out_path)
    report(f"Addestramento completato: \'{placeholder_token}\' salvato e pronto all\'uso nei prompt.")
    return {"path": out_path, "loss_history": loss_history, "test_image_path": test_image_path,
            "loss_improved": improved}


def load_trained_concept_into_pipe(pipe, app_support_dir, concept_name):
    """Carica un embedding addestrato in precedenza dentro la pipeline attiva,
    cosi' il relativo token (es. <miostile>) diventa utilizzabile nei prompt."""
    import torch
    path = os.path.join(_embeddings_dir(app_support_dir), f"{concept_name}.pt")
    if not os.path.exists(path):
        raise TrainingError(f"Nessun addestramento trovato per \'{concept_name}\'.")
    data = torch.load(path, map_location="cpu")
    placeholder_token = data["placeholder_token"]
    embedding = data["embedding"]

    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    if placeholder_token not in tokenizer.get_vocab():
        tokenizer.add_tokens(placeholder_token)
        text_encoder.resize_token_embeddings(len(tokenizer))
    placeholder_id = tokenizer.convert_tokens_to_ids(placeholder_token)
    with torch.no_grad():
        text_encoder.get_input_embeddings().weight[placeholder_id] = embedding.to(
            text_encoder.get_input_embeddings().weight.device,
            dtype=text_encoder.get_input_embeddings().weight.dtype,
        )
    return placeholder_token
