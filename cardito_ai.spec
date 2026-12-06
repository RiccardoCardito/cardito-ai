# -*- mode: python ; coding: utf-8 -*-
# File di build PyInstaller per CARDITO AI - Demo con motore locale incluso.
# Funziona identico su Windows, macOS e Linux: PyInstaller legge questo
# stesso file su ciascun sistema operativo e produce l'eseguibile adatto
# a quella piattaforma (lo fa GitHub Actions in automatico, vedi
# .github/workflows/build.yml nella cartella principale del repository).
#
# IMPORTANTE: questa variante INCLUDE torch/diffusers/transformers (Image
# Studio locale) nell'eseguibile stesso: la build sara' quindi grande e
# lenta da compilare (diversi minuti, anche su GitHub Actions) e il file
# finale pesera' centinaia di MB (il modello Stable Diffusion in se', circa
# 4-5 GB, NON e' incluso: viene scaricato da solo alla prima generazione
# locale, esattamente come nell'app originale).
#
# Ollama NON e' e non puo' essere incluso qui: e' un programma a parte con
# un proprio installer di sistema, non una libreria Python. L'app lo rileva
# da sola e guida l'utente alla pagina di download se non lo trova (vedi
# is_ollama_running()/_show_ollama_setup_dialog() in cardito_ai.py).

block_cipher = None

# Icona dell'app: PyInstaller sceglie automaticamente il formato giusto in
# base al sistema operativo su cui gira la build (serve solo passare il
# percorso corretto per piattaforma qui sotto).
import sys as _sys
if _sys.platform == 'win32':
    APP_ICON = 'icons/cardito_ai_icon.ico'
elif _sys.platform == 'darwin':
    APP_ICON = 'icons/cardito_ai_icon.icns'
else:
    APP_ICON = 'icons/cardito_ai_icon.png'

a = Analysis(
    ['cardito_ai.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[
        'PIL._tkinter_finder',
        'diffusers',
        'transformers',
        'safetensors',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    cipher=block_cipher,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='CarditoAI',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,   # finestra senza terminale: e' un'app con interfaccia grafica
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=APP_ICON,
)

# Su macOS, oltre al binario sopra, costruisce anche il bundle .app
import sys
if sys.platform == 'darwin':
    app = BUNDLE(
        exe,
        name='CarditoAI.app',
        icon=APP_ICON,
        bundle_identifier='com.rccreazionearte.carditoai.demo',
        info_plist={
            'CFBundleName': 'CARDITO AI Demo',
            'CFBundleShortVersionString': '2.0-demo',
            'NSHighResolutionCapable': True,
        },
    )
