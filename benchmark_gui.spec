# -*- mode: python ; coding: utf-8 -*-

# Точка входа осталась прежней, но код за ней теперь разложен по пакетам
# (`app`, `core`, `runner`, `storage`) внутри `src`. Чтобы анализатор нашёл
# их как пакеты верхнего уровня, `src` добавлен в pathex: у скрипта эта
# директория оказывается в sys.path при запуске, а при сборке — нет.

a = Analysis(
    ['src\\benchmark_gui.py'],
    pathex=['src'],
    binaries=[],
    datas=[('src/core/routing_data/*.json*', 'core/routing_data')],
    hiddenimports=['langchain_openai', 'langchain_ollama'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['frida_decisions'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='benchmark_gui',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
