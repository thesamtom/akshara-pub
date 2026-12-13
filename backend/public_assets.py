"""The only files served by FastAPI or included in a static release."""

PUBLIC_ASSETS = frozenset({
    "index.html", "config.js", "manifest.json", "sw.js",
    "static/backend.js", "static/reading-capture.js", "static/reading-evaluation.js", "static/fonts/fonts.css",
    *(f"static/fonts/{font}{suffix}" for font in ("inter", "outfit", "notosansmalayalam")
      for suffix in (".woff2", "-OFL.txt")),
    "icons/icon-192.png", "icons/icon-512.png", "icons/maskable-512.png",
    "icons/apple-touch-icon.png", "icons/favicon.ico",
    "static/tesseract/tesseract.min.js", "static/tesseract/worker.min.js",
    "static/tesseract/tessdata/mal.traineddata.gz",
    *(f"static/tesseract/tesseract-core{variant}.wasm{extension}"
      for variant in ("", "-simd", "-lstm", "-simd-lstm") for extension in ("", ".js")),
})
