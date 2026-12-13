# Use a lightweight Python base image
FROM python:3.11-slim

# Install system dependencies needed for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file first to leverage Docker cache
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy only application inputs; never bake caches, tests, Git, or local environments into the image.
COPY server.py definitions.py index.html config.js sw.js manifest.json ./
COPY backend ./backend
COPY ocr ./ocr
COPY static ./static
COPY icons ./icons

# Expose port 8000
EXPOSE 8000

# A standalone server may assign PORT. Local Docker Compose defaults to 8000.
CMD ["sh", "-c", "exec python -m uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
