# VidMind - one image, everything included
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VIDMIND_DATA_DIR=/data \
    VIDMIND_HOST=0.0.0.0 \
    VIDMIND_PORT=8000 \
    WHISPER_MODEL=small \
    WHISPER_COMPUTE_TYPE=int8

# ffmpeg is required by yt-dlp (audio extraction) and faster-whisper (decoding)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Bake the whisper model into the image so the first video does not have to
# download it. Set --build-arg PRELOAD_WHISPER=false for a smaller image.
ARG PRELOAD_WHISPER=true
ARG PRELOAD_WHISPER_MODEL=small
RUN if [ "$PRELOAD_WHISPER" = "true" ]; then \
        python -c "from faster_whisper import WhisperModel; WhisperModel('${PRELOAD_WHISPER_MODEL}')"; \
    fi

COPY app ./app
COPY scripts ./scripts

RUN mkdir -p /data
VOLUME ["/data"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

CMD ["python", "-m", "app"]
