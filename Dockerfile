FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PORT=7860 SCHOOLSAATHI_DATA=/app/data
WORKDIR /app
COPY requirements-lock.txt .
RUN pip install --no-cache-dir -r requirements-lock.txt
RUN useradd -m -u 1000 user
COPY --chown=user server ./server
COPY --chown=user static ./static
# Train the demo model at build time so the site starts instantly
RUN mkdir -p /app/data && python -m server.warmup && chown -R user /app/data
ENV SCHOOLSAATHI_FAST=1
USER user
EXPOSE 7860
CMD ["sh", "-c", "uvicorn server.main:app --host 0.0.0.0 --port ${PORT}"]
