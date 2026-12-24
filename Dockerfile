FROM python:3.13-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY web web
COPY data/pdfs data/pdfs
COPY run.py .
# Download the embedding model and build the index now, so the container starts fast
RUN python -m app.ingest
ENV HOST=0.0.0.0
EXPOSE 5110
CMD ["python", "run.py"]
