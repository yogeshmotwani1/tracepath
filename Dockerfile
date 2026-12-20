FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY tracepath ./tracepath
COPY services ./services
COPY data ./data
COPY models ./models
ENV PYTHONUNBUFFERED=1
