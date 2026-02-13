FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    libopenblas-dev \
    liblapack-dev \
    libgomp1 \
    wget \
    && rm -rf /var/lib/apt/lists/*

COPY HairFastGAN_main/requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY HairFastGAN_main/ .

RUN mkdir -p output input static

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
