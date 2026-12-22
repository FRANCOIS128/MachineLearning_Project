FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /project
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1
COPY requirements*.txt ./
RUN pip install --no-cache-dir uv && uv pip install --system --no-cache -r requirements-v2.txt
