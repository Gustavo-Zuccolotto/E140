FROM python:3.9-slim

WORKDIR /app

# 1. Install System Dependencies & MS SQL Drivers (ODBC 17)
# This ensures the image is production-ready for Nidec servers later
RUN apt-get update && apt-get install -y \
    curl gnupg2 apt-transport-https unixodbc-dev \
    && curl https://packages.microsoft.com/keys/microsoft.asc | apt-key add - \
    && curl https://packages.microsoft.com/config/debian/10/prod.list > /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y msodbcsql17 \
    && rm -rf /var/lib/apt/lists/*

# 2. Python Dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3. Copy Application Code
COPY . .

# 4. Runtime Config
# GCP Cloud Run injects the PORT env var automatically (usually 8080)
ENV PORT=8000

# Uses shell expansion to read $PORT
CMD sh -c "uvicorn main:app --host 0.0.0.0 --port $PORT" 