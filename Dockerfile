# 1. Force platform for SQL Server Driver compatibility
FROM --platform=linux/amd64 python:3.9-slim-bullseye 

WORKDIR /app

# 2. Install system dependencies and Microsoft keys
RUN apt-get update && apt-get install -y \
    curl \
    gnupg2 \
    unixodbc-dev \
    libgomp1 \
    apt-transport-https \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Add Microsoft key and repository
RUN curl https://packages.microsoft.com/keys/microsoft.asc | apt-key add -
RUN curl https://packages.microsoft.com/config/debian/11/prod.list > /etc/apt/sources.list.d/mssql-release.list

# Install ODBC Driver 17
RUN apt-get update \
    && ACCEPT_EULA=Y apt-get install -y msodbcsql17 \
    && rm -rf /var/lib/apt/lists/*

# 3. Install PyTorch CPU (Isolated to keep the image lightweight)
# We do this BEFORE copying requirements.txt to avoid downloading the GPU version
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. Install other Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy all source code
COPY . .

# 6. Environment Configurations
ENV PYTHONPATH=/app
ENV PORT=8000
# CRITICAL FIX: Points to where the folder was copied inside src
ENV ARTIFACTS_MOUNT_PATH=/app/src/model_artifacts

# 7. Startup command
CMD sh -c "uvicorn src.api.routes:app --host 0.0.0.0 --port $PORT"