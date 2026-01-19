
FROM python:3.10-slim

# Set the working directory inside the container
WORKDIR /app

# 1. Install system dependencies (if required)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 2. Copy and install Python libraries (Leverages caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3. Copy the entire project source code into the image
COPY . .

# 4. Expose port 8000
EXPOSE 8000

# 5. Command to run the API
CMD ["uvicorn", "src.api.routes:app", "--host", "0.0.0.0", "--port", "8000"]