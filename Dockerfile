# completely vibe coded dockerfile
FROM python:3.12-slim

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the Battlesnake project
COPY . .

# Default server configuration
ENV PORT=8000
ENV BATTLESNAKE_CONFIG=configs/candidate_winner.json

EXPOSE 8000

CMD ["python", "main.py"]
