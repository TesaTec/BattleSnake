FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Install dependencies first so this layer is cached between code changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code and model
COPY main.py server.py DQN_agent.py dqn.zip ./

# Run as a non-root user
RUN useradd --create-home snake
USER snake

EXPOSE 8000
CMD ["python", "main.py"]