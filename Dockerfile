# The web app only: no training code or datasets.
FROM python:3.13-slim
WORKDIR /srv
COPY requirements-app.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-app.txt
COPY src/common.py src/farm.py src/predictor.py src/
COPY app app
COPY models/detector.pt models/
RUN useradd -m web
USER web
# Hugging Face Spaces expects port 7860.
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
