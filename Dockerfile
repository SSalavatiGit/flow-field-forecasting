FROM python:3.11-slim

WORKDIR /app

# cpu-only torch keeps the image a lot smaller than the default cuda build
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/

# mount the data folder when running, e.g.
#   docker run -v $(pwd)/data:/app/data flow-field-forecasting scripts/train_cae.py --stage 1
ENTRYPOINT ["python"]
CMD ["scripts/train_cae.py", "--help"]
