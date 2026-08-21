# Container image that builds the native quantcore, so a deployed instance runs
# the C++ kernels rather than the NumPy fallback.

FROM python:3.12-slim

# g++ is here for cpp/build.py. Dropping the apt lists keeps the layer small.
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

COPY . .

# Build the native core. Not fatal if it fails -- the app falls back to NumPy
# and says which engine is live in the header.
RUN python cpp/build.py || echo "native core unavailable; using NumPy kernels"

# Hosts such as Cloud Run mount everything read-only except /tmp.
ENV QUANTFOLIO_DATA_DIR=/tmp/quantfolio

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

# $PORT is honoured where the platform injects one (Cloud Run, Render).
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]
