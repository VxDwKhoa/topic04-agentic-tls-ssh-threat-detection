FROM python:3.10-slim-trixie@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d AS python
COPY requirements-lock.txt docker/requirements-gemini.txt /deps/
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu && \
    python -m pip install -r /deps/requirements-lock.txt -r /deps/requirements-gemini.txt && \
    python -m pip check

FROM zeek/zeek:9.0.1@sha256:524cb0ce29f26a6a954fb9c357a8f92b95812476d8240f0ece26617ace249dd0
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources && \
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends tshark libgomp1 && \
    rm -r /var/lib/apt/lists/* && useradd --uid 1000 --create-home analyst
COPY --from=python /usr/local/ /usr/local/
ENV PATH="/usr/local/bin:/usr/local/zeek/bin:${PATH}" HOME=/tmp/analyst PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY . .
USER 1000:1000
RUN python -c 'import torch, pandas, pyarrow, sklearn, sqlite3; from google import genai' && \
    zeek --version && tshark --version && zeek -a sensors/local.zeek
ENTRYPOINT ["python", "-m", "docker.entrypoint"]
CMD ["demo"]
