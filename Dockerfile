FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY dashboard ./dashboard
COPY configs ./configs
RUN pip install --no-cache-dir -e .

EXPOSE 8787
CMD ["python", "-m", "aegis_omega.main"]
