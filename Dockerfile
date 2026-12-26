FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY yuki ./yuki
COPY locales ./locales
COPY examples ./examples

RUN pip install --no-cache-dir .

EXPOSE 8766

CMD ["yuki", "run"]
