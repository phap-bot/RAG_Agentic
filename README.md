# RAG_Agentic

**An open-source agentic RAG project maintained by [phap-bot](https://github.com/phap-bot).**

RAG_Agentic is a customized fork based on [Tencent/WeKnora](https://github.com/Tencent/WeKnora), an open-source knowledge and agent platform. This repository keeps the upstream application as its foundation while developing its own project identity and migration path.

## Project direction

- Build on the existing RAG, document-ingestion, and agent capabilities.
- Port backend responsibilities from Go to Python incrementally, in matching units.
- Keep the Go implementation available as a behavior reference and compatibility path while each Python unit is validated.

The migration is in progress. The application and some deployment assets may still use upstream WeKnora names; this README describes the RAG_Agentic fork and does not claim that the Go backend has already been fully replaced.

## Run locally

Requirements: Docker, Docker Compose, and Git.

```bash
git clone https://github.com/phap-bot/RAG_Agentic.git
cd RAG_Agentic
cp .env.example .env
docker compose up -d --build
```

Open **http://localhost** after the services become healthy. Review `.env.example` and `config/config.yaml` to configure models, storage, and service endpoints. Optional services can be enabled with the profiles defined in `docker-compose.yml`.

## Python DocReader

The Python document-reader service is under [`docreader/`](./docreader/). Parser and engine behavior is being migrated unit by unit. Go implementations remain in the repository for comparison and compatibility during the transition.

To work on the Python service:

```bash
cd docreader
uv sync
uv run pytest tests
```

## Upstream and attribution

This project is derived from [Tencent/WeKnora](https://github.com/Tencent/WeKnora). Upstream documentation remains useful for application components that have not yet been rebranded or migrated: [WeKnora documentation](https://weknora.weixin.qq.com/docs/).

RAG_Agentic retains the upstream license and copyright notices. See [`LICENSE`](./LICENSE) for the MIT terms, Tencent notices, and third-party license information. Contributions from upstream authors remain attributed to their original authors.

## License

The repository is distributed under the [MIT License](./LICENSE), subject to the notices and third-party terms listed there.
