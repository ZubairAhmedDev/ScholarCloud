# ScholarCloud

**Discover. Screen. Verify. Review.**

An AI-assisted literature discovery and abstract-screening workspace deployed on Google Cloud. ScholarCloud combines PubMed retrieval, self-hosted language-model inference, human review, evidence checks and persistent research sessions.

**Author:** Zubair Ahmed | Florida Atlantic University | Cloud computing academic project

## Problem and objectives

Researchers must inspect many publications against predefined eligibility criteria before deciding which studies deserve full-text review. Manual screening is time-consuming, while unverified AI recommendations can introduce errors. ScholarCloud provides a reproducible, researcher-controlled workflow that retrieves publications, produces structured preliminary recommendations, checks supporting quotations and records human decisions separately.

The initial use case is comparative research on large language models in health professions education. Search terms and eligibility criteria are configurable rather than hard-coded to this topic.

## Features

- PubMed discovery with publication metadata, abstracts, identifiers and links.
- Configurable screening criteria and number of publications to analyze.
- Structured AI analysis: Include, Exclude or Review, with reasons and research characteristics (population, methodology, intervention, comparator and outcomes).
- Supporting-evidence matching against the source abstract; an unverifiable recommendation can be routed to Review.
- Human screening decisions and reviewer notes, kept separate from AI recommendations.
- Filterable research shortlist and summary of screening outcomes.
- Research session save and reload through Firestore (cloud) or SQLite (local).
- CSV exports for discovery results, screening results and evaluation metrics.
- Optional advanced evaluation, including agreement metrics, decision coverage, evidence matching and processing time.

## Architecture

```mermaid
flowchart TD
    U["Researcher browser"] --> P["Private Cloud Shell preview / IAP SSH tunnel"]
    P --> A
    subgraph G["Google Cloud Compute Engine VM"]
        subgraph D["Docker Compose"]
            A["Streamlit / Python application"]
            O["Ollama / Qwen3:4b"]
            A <-->|Structured inference| O
            O --- V["Persistent model volume"]
        end
    end
    A <-->|Search and metadata| N["PubMed / NCBI"]
    A <-->|Session documents| F["Cloud Firestore"]
    A --> E["CSV export"]
```

The Streamlit service listens on port 8501 inside its container and is bound to the VM loopback interface. Ollama is reached through the Compose network, not a public application port. In the local development configuration, SQLite can replace Firestore and a locally running Ollama instance can provide inference.

## Technology stack

| Layer | Technology |
| --- | --- |
| User interface | Streamlit, Python |
| Publication retrieval | PubMed / NCBI E-utilities |
| Inference | Ollama, Qwen3:4b |
| Output validation | Pydantic, abstract quotation matching |
| Local storage | SQLite |
| Cloud storage | Google Cloud Firestore Native, Standard edition |
| Cloud compute | Google Compute Engine, Ubuntu 24.04 LTS Minimal |
| Deployment | Docker, Docker Compose |
| Dependency management | uv, uv.lock |
| Testing | pytest |

## Engineering decisions

| Decision | Rationale and trade-off |
| --- | --- |
| Self-host a 4B model | No per-request hosted LLM API fee; CPU inference is slower. Cloud infrastructure still incurs costs. |
| Separate app and inference containers | Clear service boundaries, independent processes and persistent model storage; both services still share one VM. |
| Abstract-level evidence matching | Helps detect unsupported quotations, but matching text does not establish scientific correctness or semantic entailment. |
| Human-in-the-loop screening | Retains reviewer control; it does not replace independent scientific review or full-text eligibility assessment. |
| SQLite and Firestore through one storage interface | Supports local development and cloud persistence without maintaining two UI implementations. |
| Managed NoSQL session documents | Convenient for nested research snapshots; document size and multi-user access require attention as the application grows. |
| Private demonstration access | Avoids exposing application and inference ports directly to the internet. This is an academic prototype, not a public production service. |
| Locked Python dependencies and automated tests | Improves reproducibility and regression detection; unit tests do not prove model accuracy or production readiness. |

## Local development

Prerequisites: Python 3.13, uv and Ollama. Install Ollama and start its service before running the app.

```bash
uv sync --locked
ollama pull qwen3:4b
uv run streamlit run app.py
```

Open the URL shown by Streamlit (normally http://localhost:8501).

The storage interface defaults to SQLite. If an existing local environment file selects Firestore, explicitly choose SQLite instead when running locally.

| Environment variable | Typical local value | Cloud deployment value |
| --- | --- | --- |
| SCHOLARCLOUD_DB | sqlite | firestore |
| OLLAMA_HOST | http://localhost:11434 | http://ollama:11434 |
| OLLAMA_MODEL | qwen3:4b | qwen3:4b |
| GOOGLE_CLOUD_PROJECT | Not required for SQLite | Your Google Cloud project ID |

Never commit environment files, credentials, private keys or saved research databases.

## Cloud deployment

The demonstrated deployment uses the following infrastructure:

| Resource | Configuration |
| --- | --- |
| VM | scholarcloud-vm |
| Zone | us-east1-b |
| Machine type | e2-standard-4 |
| CPU and RAM | 4 vCPUs, 16 GB |
| OS | Ubuntu 24.04 LTS Minimal, x86-64 |
| Boot disk | 40 GB balanced persistent disk |
| GPU | None |
| Database | Firestore Native, regional us-east1 |
| Identity | Dedicated VM service account with Firestore access, without downloaded service-account keys |

For a new deployment, provision a Compute Engine VM with Docker and Compose, configure Firestore and attach a suitable service account with the required database permissions. Transfer or clone the project, review the project configuration in Compose and set your own Google Cloud project ID. Run the following inside the project directory on the VM:

```bash
sudo docker compose up -d --build
sudo docker compose exec ollama ollama pull qwen3:4b
sudo docker compose ps
curl -fsS http://127.0.0.1:8501/_stcore/health
```

Expected results: both services running/healthy, Qwen3 model present and Streamlit health endpoint returning `ok`.

The academic demo was accessed privately using an IAP SSH tunnel from Cloud Shell and Web Preview on port 8080. With the correct project, zone, VM and IAP permissions, the tunnel command is:

```bash
gcloud compute ssh scholarcloud-vm --project=YOUR_PROJECT_ID --zone=us-east1-b --tunnel-through-iap -- -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8080:127.0.0.1:8501
```

The private preview used a temporary Streamlit compatibility override on the VM. Do not expose a preview configuration with disabled CORS or XSRF checks to the public internet. Use the normal configuration for other deployments and implement appropriate authentication and transport security before sharing a public service. Stop the VM when not needed to reduce compute costs; retained storage can still incur charges.

## Workflow

1. Enter a research question or PubMed query and choose the number of publications to retrieve.
2. Review the retrieved titles, abstracts and identifiers.
3. Set explicit study eligibility criteria and choose how many papers to screen.
4. Run AI screening. In the current version, the application analyzes the first N retrieved papers in the returned order.
5. Inspect the shortlist, reasons, extracted characteristics and source evidence.
6. Independently assess eligibility and record human decisions and notes.
7. Save the session; reload it through Research History as needed.
8. Export results or evaluation metrics as CSV.

## Testing and validation

Run the automated suite:

```bash
uv run python -m pytest tests -v
```

Final local test run following cloud/UI synchronization: **54 passed in 1.35 seconds**.

| Test area | Passed |
| --- | ---: |
| AI engine and evidence validation | 14 |
| PubMed integration logic | 10 |
| SQLite persistence | 9 |
| Evaluation metrics | 10 |
| Firestore integration logic (mocked) | 11 |
| **Total** | **54** |

Live cloud validation additionally confirmed:

- Docker and Compose installation and a successful container smoke test.
- Healthy Streamlit and Ollama containers on the VM.
- Successful health endpoint and installed Qwen3:4b model.
- Firestore connectivity, saving and reloading a research session.
- Stored research documents visible in Firestore Studio.
- Human override functionality and downloaded evaluation CSV.

The demonstration and unit tests establish functional behavior, not scientific model accuracy. A small override demonstration included manual labels inconsistent with the eligibility criteria; such results must not be represented as a validated accuracy benchmark. Future evaluation should use independently labeled, representative studies and report the treatment of abstentions.

## Repository layout

```text
app.py                   Streamlit interface and workflow
src/ai_engine.py         Structured LLM analysis and evidence checks
src/pubmed.py            Publication retrieval and metadata
src/database.py          Local SQLite storage
src/firestore_store.py   Cloud Firestore storage
src/storage.py           Storage backend selection
src/evaluation.py        Screening agreement and other metrics
tests/                   Automated test suite
Dockerfile               Application container definition
compose.yaml             Application and inference services
pyproject.toml           Python project configuration
uv.lock                  Locked dependencies
```

## Demonstration evidence

Recommended submission figures: running Compute Engine VM and machine specifications; dedicated service account; healthy Docker services and installed model; Firestore document storage; application search and screening report; human review and saved session; final automated test result.

## Limitations and future work

- PubMed is the only supported discovery source in this version.
- Abstract-only recommendations can miss information found in the full text.
- CPU inference can take minutes per paper; screening is sequential.
- Screening fewer papers than retrieved analyzes the first N, not a random or manually selected sample. Re-running screening replaces the active results.
- Evidence matching does not guarantee correct interpretation or eligibility.
- The prototype uses a single VM, not a high-availability or autoscaling architecture.
- Production access control, backup strategy, monitoring, incremental screening, improved query relevance and larger independently labeled evaluation datasets are future improvements.

ScholarCloud is a research assistance tool. It does not replace scientific judgment, independent review or full-text assessment.
