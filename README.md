# MARIA: An Agentic AI Architecture for Hospital Imaging Service Support

The  Modular Agentic Radiology Imaging Assistant (MARIA) is a modular, privacy-preserving **Agentic AI** system aimed to provide support in a hospital imaging service. 

A clinician describes what they need in plain language (text or audio), and can attach documents or DICOM studies. MARIA turns the request into a goal, proposes an execution plan, and lets a team of specialized agents carry out the sub-objectives:

- search the PACS for the right imaging study;
- download and analyse the study, including a deep learning model for **intracranial hemorrhage** on non-contrast head CT ([m0009_1](https://link.springer.com/chapter/10.1007/978-3-032-32729-1_3))*;
- generate a secure link to open the study in the Weasis DICOM viewer;
- retrieve biomedical literature and clinical guidelines*;
- write emergency-management recommendations and a structured draft radiology report;
- review those outputs, assign an **urgency level**, and record the finding in the patient's history.

> **This is a proof of concept, not a medical device.** It supports the clinician, who remains the decision maker. It is not suitable for unsupervised clinical use. A clinician evaluation (usability and safety) is still ongoing. See [Scope and limitations](#scope-and-limitations).
>
> *The intracranial-hemorrhage model and the literature-retrieval system are not in this repository yet. Their source will be added after publication.




## Contents

- [Design principles](#design-principles)
- [Architecture](#architecture)
- [The agents](#the-agents)
- [MCP servers and tools](#mcp-servers-and-tools)
- [Human-in-the-loop and guardrails](#human-in-the-loop-and-guardrails)
- [Data and knowledge layer](#data-and-knowledge-layer)
- [Security and privacy](#security-and-privacy)
- [Services](#services)
- [Serving the agent models](#serving-the-agent-models)
- [Run the application](#run-the-application)
- [Audit](#audit)
- [Configuration](#configuration)
- [Scope and limitations](#scope-and-limitations)

## Design principles

Radiologists spend a lot of time gathering information scattered across systems (PACS, protocols, prior findings, literature) while reviewing images under time pressure. Existing AI tools tend to work in isolation, behave as "black boxes", and fit poorly into the clinical workflow. MARIA uses a set of role-specialized agents that plan, use tools, and collaborate with the clinician.

| Principle | How MARIA implements it |
| --- | --- |
| **Local execution** | Every model used at runtime (language model, vision model, embedding model, speech-to-text) runs locally. No patient data is sent to third-party services. |
| **Human oversight** | Mandatory approval steps for the goal, the plan, study download, and literature search. Agent output is advisory. |
| **Credential protection** | Agents, tools, and the viewer never see PACS credentials. A reverse proxy and short-lived token masks mediate all access. |
| **Auditability** | Every run has a structured execution trail, and every service writes an audit log. |
| **Interoperability** | Tools are exposed through three Model Context Protocol (MCP) servers. Selected agents can also be exposed through Agent2Agent (A2A). |
| **Modularity** | Four separate layers. New tools are added at the MCP layer, new agents in the agent layer. |

## Architecture

![MARIA architecture](arquitetura.png)

MARIA has **four layers**. Each layer talks only to the layer next to it.

| Layer | What it contains | Technology |
| --- | --- | --- |
| **1. User interaction** | Login, chat-style interface (text or audio input, file upload), approval dialogs, and an agent activity panel showing each agent's output, tool calls, and guardrail feedback. | Streamlit, faster-whisper-large-v3 (speech-to-text) |
| **2. Multi-agent** | Interface, Orchestrator, Review, and seven worker agents. Control between agents follows explicit flow logic. | CrewAI (Flow), Pydantic, vLLM |
| **3. MCP** | Three MCP servers that give each agent a fixed, role-specific set of tools. | MCP (API-key authenticated) |
| **4. Data and knowledge** | PACS for images, vector database for clinical knowledge, knowledge graph for patient findings. | Orthanc, Qdrant, Neo4j |

## The agents

| Agent | Role | Tools |
| --- | --- | --- |
| **Interface** | Clarifies the request into a precise goal, and compiles the final answer. | none |
| **Orchestrator** | Decomposes the approved goal into an execution plan for the worker agents. | none |
| **Query** | Searches the PACS for matching studies. | PACS Query |
| **Vision** | Downloads studies, reads DICOM metadata, runs the hemorrhage detection model. | Study Download, Metadata Retrieval, Vision Model |
| **Viewer** | Provides a link to open the study in the Weasis viewer. | Exam Viewer |
| **Information** | Retrieves relevant literature and clinical knowledge, and reads uploaded documents. | Literature Search, Clinical Knowledge Search, Read Document |
| **Recommendation*** | Writes contextual emergency-management recommendations grounded in the retrieved literature. | none |
| **Draft Report*** | Writes a structured draft radiology report from the findings, using RSNA RadReport templates. | List Templates, Retrieve Template |
| **Review** | LLM-as-a-judge. Gives advisory feedback on the Recommendation and Draft Report outputs. | none |
| **Triage** | Assigns an urgency level from the findings, recommendations and the patient's prior findings, then saves the new finding. | Patient History Search, Save Patient Finding |

*Uses the Review Agent in the **LLM-as-a-Judge** paradigm

Each agent can only call the tools listed for it. The Review Agent shares the base model with the worker agents, so its feedback is treated as an advisory guardrail only. The clinician makes the final decision. Every agent output is validated against a Pydantic schema.

## MCP servers and tools

| MCP server | Tool | What it does |
| --- | --- | --- |
| **PACS** (`pacs-mcp`) | PACS Query | Read-only search by patient name, patient ID, accession number, study date, modality, or study UID. Returns metadata only (max. 25 results). |
| | Exam Viewer | Creates a short-lived Weasis viewing link per study. |
| **Vision** (`vision-mcp`) | Study Download | Retrieves whole studies through DICOMweb and stores them locally by study and series. Skips studies already downloaded. |
| | Metadata Retrieval | Reads modality, body part, identifiers, and basic demographics from the DICOM headers, without loading pixel data. |
| | Vision Model | Runs the [m0009_1](https://link.springer.com/chapter/10.1007/978-3-032-32729-1_3) intracranial hemorrhage model and returns structured predictions plus heatmaps. |
| **Information** (`information-mcp`) | Read Document | Reads uploaded PDF or plain-text documents. |
| | Literature Search | RAG retrieval of evidence from open biomedical sources (see below). |
| | Clinical Knowledge Search | Semantic search over guidelines, thresholds, and protocols in the vector database. The collection is shared clinical knowledge, not a patient record. |
| | List Templates, Retrieve Template | Finds and fetches radiology report templates from the RSNA RadReport API. |
| | Patient History Search | Returns a patient's finding timeline from the knowledge graph. |
| | Save Patient Finding | Writes a finding linked to the patient and study. |

### Vision model and literature retrieval

[m0009_1](https://link.springer.com/chapter/10.1007/978-3-032-32729-1_3) is a lightweight deep learning model for intracranial hemorrhage detection and subtype classification on non-contrast head CT. It estimates probabilities for `any`, EDH, SDH, SAH, IPH, and IVH, and was trained on the RSNA 2019 Intracranial Hemorrhage Detection dataset. It combines a 2D convolutional branch, a GRU branch across slices, and a 3D branch for epidural hemorrhage. It is triage-oriented, with high sensitivity.

**Literature Search** is the retrieval part of a RAG assistant for acute hemorrhage management. It queries PubMed, Europe PMC, the Cochrane Library, ClinicalTrials.gov, WHO guideline repositories, and arXiv.

## Human-in-the-loop and guardrails

Execution pauses until the user responds. The user can give feedback repeatedly until they approve.

| Checkpoint | Where | Purpose |
| --- | --- | --- |
| **Goal approval** | Interface Agent | Confirm that the refined goal matches the intent and includes uploaded files. |
| **Plan approval** | Orchestrator Agent | Review the execution plan before anything runs. |
| **Study download confirmation** | Vision Agent | Confirm the studies found by the Query Agent are the intended ones. |
| **Literature search context** | Information Agent | Add clinical context before retrieval. |

Guardrails are Pydantic validation of every output, identifier fields (user, run, agent, study) overwritten before every tool call so a hallucinated identifier cannot be used, and advisory review of the recommendation and draft report. Each request runs as its own subprocess, so a run waiting for approval leaves other users unaffected.

## Data and knowledge layer

| Component | Role |
| --- | --- |
| **Orthanc** | The PACS (a simulated hospital PACS), with DICOM and DICOMweb. |
| **Qdrant** | Vector database for clinical knowledge. Documents are loaded with the `ingest_knowledge` script (800-character chunks with 150-character overlap, embedded with `bge-small-en-v1.5`). Search returns the five best passages with source and similarity score. |
| **Neo4j** | Knowledge graph of Patient → Study → Finding, forming a timeline. Agents use only fixed graph operations (no LLM-written Cypher), and identifiers are passed through unchanged. |


## Security and privacy

- **Local models only.** The language model and speech-to-text model run on a workstation. See [Serving the agent models](#serving-the-agent-models). No patient data leaves the system at runtime.
- **Reverse proxy and masking.** Tools and the viewer reach Orthanc only through the proxy. The `auth` service issues a random, short-lived **mask** (stored in Redis). The `proxy` checks the mask, strips it, and forwards the request to Orthanc with the PACS credentials, which exist only in the Orthanc and proxy configuration.
  - A *search* mask allows searching and the follow-up metadata reads.
  - A *download* mask names one study and works for a single fetch.
  - A *viewer* mask names one study and is placed in the Weasis link, so the link and browser history contain no decodable credentials. It stops working when its time-to-live ends.
- **Mandatory identities.** Every request carries the user, run, agent, and system identities. The auth server issues a mask only when all four are present.
- **Tool access control.** Each agent can call only its assigned tools, and every MCP call carries an API key in the `Authorization` header.
- **Login.** Credentials are checked at login, with limited failed attempts and delays. There are no persistent cookies, so refreshing the page ends the session.
- **Retention.** Uploaded files and locally cached studies are deleted after a configurable period. This cleanup leaves the PACS untouched.

## Services

| Service | Role |
| --- | --- |
| `agentic` | Streamlit interface and the CrewAI flow.|
| `pacs-mcp` | MCP server: PACS search and viewer-link tools. |
| `vision-mcp` | MCP server: study download, DICOM metadata, and the hemorrhage model. Needs an NVIDIA GPU. |
| `information-mcp` | MCP server: clinical-knowledge search, hemorrhage-literature retrieval, document reading, draft report templates, and patient findings. |
| `auth` | Issues a short-lived mask. |
| `proxy` | Checks the mask and calls Orthanc with the PACS credentials. Published on port 8042. |
| `redis` | Stores masks until they expire. |
| `orthanc` | The PACS. DICOM and DICOMweb stay inside the Compose network. |
| `qdrant` | Vector database of clinical knowledge passages. |
| `neo4j` | Graph database of the patient, study, and finding timeline. |

## Serving the agent models

The language model runs outside the container, on a local workstation. CrewAI calls an OpenAI-compatible endpoint. The active endpoint is a LiteLLM proxy, with vLLM serving the weights behind it. A vLLM server on this machine is the other option. This repository only holds the client settings.

### LiteLLM proxy (active)

Settings are in `agentic_flow/src/agentic_flow/llm_config.py` and `agentic_flow/src/agentic_flow/app.py`. Both calls send `LLM_API_KEY` from `.env` as a bearer token.
Currently, all agents use `nvidia/Qwen3.8-27B-NVFP4` and the Speech-to-text model being used is `faster-whisper-large-v3`

`provider="openai"` is set so a model id that contains a slash is sent unchanged. Thinking is off (`enable_thinking: false`). Speech-to-text is requested in Portuguese (`language=pt`).

To use another model, change `LLM_MODEL` and `LLM_BASE_URL` in `llm_config.py`, and `WHISPER_MODEL` and `WHISPER_URL` in `app.py`.

### Local vLLM (optional)

To serve the language model on a local machine, comment out the proxy settings in `llm_config.py` and change the block:

```python
LLM_MODEL = "manager"
LLM_BASE_URL = "http://host.docker.internal:8001/v1"
LLM_API_KEY = "not-needed"
```

See the [vLLM](https://docs.vllm.ai/en/latest/getting_started/quickstart/) and [CrewAI](https://docs.crewai.com/) docs for more information.

## Run the application



The language model and the speech-to-text model must already be running. You need Docker, and an NVIDIA GPU for the vision service.

From the repository root:

```bash
docker compose up --build
```

Sign in with a username from `agentic_flow/src/agentic_flow/credentials.json`. The MCP servers, auth, Orthanc, Redis, and Qdrant stay on the Compose network.


MARIA provides a split-pane Streamlit interface with a conversation panel on the left (supporting text, audio, and file uploads) and a live **Flow Execution** panel on the right showing active agents, MCP tool calls, and guardrail feedback.

<p align="center">
  <img src="interface_exec.PNG" alt="MARIA interface showing a live PACS query and the agent execution panel" width="90%">
</p>

Example requests, using one demonstration study:

- "Diagnose the study `2.25.337415826658382163256319981397165939` and provide relevant medical information and a draft report."
- "Give me the viewing link for the study `2.25.337415826658382163256319981397165939`."
- "Give me the metadata from the study `2.25.337415826658382163256319981397165939`."
- "Which patient does the study `2.25.337415826658382163256319981397165939` belong to?"
- "Diagnose the study `2.25.337415826658382163256319981397165939` and give me the viewing link for it."

## Audit

A run is stored at `audit_logs/<username>/<run_id>/`. `uploads/` is removed after one hour. `run.txt` and `execution/` stay. The same one-hour sweep removes local studies on the Vision server and uploaded documents on the Information server. The PACS is left as it is.

There are two audit levels.

**System audit trail (per run, in `execution/`).**

![Audit log layout (top) and contents of one stage folder (bottom)](audit_combined.png)


| File or folder | Content |
| --- | --- |
| `run_meta.json` | Run, user, system, and flow identifiers, status, and timestamps. |
| `approved.json` | The user's goal, the approved goal, and the authorized plan. |
| `unscoped_llm_calls.json` | Model calls outside the approved plan (typically the Review agent). |
| `episode.json` | Consolidated copy of the whole run. |
| `interface_initial/`, `orchestrator/` | One `iter_NN` folder per round of user feedback. |
| `steps/NN_<agent>/` | One folder per agent in the plan: `record.json`, `tool_calls.json` (proposed and executed arguments, observation, status; a call stopped at a checkpoint is marked `blocked`), and `llm_calls.json` (messages, response, token usage). |
| `final_interface/` | The compiled final answer. |

Next to `execution/`, `run.txt` is the human-readable log (also downloadable in the interface). Each user folder keeps a `file_audit.log` of file uploads and deletions.

**Service audit trail.** 
The MCP servers, the authentication server, and the proxy each write one line per event, with the user, the run, the agent, and the system on every line. The PACS does not record who opened a study, so the proxy log is that record.

## Configuration

`docker compose` reads `.env`.

| Group | Variables |
| --- | --- |
| Imaging | `REDIS_HOST`, `MINT_API_KEY`, `PUBLIC_DICOMWEB_URL`, `MASK_TTL_SECONDS`, `ORTHANC_URL`, `ORTHANC_USER`, `ORTHANC_PASS`, `AUTH_SERVICE_URL`, `PROXY_URL` |
| MCP | `PACS_MCP`, `VISION_MCP`, `INFORMATION_MCP`, `MCP_API_KEY`, `MCP_SYSTEM_ID` |
| Knowledge stores | `NEO4J_PASSWORD`, `GRAPH_DB_URI`, `GRAPH_DB_USER`, `GRAPH_DB_PASSWORD`, `QDRANT_URL` |
| Language model and speech-to-text | `LLM_API_KEY` (bearer token for the LiteLLM proxy) |
| A2A (optional) | `A2A_API_KEY`, `A2A_HOST`, `A2A_PUBLIC_URL`, and one port per worker agent |

### A2A (optional)

The Query, Vision, Viewer, Information, Recommendation, Draft Report and Triage agents can be exposed to external agents or systems through the Agent2Agent protocol. Agent cards are generated from each agent's YAML configuration, and clients must send a valid API key in the `Authorization` header. The A2A endpoints are implemented but have not yet been tested with an external client.

## Scope and limitations

- **Proof of concept:** It runs on one workstation, with one vision model and a local Orthanc instance. Only anonymized public imaging data and fictitious patient profiles were used. Deployment would need integration with the hospital's PACS, RIS, and EHR, institutional authentication with role-based access control, and a formal review against European regulation (GDPR and the EU AI Act).
- **Clinical validation is ongoing:** Diagnostic accuracy, concurrency, and time savings have not been measured. A clinician evaluation (System Usability Scale, plus qualitative and safety measures) is in progress.
- **Prompts were tuned by hand:** They were refined on a small set of examples. A DSPy/GEPA optimization pipeline was explored but not deployed.
- **Residual risks:** A schema-valid statement can still be clinically wrong. There is no dedicated prompt-injection filter. A mask that has not expired can be reused until it does. The Review agent shares its base model with the other agents and may favour its own style.
