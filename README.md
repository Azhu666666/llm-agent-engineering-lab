# LLM Agent Engineering & Evaluation Lab

A lightweight, 100% offline-testable Python library implementing core **LLM Agent engineering primitives**: hybrid sparse/dense retrieval RAG (`BM25 + SVD-LSA + RRF`), dynamic active tool discovery for 100+ tool catalogs, automated read-only evidence & secret-leak auditing, and structured 4-tuple fact-binding verification.

> **Design Principle**: Every module runs deterministically without external API keys or private credentials, making retrieval recall, prompt token compression, and hallucination checks fully unit-testable.

---

## Modules

| Module | Engineering Capability | Key Details |
| :--- | :--- | :--- |
| `agent_lab/hybrid_rag.py` | Hybrid Retrieval RAG | Hand-written `BM25` + char n-gram `TF-IDF / TruncatedSVD (LSA)` + Reciprocal Rank Fusion (`RRF`) with `Recall@K` & `MRR` evaluation |
| `agent_lab/tool_router.py` | Active Tool Discovery | Dynamically retrieves Top-K relevant OpenAI function schemas from 100+ registered tools, achieving >10× prompt token reduction vs full-schema injection |
| `agent_lab/evidence_auditor.py` | Reproducibility & Secret Audit | Read-only JSON validator, SHA-256 integrity hasher, and regex secret-leak scanner with ready-to-register `TOOL_DEFINITION` schema |
| `agent_lab/fact_binding_verifier.py` | Structured Fact-Binding Gate | Verifies `(subject, attribute, value, source_line)` 4-tuples against parsed source facts to catch entity swaps and misattributed citations |

---

## Quick Start

```bash
pip install -r requirements.txt
pytest -v
```

---

## License

MIT License.
