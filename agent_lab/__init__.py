"""LLM Agent Engineering Lab: Hybrid RAG, Active Tool Routing, Evidence Audit & Fact Binding."""

from .evidence_auditor import TOOL_DEFINITION as AUDIT_TOOL_DEFINITION, audit_evidence_dir, to_markdown
from .fact_binding_verifier import CandidateFact, SourceFact, verify_candidate_facts
from .hybrid_rag import HybridRAGRetriever, evaluate_retriever
from .tool_router import ActiveToolRouter, ToolSpec

__all__ = [
    "HybridRAGRetriever",
    "evaluate_retriever",
    "ActiveToolRouter",
    "ToolSpec",
    "audit_evidence_dir",
    "to_markdown",
    "AUDIT_TOOL_DEFINITION",
    "CandidateFact",
    "SourceFact",
    "verify_candidate_facts",
]
