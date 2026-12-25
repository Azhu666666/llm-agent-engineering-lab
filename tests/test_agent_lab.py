"""Offline unit tests for hybrid RAG, active tool routing, evidence audit & fact binding."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from agent_lab import (
    ActiveToolRouter,
    CandidateFact,
    HybridRAGRetriever,
    SourceFact,
    ToolSpec,
    audit_evidence_dir,
    evaluate_retriever,
    to_markdown,
    verify_candidate_facts,
)
from agent_lab.hybrid_rag import Document


def test_hybrid_rag_combines_bm25_and_lsa_via_rrf():
    docs = [
        Document("d1", "Error code E-4092 occurs when EEG Bluetooth packet counter wraps from 255 to 0."),
        Document("d2", "Euclidean Alignment whitens multi-channel motor imagery covariance matrices across sessions."),
        Document("d3", "KV Cache prefix stability requires keeping system prompt and tool schemas invariant."),
        Document("d4", "Reciprocal Rank Fusion merges sparse BM25 rankings with dense semantic retrieval lists."),
        Document("d5", "Fold-isolated ICA prevents test-set statistics from leaking into artifact removal."),
    ]
    retriever = HybridRAGRetriever(docs, lsa_dims=4)
    queries = [
        ("E-4092 packet counter wrap", {"d1"}),
        ("keep tool schemas invariant for kv cache", {"d3"}),
        ("prevent test statistics leaking in ICA", {"d5"}),
    ]
    report = evaluate_retriever(retriever, queries, top_k=2)
    assert report["hybrid"]["recall@2"] == 1.0
    assert report["hybrid"]["mrr"] >= 0.8


def test_active_tool_router_scales_to_126_tools_with_token_compression():
    tools = [
        ToolSpec(
            name=f"domain_tool_{i:03d}",
            description=f"Generic administrative utility number {i} for catalog management.",
            parameters={"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
            tags=("admin", "catalog"),
        )
        for i in range(124)
    ]
    tools.append(
        ToolSpec(
            name="compute_eeg_erd",
            description="Compute event-related desynchronization (ERD) power ratio for motor imagery EEG.",
            parameters={"type": "object", "properties": {"band_hz": {"type": "string"}}, "required": ["band_hz"]},
            tags=("bci", "eeg", "erd", "neuro"),
        )
    )
    tools.append(
        ToolSpec(
            name="audit_evidence_dir",
            description="Validate JSON artifacts, SHA-256 hashes, and secret leaks in an evidence folder.",
            parameters={"type": "object", "properties": {"root": {"type": "string"}}, "required": ["root"]},
            tags=("audit", "security", "sha256"),
        )
    )

    router = ActiveToolRouter(tools)
    discovered = router.discover("calculate EEG motor imagery ERD band power", top_k=5)
    assert any(t.name == "compute_eeg_erd" for t in discovered)

    budget = router.token_budget_comparison("audit json sha256 secret leaks", top_k=5)
    assert budget["total_tools"] == 126.0
    assert budget["compression_ratio"] > 15.0


def test_evidence_auditor_detects_secrets_and_invalid_json():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "ok.json").write_text(json.dumps({"status": "ok"}), encoding="utf-8")
        res_clean = audit_evidence_dir(root)
        assert res_clean["passed"] is True
        assert "PASSED" in to_markdown(res_clean)

        # Inject synthetic secret-like string and invalid JSON
        (root / "bad.json").write_text("{broken", encoding="utf-8")
        (root / "leak.txt").write_text("api_key = TEST_SYNTHETIC_KEY_1234567890", encoding="utf-8")
        res_fail = audit_evidence_dir(root)
        assert res_fail["passed"] is False
        assert res_fail["invalid_json"] == ["bad.json"]
        assert len(res_fail["secret_hits"]) == 1


def test_fact_binding_verifier_catches_entity_and_line_mismatches():
    truth = [
        SourceFact("DynamicCache", "default_offload", "False", 107),
        SourceFact("HQQBackend", "supported_dtype", "int4", 214),
    ]
    candidates = [
        CandidateFact("DynamicCache", "default_offload", "False", 107),  # valid
        CandidateFact("DynamicCache", "default_offload", "False", 105),  # wrong line
        CandidateFact("DynamicCache", "supported_dtype", "int4", 214),   # entity swap on valid line
    ]
    verdicts = verify_candidate_facts(candidates, truth)
    assert verdicts[0]["verified"] is True
    assert verdicts[1]["verified"] is False and verdicts[1]["reason"] == "line_number_mismatch"
    assert verdicts[2]["verified"] is False and verdicts[2]["reason"] == "subject_entity_mismatch_at_cited_line"
