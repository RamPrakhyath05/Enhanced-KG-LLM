"""Streamlit Web UI for Enhanced-KG-LLM.

Minimalist ChatGPT-style chat interface with a real-time LLM Context & Pipeline Inspector panel.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))

# Set offline mode default for huggingface to use cached models seamlessly
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import streamlit as st
from src.generation.pipeline import EnhancedKGRAGPipeline, PipelineResult


# ============================================================================
# Page Configuration & ChatGPT Dark Theme Styling
# ============================================================================
st.set_page_config(
    page_title="Enhanced KG-LLM Chat",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom ChatGPT-like Dark Theme CSS
st.markdown(
    """
    <style>
    /* Global Page Background & Fonts */
    .stApp {
        background-color: #202123;
        color: #ECECF1;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    /* Top Navigation / Header */
    .chat-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.8rem 1.2rem;
        border-bottom: 1px solid #2D2F36;
        margin-bottom: 1rem;
    }
    .chat-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .badge {
        background-color: #343541;
        color: #10A37F;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid #10A37F33;
    }

    /* Chat Messages Styling */
    .chat-container {
        display: flex;
        flex-direction: column;
        gap: 1.2rem;
        padding-bottom: 5rem;
    }
    .message-row-user {
        display: flex;
        justify-content: flex-end;
        margin-bottom: 0.8rem;
    }
    .message-bubble-user {
        background-color: #2F2F2F;
        color: #ECECF1;
        padding: 0.85rem 1.15rem;
        border-radius: 1.2rem 1.2rem 0.2rem 1.2rem;
        max-width: 85%;
        font-size: 0.95rem;
        line-height: 1.5;
        box-shadow: 0 1px 3px rgba(0,0,0,0.2);
    }

    .message-row-assistant {
        display: flex;
        justify-content: flex-start;
        margin-bottom: 1rem;
    }
    .message-bubble-assistant {
        background-color: #26272B;
        color: #ECECF1;
        padding: 1rem 1.25rem;
        border-radius: 1.2rem 1.2rem 1.2rem 0.2rem;
        max-width: 90%;
        font-size: 0.95rem;
        line-height: 1.6;
        border: 1px solid #383A40;
        box-shadow: 0 1px 4px rgba(0,0,0,0.25);
    }

    /* Citation Tags Pill */
    .citation-tag {
        display: inline-block;
        background-color: #10A37F22;
        color: #10A37F;
        border: 1px solid #10A37F55;
        padding: 0.1rem 0.4rem;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0 0.2rem;
    }

    /* Right Panel Inspector Box */
    .inspector-card {
        background-color: #26272B;
        border: 1px solid #383A40;
        border-radius: 0.75rem;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .inspector-title {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #10A37F;
        margin-bottom: 0.6rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }
    .code-block {
        background-color: #18191C;
        border-radius: 0.5rem;
        padding: 0.75rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.8rem;
        color: #D1D5DB;
        overflow-x: auto;
        white-space: pre-wrap;
        line-height: 1.45;
        border: 1px solid #2E3036;
    }

    /* Streamlit Chat Input Customization */
    .stChatInputContainer {
        padding-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# Cached Pipeline Singleton
# ============================================================================
@st.cache_resource(show_spinner=False)
def get_pipeline() -> EnhancedKGRAGPipeline:
    """Load and warm up the unified Enhanced-KG-LLM pipeline once."""
    pipeline = EnhancedKGRAGPipeline()
    pipeline.warmup()
    return pipeline


# ============================================================================
# Session State Initialization
# ============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "latest_inspection" not in st.session_state:
    st.session_state.latest_inspection = None


# ============================================================================
# Top Bar Header
# ============================================================================
st.markdown(
    """
    <div class="chat-header">
        <div class="chat-title">
            <span>🧠 Enhanced-KG-LLM</span>
            <span class="badge">Adaptive Mechanisms</span>
            <span class="badge">Qwen 2.5 7B</span>
        </div>
        <div style="font-size: 0.8rem; color: #8E8EA0;">
            4.81M Nodes • 3,625 Subgraphs • Neo4j Grounded
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# Two-Column Layout (Chat on Left [62%], Context Inspector on Right [38%])
# ============================================================================
chat_col, inspector_col = st.columns([62, 38], gap="large")


# ============================================================================
# LEFT COLUMN: ChatGPT-Style Chat & Query Box
# ============================================================================
with chat_col:
    # Chat conversation history
    if not st.session_state.messages:
        st.markdown(
            """
            <div style="text-align: center; margin-top: 5rem; margin-bottom: 4rem; color: #8E8EA0;">
                <div style="font-size: 2.5rem; margin-bottom: 0.8rem;">💬</div>
                <h3 style="color: #ECECF1; margin-bottom: 0.3rem;">What would you like to explore?</h3>
                <p style="font-size: 0.9rem;">Ask any multi-hop, aggregation, or factual entity question grounded in the Knowledge Graph.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f"""
                <div class="message-row-user">
                    <div class="message-bubble-user">
                        {msg["content"]}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            # Highlight citation markers e.g. [P1.E1]
            answer_text = msg["content"]
            import re
            formatted_answer = re.sub(
                r"(\[P\d+\.E\d+\]|\[S\d+\])",
                r'<span class="citation-tag">\1</span>',
                answer_text,
            )
            citations_detected = msg.get("citations", [])
            citations_html = ""
            if citations_detected:
                pills = " ".join(f'<span class="citation-tag">{c}</span>' for c in citations_detected)
                citations_html = f'<div style="margin-top: 0.6rem; font-size: 0.8rem; color: #8E8EA0;">Grounded Citations: {pills}</div>'

            st.markdown(
                f"""
                <div class="message-row-assistant">
                    <div class="message-bubble-assistant">
                        {formatted_answer}
                        {citations_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Chat Input Box at the bottom
    user_query = st.chat_input("Message Enhanced-KG-LLM...")
    if user_query:
        # Append User Message to State
        st.session_state.messages.append({"role": "user", "content": user_query})

        # Run Pipeline with UI feedback
        pipeline = get_pipeline()
        status_placeholder = st.empty()
        status_placeholder.info("⚡ Partitioning & retrieving relevant subgraphs from 4.81M node graph...")

        t0 = time.perf_counter()
        result: PipelineResult = pipeline.run(user_query)
        total_time = (time.perf_counter() - t0) * 1000
        status_placeholder.empty()

        # Build Context Log Data for the Inspector
        system_instruction = (
            "You are a factual knowledge-graph reasoning assistant. "
            "You must answer the user's question using ONLY the provided knowledge-graph evidence. "
            "Standard biographical parenthetical date ranges like (Birth Date – Death Date) denote a person's birth and death dates. "
            "For every factual assertion in your answer, you MUST cite the corresponding citation tag "
            "exactly as provided (e.g. [P1.E1] or [S1]). "
            "Answer concisely and put the citation immediately after each supported fact. "
            "If the evidence does not contain sufficient facts to answer, explicitly state that. "
            "Do not infer or hallucinate relationships not shown in the evidence."
        )

        user_prompt_sent = f"{result.bundle.context}\n\nBased strictly on the evidence above, answer: {result.query}"

        traversed_triples = []
        for p_idx, path in enumerate(result.bundle.paths, 1):
            for e_idx, edge in enumerate(path.edges, 1):
                citation = f"[P{p_idx}.E{e_idx}]"
                desc = f" ({edge.target_description[:90]}...)" if edge.target_description else ""
                traversed_triples.append(
                    f"{citation} {edge.source_name} --[{edge.relation_name}]--> {edge.target_name}{desc}"
                )

        resolved_seeds_info = [
            f"{s.entity_name} ({s.entity_id}) [conf: {s.confidence:.2f}, match: '{s.matched_term}']"
            for s in result.resolved_seeds
        ]

        st.session_state.latest_inspection = {
            "query": user_query,
            "intent": result.query_intent.value,
            "system_instruction": system_instruction,
            "prompt_context": result.bundle.context,
            "user_prompt_full": user_prompt_sent,
            "traversed_triples": traversed_triples,
            "resolved_seeds": resolved_seeds_info,
            "candidate_targets": list(result.bundle.candidate_answer_ids),
            "partition_hits": [
                {
                    "partition_id": p.get("partition_id", p.get("community_id")),
                    "score": round(p.get("score", 0.0), 4),
                    "nodes": p.get("node_count", 0),
                }
                for p in result.partition_hits
            ],
            "timings_ms": result.timings_ms,
            "total_latency_ms": round(result.total_latency_ms, 1),
            "citations": list(result.grounded_answer.citations_used),
        }

        # Append Assistant Response
        st.session_state.messages.append({
            "role": "assistant",
            "content": result.grounded_answer.answer,
            "citations": list(result.grounded_answer.citations_used),
        })

        st.rerun()


# ============================================================================
# RIGHT COLUMN: LLM Context & Pipeline Inspector
# ============================================================================
with inspector_col:
    st.markdown(
        """
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.8rem;">
            <div style="font-weight: 700; font-size: 1rem; color: #FFFFFF;">
                🔍 Pipeline Context Inspector
            </div>
            <div style="font-size: 0.75rem; color: #8E8EA0;">
                Live Grounding Telemetry
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    insp = st.session_state.latest_inspection

    if not insp:
        st.markdown(
            """
            <div class="inspector-card" style="text-align: center; color: #8E8EA0; padding: 2.5rem 1rem;">
                <div style="font-size: 1.8rem; margin-bottom: 0.6rem;">📡</div>
                <div style="font-weight: 600; color: #ECECF1; margin-bottom: 0.3rem;">Awaiting Query</div>
                <div style="font-size: 0.85rem;">
                    When you submit a query, the exact context, instructions, traversed graph paths, and partition hits passed to the LLM will be logged here.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        # Tabbed Inspector for Clean Organization
        tab_context, tab_graph, tab_routing = st.tabs([
            "📄 LLM Prompt Payload",
            "🕸️ Traversed Triples",
            "🗺️ Routing & Telemetry",
        ])

        with tab_context:
            st.markdown(
                f"""
                <div class="inspector-card">
                    <div class="inspector-title">System Guidance Prompt (Factual Grounding)</div>
                    <div class="code-block">{insp["system_instruction"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="inspector-card">
                    <div class="inspector-title">Structured Evidence Context Passed to Model</div>
                    <div class="code-block">{insp["prompt_context"]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander("Show Full Assembled Prompt String"):
                st.code(insp["user_prompt_full"], language="text")

        with tab_graph:
            st.markdown(
                f"""
                <div class="inspector-card">
                    <div class="inspector-title">Resolved Seed Entities ({len(insp['resolved_seeds'])})</div>
                    <div class="code-block">{"<br>".join(insp["resolved_seeds"]) if insp["resolved_seeds"] else "None resolved"}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            triples_html = "<br>".join(insp["traversed_triples"]) if insp["traversed_triples"] else "No multi-hop paths traversed."
            st.markdown(
                f"""
                <div class="inspector-card">
                    <div class="inspector-title">Traversed Knowledge Graph Edges ({len(insp['traversed_triples'])})</div>
                    <div class="code-block">{triples_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="inspector-card">
                    <div class="inspector-title">Candidate Target Answer IDs</div>
                    <div class="code-block">{insp["candidate_targets"] if insp["candidate_targets"] else "None"}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with tab_routing:
            # Latency Breakdown
            t_ms = insp["timings_ms"]
            st.markdown(
                f"""
                <div class="inspector-card">
                    <div class="inspector-title">Latency Breakdown (Total: {insp['total_latency_ms']} ms)</div>
                    <div style="font-size: 0.85rem; line-height: 1.8;">
                        • <b>Query Intent:</b> <code>{insp['intent']}</code><br>
                        • <b>Retrieval:</b> <code>{t_ms.get('retrieval_ms', 0):.1f} ms</code><br>
                        • <b>Seed Resolution:</b> <code>{t_ms.get('seed_resolution_ms', 0):.1f} ms</code><br>
                        • <b>Graph Traversal:</b> <code>{t_ms.get('traversal_ms', 0):.1f} ms</code><br>
                        • <b>LLM Generation:</b> <code>{t_ms.get('llm_ms', 0):.1f} ms</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Top Retrieved Partitions
            parts_summary = "<br>".join(
                f"• Partition <b>#{p['partition_id']}</b> (Score: {p['score']})"
                for p in insp["partition_hits"]
            )
            st.markdown(
                f"""
                <div class="inspector-card">
                    <div class="inspector-title">Top Retrieved Subgraph Partitions</div>
                    <div style="font-size: 0.85rem; line-height: 1.6;">
                        {parts_summary}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
