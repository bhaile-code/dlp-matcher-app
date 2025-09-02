import os
import io
import json
import time
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

from docx import Document  # for .docx support

# OpenAI SDK v1.x
try:
    from openai import OpenAI, OpenAIError
except Exception:  # pragma: no cover
    OpenAI = None
    OpenAIError = Exception


# -------------- Utilities --------------

def safe_json_extract(s: str) -> Optional[Dict[str, Any]]:
    """
    Extract the first JSON object from a string and parse it.
    """
    if not s:
        return None
    # Try direct JSON
    try:
        return json.loads(s)
    except Exception:
        pass

    # Try to locate a JSON object substring
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = s[start:end + 1]
        try:
            return json.loads(candidate)
        except Exception:
            return None
    return None


def normalize_rows(a: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    return a / norms


def get_openai_client(api_key: Optional[str]):
    if not OpenAI:
        st.error("openai package not available. Ensure requirements are installed.")
        return None
    if not api_key:
        return None
    try:
        client = OpenAI(api_key=api_key)
        return client
    except Exception as e:
        st.error(f"Failed to create OpenAI client: {e}")
        return None


@st.cache_data(show_spinner=False)
def parse_uploaded_file(file: io.BytesIO, filename: str) -> pd.DataFrame:
    """
    Returns a DataFrame with best-effort text extraction.
    If tabular, preserves all columns. If text-like, returns df with 'text'.
    """
    name = filename.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(file)
    if name.endswith(".txt"):
        content = file.read().decode("utf-8", errors="ignore")
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        return pd.DataFrame({"text": lines})
    if name.endswith(".docx"):
        doc = Document(file)
        paras = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        return pd.DataFrame({"text": paras})
    # Fallback: try read as utf-8
    try:
        content = file.read().decode("utf-8", errors="ignore")
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        if lines:
            return pd.DataFrame({"text": lines})
    except Exception:
        pass
    raise ValueError(f"Unsupported file type: {filename}")


def column_mapping_ui(df: pd.DataFrame, label_prefix: str) -> Tuple[str, Optional[str]]:
    """
    Let user map the text column (required) and an optional ID column.
    Returns (text_col, id_col or None)
    """
    cols = list(df.columns)
    default_text_col = "text" if "text" in df.columns else cols[0]
    text_col = st.selectbox(
        f"{label_prefix}: Select column containing the main text",
        options=cols,
        index=cols.index(default_text_col) if default_text_col in cols else 0,
        key=f"{label_prefix}_text_col",
    )
    id_col = st.selectbox(
        f"{label_prefix}: Optional ID column (or None)",
        options=["None"] + cols,
        index=0,
        key=f"{label_prefix}_id_col",
    )
    return text_col, (None if id_col == "None" else id_col)


def build_items(df: pd.DataFrame, text_col: str, id_col: Optional[str]) -> pd.DataFrame:
    """
    Normalize into a DataFrame with columns: id, text, source_index
    """
    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str).fillna("").str.strip()
    if id_col and id_col in df.columns:
        out["id"] = df[id_col].astype(str)
    else:
        out["id"] = df.index.astype(str)
    out["source_index"] = df.index
    out = out[out["text"] != ""].reset_index(drop=True)
    return out


def embed_texts(client, texts: List[str], model: str, batch_size: int = 96) -> np.ndarray:
    """
    Embed a list of texts with OpenAI embeddings API, returns np.ndarray (n, d)
    """
    vectors: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        vectors.extend([d.embedding for d in resp.data])
    return np.array(vectors, dtype=np.float32)


def gpt_score_pair(
    client,
    chat_model: str,
    justification: str,
    exception_text: str,
    policy_context: Optional[str] = None,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """
    Ask GPT to evaluate if a justification supports an exception.
    Returns dict with: confidence [0,1], decision (approve/reject/needs_more_info), rationale
    """
    sys_msg = (
        "You are a compliance analyst helping evaluate DLP policy exceptions.\n"
        "Given a business justification and an exception description (and optional policy context), "
        "assess how well the justification supports granting the exception.\n"
        "Respond ONLY as a JSON object with these fields: "
        '{"confidence": float in [0,1], "decision": "approve"|"reject"|"needs_more_info", '
        '"rationale": string, "matched_exception_fragment": string}.'
    )
    user_payload = {
        "justification": justification,
        "exception": exception_text,
    }
    if policy_context:
        user_payload["policy_context"] = policy_context

    try:
        resp = client.chat.completions.create(
            model=chat_model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        )
        content = resp.choices[0].message.content if resp.choices else ""
    except OpenAIError as e:
        return {
            "confidence": None,
            "decision": "needs_more_info",
            "rationale": f"OpenAI error: {e}",
            "matched_exception_fragment": "",
        }
    except Exception as e:
        return {
            "confidence": None,
            "decision": "needs_more_info",
            "rationale": f"Error: {e}",
            "matched_exception_fragment": "",
        }

    data = safe_json_extract(content) or {}
    conf = data.get("confidence", None)
    try:
        if conf is not None:
            conf = float(conf)
            conf = max(0.0, min(1.0, conf))
    except Exception:
        conf = None

    decision = str(data.get("decision", "needs_more_info")).lower()
    if decision not in {"approve", "reject", "needs_more_info"}:
        decision = "needs_more_info"

    rationale = str(data.get("rationale", ""))[:4000]
    frag = str(data.get("matched_exception_fragment", ""))[:1000]

    return {
        "confidence": conf,
        "decision": decision,
        "rationale": rationale,
        "matched_exception_fragment": frag,
    }


def render_results(df_matches: pd.DataFrame, df_details: pd.DataFrame) -> None:
    st.subheader("Review Matches")
    st.caption("Edit the 'review_decision' column to approve/reject/needs_more_info. Sort by confidence to prioritize.")
    display_df = df_matches[[
        "justification_id",
        "matched_exception_id",
        "combined_confidence",
        "embedding_similarity",
        "gpt_confidence",
        "suggested_decision",
        "review_decision",
        "justification_text",
        "matched_exception_text",
    ]].sort_values("combined_confidence", ascending=False).reset_index(drop=True)

    editable = st.data_editor(
        display_df,
        use_container_width=True,
        num_rows="dynamic",
        column_config={
            "combined_confidence": st.column_config.NumberColumn(format="%.3f"),
            "embedding_similarity": st.column_config.NumberColumn(format="%.3f"),
            "gpt_confidence": st.column_config.NumberColumn(format="%.3f"),
            "review_decision": st.column_config.SelectboxColumn(
                "review_decision",
                options=["approve", "reject", "needs_more_info"],
                required=True,
            ),
            "suggested_decision": st.column_config.Column(disabled=True),
            "justification_text": st.column_config.TextColumn(width="large"),
            "matched_exception_text": st.column_config.TextColumn(width="large"),
        },
        key="matches_editor",
    )

    # Persist edits to review_decision back into session state so they survive reruns
    try:
        base = st.session_state.get("df_matches")
        if base is not None:
            updated = editable[["justification_id", "review_decision"]]
            base = base.merge(updated, on="justification_id", how="left", suffixes=("", "_new"))
            base["review_decision"] = base["review_decision_new"].fillna(base["review_decision"])
            base.drop(columns=["review_decision_new"], inplace=True)
            st.session_state["df_matches"] = base
    except Exception:
        pass

    # Provide a reset button on the results screen
    st.button("Start over / Upload new datasets", on_click=reset_results)

    st.write("Details per justification")
    j_options = [f"{row.justification_id} — {row.justification_text[:60]}" for _, row in df_matches.iterrows()]
    selected_detail = st.selectbox("Select a justification to view candidate details", options=j_options, key="details_select")

    if selected_detail:
        sel_idx = j_options.index(selected_detail)
        sel_just_id = df_matches.iloc[sel_idx]["justification_id"]
        sub = df_details[df_details["justification_id"] == sel_just_id].sort_values(
            ["combined_confidence", "rank_by_embedding"], ascending=[False, True]
        )
        st.dataframe(sub[[
            "candidate_exception_id",
            "combined_confidence",
            "embedding_similarity",
            "gpt_confidence",
            "gpt_decision",
            "candidate_exception_text",
            "gpt_rationale",
            "gpt_matched_fragment",
            "rank_by_embedding",
        ]], use_container_width=True)

    st.subheader("Export Decisions")
    out = editable.copy()
    out.rename(columns={
        "justification_id": "justification_id",
        "matched_exception_id": "exception_id",
        "justification_text": "justification",
        "matched_exception_text": "matched_exception",
    }, inplace=True)
    csv_bytes = out.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        data=csv_bytes,
        file_name="dlp_matches_review.csv",
        mime="text/csv",
    )

def reset_results():
    st.session_state.pop("df_matches", None)
    st.session_state.pop("df_details", None)

# -------------- Streamlit App --------------

st.set_page_config(page_title="DLP Exception Justification Matcher", layout="wide")
load_dotenv()

st.title("DLP Exception Justification Matcher")

# If we have prior results, render them immediately so widget changes don't reset the page
if "df_matches" in st.session_state and "df_details" in st.session_state:
    render_results(st.session_state["df_matches"], st.session_state["df_details"])
    st.stop()

with st.sidebar:
    st.header("Configuration")
    default_key = os.getenv("OPENAI_API_KEY", "")
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        value=st.session_state.get("OPENAI_API_KEY", default_key),
        help="You can also set OPENAI_API_KEY in a .env file.",
    )
    if api_key:
        st.session_state["OPENAI_API_KEY"] = api_key
        os.environ["OPENAI_API_KEY"] = api_key

    embed_model = st.selectbox(
        "Embedding model",
        options=[
            "text-embedding-3-small",
            "text-embedding-3-large",
        ],
        index=0,
        help="Large is more accurate but costs more.",
    )

    chat_model = st.selectbox(
        "GPT model for scoring",
        options=[
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4.1-mini",
            "gpt-4.1",
            "gpt-3.5-turbo",
        ],
        index=0,
        help="Used to evaluate justification-to-exception match quality.",
    )

    top_k = st.slider("Top-K candidates per justification (embedding)", min_value=1, max_value=10, value=3)
    gpt_rerank_n = st.slider("GPT re-score N best candidates", min_value=1, max_value=10, value=3,
                             help="How many of the top-K will be sent to GPT for final scoring.")
    alpha = st.slider("Weight: GPT vs Embedding", min_value=0.0, max_value=1.0, value=0.6,
                      help="Final confidence = alpha * GPT_conf + (1-alpha) * embedding_similarity")
    temperature = st.slider("GPT temperature", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
    st.button("Start over / Upload new datasets", on_click=reset_results)

st.markdown(
    "Upload your DLP policies/exceptions dataset and the business justifications dataset. "
    "The app will match justifications to the most relevant exceptions, score with embeddings and GPT, "
    "and present results for approval/rejection."
)

col1, col2 = st.columns(2)
with col1:
    dlp_file = st.file_uploader(
        "DLP Policies & Exceptions file (.csv, .xlsx, .txt, .docx)",
        type=["csv", "xlsx", "xls", "txt", "docx"],
        key="dlp_file",
    )
with col2:
    just_file = st.file_uploader(
        "Justifications file (.csv, .xlsx, .txt, .docx)",
        type=["csv", "xlsx", "xls", "txt", "docx"],
        key="just_file",
    )

df_dlp_raw = None
df_just_raw = None

if dlp_file is not None:
    try:
        df_dlp_raw = parse_uploaded_file(dlp_file, dlp_file.name)
        st.success(f"DLP file loaded: {dlp_file.name} ({len(df_dlp_raw)} rows)")
        with st.expander("Preview: DLP file head"):
            st.dataframe(df_dlp_raw.head(20), use_container_width=True)
    except Exception as e:
        st.error(f"Failed to parse DLP file: {e}")

if just_file is not None:
    try:
        df_just_raw = parse_uploaded_file(just_file, just_file.name)
        st.success(f"Justifications file loaded: {just_file.name} ({len(df_just_raw)} rows)")
        with st.expander("Preview: Justifications file head"):
            st.dataframe(df_just_raw.head(20), use_container_width=True)
    except Exception as e:
        st.error(f"Failed to parse Justifications file: {e}")

if df_dlp_raw is not None and df_just_raw is not None:
    st.subheader("Column Mapping")
    c1, c2 = st.columns(2)
    with c1:
        dlp_text_col, dlp_id_col = column_mapping_ui(df_dlp_raw, "DLP")
    with c2:
        just_text_col, just_id_col = column_mapping_ui(df_just_raw, "Justifications")

    df_dlp = build_items(df_dlp_raw, dlp_text_col, dlp_id_col)
    df_just = build_items(df_just_raw, just_text_col, just_id_col)

    st.write(f"Prepared DLP items: {len(df_dlp)}, Justifications: {len(df_just)}")

    can_compute = True
    if len(df_dlp) == 0 or len(df_just) == 0:
        can_compute = False
        st.warning("Both datasets must have at least 1 non-empty row.")

    if not st.session_state.get("OPENAI_API_KEY"):
        st.warning("Enter your OpenAI API Key to compute embeddings and GPT scores.")
        can_compute = False

    compute = st.button("Compute Matches", type="primary", disabled=not can_compute)
    # If results already computed, render them so interactions don't reset to the start page
    if not compute and "df_matches" in st.session_state and "df_details" in st.session_state:
        render_results(st.session_state["df_matches"], st.session_state["df_details"])

    if compute:
        client = get_openai_client(st.session_state.get("OPENAI_API_KEY"))
        if not client:
            st.stop()

        with st.spinner("Computing embeddings for DLP items..."):
            dlp_embeddings = embed_texts(client, df_dlp["text"].tolist(), embed_model)
            dlp_embeddings = normalize_rows(dlp_embeddings)

        with st.spinner("Computing embeddings for Justifications..."):
            just_embeddings = embed_texts(client, df_just["text"].tolist(), embed_model)
            just_embeddings = normalize_rows(just_embeddings)

        with st.spinner("Computing embedding similarities..."):
            # cosine similarity on normalized vectors is dot product
            sim = np.dot(just_embeddings, dlp_embeddings.T)

        # For each justification, pick top_k candidates
        top_indices = np.argsort(-sim, axis=1)[:, :top_k]
        top_sims = np.take_along_axis(sim, top_indices, axis=1)

        results_rows = []
        detail_rows = []  # expanded candidates per justification

        with st.spinner("Using GPT to score top candidates..."):
            for j_idx in range(len(df_just)):
                j_text = df_just.loc[j_idx, "text"]
                j_id = df_just.loc[j_idx, "id"]

                cand_indices = top_indices[j_idx].tolist()
                cand_sims = top_sims[j_idx].tolist()

                # GPT re-score top N
                n_gpt = min(gpt_rerank_n, len(cand_indices))
                gpt_scores = []
                for rank, (ci, emb_sim) in enumerate(zip(cand_indices[:n_gpt], cand_sims[:n_gpt])):
                    exc_text = df_dlp.loc[ci, "text"]
                    gpt = gpt_score_pair(
                        client=client,
                        chat_model=chat_model,
                        justification=j_text,
                        exception_text=exc_text,
                        policy_context=None,
                        temperature=temperature,
                    )
                    gpt_conf = gpt.get("confidence", None)
                    # If GPT couldn't provide a score, fall back to embedding similarity scaled to [0,1]
                    if gpt_conf is None:
                        gpt_conf = float(max(0.0, min(1.0, emb_sim)))

                    combined = alpha * gpt_conf + (1 - alpha) * float(emb_sim)

                    gpt_scores.append({
                        "dlp_index": ci,
                        "dlp_id": df_dlp.loc[ci, "id"],
                        "dlp_text": exc_text,
                        "embedding_similarity": float(emb_sim),
                        "gpt_confidence": float(gpt_conf),
                        "combined_confidence": float(combined),
                        "gpt_decision": gpt.get("decision", "needs_more_info"),
                        "gpt_rationale": gpt.get("rationale", ""),
                        "gpt_matched_fragment": gpt.get("matched_exception_fragment", ""),
                        "rank_by_embedding": rank + 1,
                    })

                # For any remaining candidates (not run through GPT), compute combined via embedding only
                for rank2, (ci, emb_sim) in enumerate(zip(cand_indices[n_gpt:], cand_sims[n_gpt:]), start=n_gpt + 1):
                    exc_text = df_dlp.loc[ci, "text"]
                    combined = float((1 - alpha) * emb_sim)
                    gpt_scores.append({
                        "dlp_index": ci,
                        "dlp_id": df_dlp.loc[ci, "id"],
                        "dlp_text": exc_text,
                        "embedding_similarity": float(emb_sim),
                        "gpt_confidence": None,
                        "combined_confidence": float(combined),
                        "gpt_decision": "needs_more_info",
                        "gpt_rationale": "",
                        "gpt_matched_fragment": "",
                        "rank_by_embedding": rank2,
                    })

                # Choose the best candidate by combined confidence
                gpt_scores_sorted = sorted(gpt_scores, key=lambda x: (-x["combined_confidence"], x["rank_by_embedding"]))
                best = gpt_scores_sorted[0]

                results_rows.append({
                    "justification_index": j_idx,
                    "justification_id": j_id,
                    "justification_text": j_text,
                    "matched_exception_id": best["dlp_id"],
                    "matched_exception_text": best["dlp_text"],
                    "embedding_similarity": best["embedding_similarity"],
                    "gpt_confidence": best["gpt_confidence"],
                    "combined_confidence": best["combined_confidence"],
                    "suggested_decision": best["gpt_decision"],
                    "gpt_rationale": best["gpt_rationale"],
                })

                for entry in gpt_scores_sorted:
                    detail_rows.append({
                        "justification_index": j_idx,
                        "justification_id": j_id,
                        "justification_text": j_text,
                        "candidate_exception_id": entry["dlp_id"],
                        "candidate_exception_text": entry["dlp_text"],
                        "embedding_similarity": entry["embedding_similarity"],
                        "gpt_confidence": entry["gpt_confidence"],
                        "combined_confidence": entry["combined_confidence"],
                        "gpt_decision": entry["gpt_decision"],
                        "gpt_rationale": entry["gpt_rationale"],
                        "gpt_matched_fragment": entry["gpt_matched_fragment"],
                        "rank_by_embedding": entry["rank_by_embedding"],
                    })

        df_matches = pd.DataFrame(results_rows)
        df_details = pd.DataFrame(detail_rows)

        # Prepare decision column with default suggestion
        if "review_decision" not in df_matches.columns:
            df_matches["review_decision"] = df_matches["suggested_decision"]

        # Persist results so UI remains after reruns
        st.session_state["df_matches"] = df_matches
        st.session_state["df_details"] = df_details

        # Render results and stop to avoid running duplicate UI below on this run
        render_results(df_matches, df_details)
        st.stop()
        st.caption("Edit the 'review_decision' column to approve/reject/needs_more_info. Sort by confidence to prioritize.")
        editable = st.data_editor(
            df_matches[[
                "justification_id",
                "matched_exception_id",
                "combined_confidence",
                "embedding_similarity",
                "gpt_confidence",
                "suggested_decision",
                "review_decision",
                "justification_text",
                "matched_exception_text",
            ]].sort_values("combined_confidence", ascending=False).reset_index(drop=True),
            use_container_width=True,
            num_rows="dynamic",
            column_config={
                "combined_confidence": st.column_config.NumberColumn(format="%.3f"),
                "embedding_similarity": st.column_config.NumberColumn(format="%.3f"),
                "gpt_confidence": st.column_config.NumberColumn(format="%.3f"),
                "review_decision": st.column_config.SelectboxColumn(
                    "review_decision",
                    options=["approve", "reject", "needs_more_info"],
                    required=True,
                ),
                "suggested_decision": st.column_config.Column(disabled=True),
                "justification_text": st.column_config.TextColumn(width="large"),
                "matched_exception_text": st.column_config.TextColumn(width="large"),
            },
            key="matches_editor",
        )

        st.write("Details per justification")
        j_options = [f"{row.justification_id} — {row.justification_text[:60]}" for _, row in df_matches.iterrows()]
        selected_detail = st.selectbox("Select a justification to view candidate details", options=j_options)

        if selected_detail:
            sel_idx = j_options.index(selected_detail)
            sel_just_id = df_matches.iloc[sel_idx]["justification_id"]
            sub = df_details[df_details["justification_id"] == sel_just_id].sort_values(
                ["combined_confidence", "rank_by_embedding"], ascending=[False, True]
            )
            st.dataframe(sub[[
                "candidate_exception_id",
                "combined_confidence",
                "embedding_similarity",
                "gpt_confidence",
                "gpt_decision",
                "candidate_exception_text",
                "gpt_rationale",
                "gpt_matched_fragment",
                "rank_by_embedding",
            ]], use_container_width=True)

        # Export
        st.subheader("Export Decisions")
        out = editable.copy()
        out.rename(columns={
            "justification_id": "justification_id",
            "matched_exception_id": "exception_id",
            "justification_text": "justification",
            "matched_exception_text": "matched_exception",
        }, inplace=True)
        csv_bytes = out.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download CSV",
            data=csv_bytes,
            file_name="dlp_matches_review.csv",
            mime="text/csv",
        )

        st.success("Matching complete. You may review and export results above.")
else:
    st.info("Upload both datasets to continue.")
