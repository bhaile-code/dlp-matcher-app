import os
import io
import json
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
import gradio as gr
from dotenv import load_dotenv
from docx import Document  # for .docx support

# OpenAI SDK v1.x
try:
    from openai import OpenAI, OpenAIError
except Exception:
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
        return None, "openai package not available. Ensure requirements are installed."
    if not api_key:
        return None, "OpenAI API Key is missing."
    try:
        client = OpenAI(api_key=api_key)
        return client, None
    except Exception as e:
        return None, f"Failed to create OpenAI client: {e}"


def parse_uploaded_file(path: str) -> pd.DataFrame:
    """
    Returns a DataFrame with best-effort text extraction.
    If tabular, preserves all columns. If text-like, returns df with 'text'.
    """
    if not path or not os.path.exists(path):
        raise ValueError("Missing or invalid file path")

    name = path.lower()
    if name.endswith(".csv"):
        return pd.read_csv(path)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(path)
    if name.endswith(".txt"):
        with open(path, "rb") as f:
            content = f.read().decode("utf-8", errors="ignore")
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        return pd.DataFrame({"text": lines})
    if name.endswith(".docx"):
        doc = Document(path)
        paras = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
        return pd.DataFrame({"text": paras})
    # Fallback: try read as utf-8 text lines
    with open(path, "rb") as f:
        content = f.read().decode("utf-8", errors="ignore")
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if lines:
        return pd.DataFrame({"text": lines})
    raise ValueError(f"Unsupported or empty file: {os.path.basename(path)}")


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


# -------------- Gradio App Logic --------------

load_dotenv()


def _update_columns_for_file(path: str):
    if not path or not os.path.exists(path):
        # Clear dropdowns
        return (
            gr.update(choices=[], value=None),
            gr.update(choices=[], value=None),
            "Upload a valid file to configure column mapping."
        )
    try:
        df = parse_uploaded_file(path)
        cols = list(df.columns)
        default_text = "text" if "text" in cols else (cols[0] if cols else None)
        id_choices = ["None"] + cols
        return (
            gr.update(choices=cols, value=default_text),
            gr.update(choices=id_choices, value="None"),
            f"Detected columns: {', '.join(cols)}"
        )
    except Exception as e:
        return (
            gr.update(choices=[], value=None),
            gr.update(choices=[], value=None),
            f"Failed to parse file: {e}"
        )


def compute_matches(
    api_key: str,
    embed_model: str,
    chat_model: str,
    top_k: int,
    gpt_rerank_n: int,
    alpha: float,
    temperature: float,
    dlp_path: str,
    just_path: str,
    dlp_text_col: Optional[str],
    dlp_id_col_sel: Optional[str],
    just_text_col: Optional[str],
    just_id_col_sel: Optional[str],
):
    status_lines = []

    key = api_key or os.getenv("OPENAI_API_KEY", "")
    if not key:
        return (
            pd.DataFrame(),  # matches table
            gr.Dropdown(choices=[], value=None),  # details choices
            None,  # selected
            pd.DataFrame(),  # details table
            None,  # state matches
            None,  # state details
            "Enter your OpenAI API Key to compute embeddings and GPT scores."
        )

    client, err = get_openai_client(key)
    if not client:
        return pd.DataFrame(), gr.Dropdown(choices=[], value=None), None, pd.DataFrame(), None, None, err

    try:
        df_dlp_raw = parse_uploaded_file(dlp_path)
        df_just_raw = parse_uploaded_file(just_path)
    except Exception as e:
        return pd.DataFrame(), gr.Dropdown(choices=[], value=None), None, pd.DataFrame(), None, None, f"Failed to parse uploads: {e}"

    if df_dlp_raw.empty or df_just_raw.empty:
        return pd.DataFrame(), gr.Dropdown(choices=[], value=None), None, pd.DataFrame(), None, None, "Both datasets must have at least 1 non-empty row."

    # Resolve mapping selections
    if not dlp_text_col or dlp_text_col not in df_dlp_raw.columns:
        dlp_text_col = "text" if "text" in df_dlp_raw.columns else df_dlp_raw.columns[0]
    if not just_text_col or just_text_col not in df_just_raw.columns:
        just_text_col = "text" if "text" in df_just_raw.columns else df_just_raw.columns[0]

    dlp_id_col = None if (dlp_id_col_sel in (None, "", "None")) else dlp_id_col_sel
    just_id_col = None if (just_id_col_sel in (None, "", "None")) else just_id_col_sel

    df_dlp = build_items(df_dlp_raw, dlp_text_col, dlp_id_col)
    df_just = build_items(df_just_raw, just_text_col, just_id_col)

    if df_dlp.empty or df_just.empty:
        return pd.DataFrame(), gr.Dropdown(choices=[], value=None), None, pd.DataFrame(), None, None, "Datasets after mapping have no usable rows."

    status_lines.append(f"Prepared DLP items: {len(df_dlp)}, Justifications: {len(df_just)}")

    # Compute embeddings and similarity
    try:
        dlp_embeddings = embed_texts(client, df_dlp["text"].tolist(), embed_model)
        dlp_embeddings = normalize_rows(dlp_embeddings)
        just_embeddings = embed_texts(client, df_just["text"].tolist(), embed_model)
        just_embeddings = normalize_rows(just_embeddings)
    except Exception as e:
        return pd.DataFrame(), gr.Dropdown(choices=[], value=None), None, pd.DataFrame(), None, None, f"Embedding error: {e}"

    try:
        sim = np.dot(just_embeddings, dlp_embeddings.T)
        top_indices = np.argsort(-sim, axis=1)[:, :top_k]
        top_sims = np.take_along_axis(sim, top_indices, axis=1)
    except Exception as e:
        return pd.DataFrame(), gr.Dropdown(choices=[], value=None), None, pd.DataFrame(), None, None, f"Similarity error: {e}"

    results_rows = []
    detail_rows = []

    # GPT re-score
    try:
        for j_idx in range(len(df_just)):
            j_text = df_just.loc[j_idx, "text"]
            j_id = df_just.loc[j_idx, "id"]

            cand_indices = top_indices[j_idx].tolist()
            cand_sims = top_sims[j_idx].tolist()

            n_gpt = min(int(gpt_rerank_n), len(cand_indices))
            gpt_scores = []
            for rank, (ci, emb_sim) in enumerate(zip(cand_indices[:n_gpt], cand_sims[:n_gpt])):
                exc_text = df_dlp.loc[ci, "text"]
                gpt = gpt_score_pair(
                    client=client,
                    chat_model=chat_model,
                    justification=j_text,
                    exception_text=exc_text,
                    policy_context=None,
                    temperature=float(temperature),
                )
                gpt_conf = gpt.get("confidence", None)
                if gpt_conf is None:
                    gpt_conf = float(max(0.0, min(1.0, float(emb_sim))))

                combined = float(alpha) * float(gpt_conf) + (1 - float(alpha)) * float(emb_sim)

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

            for rank2, (ci, emb_sim) in enumerate(zip(cand_indices[n_gpt:], cand_sims[n_gpt:]), start=n_gpt + 1):
                exc_text = df_dlp.loc[ci, "text"]
                combined = float((1 - float(alpha)) * float(emb_sim))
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
    except Exception as e:
        return pd.DataFrame(), gr.Dropdown(choices=[], value=None), None, pd.DataFrame(), None, None, f"GPT scoring error: {e}"

    df_matches = pd.DataFrame(results_rows)
    df_details = pd.DataFrame(detail_rows)

    if "review_decision" not in df_matches.columns:
        df_matches["review_decision"] = df_matches["suggested_decision"]

    # Build display dataframe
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

    j_options = [f"{row.justification_id} — {row.justification_text[:60]}" for _, row in df_matches.iterrows()]
    selected = j_options[0] if j_options else None

    details_df = pd.DataFrame()
    if selected:
        sel_idx = j_options.index(selected)
        sel_just_id = df_matches.iloc[sel_idx]["justification_id"]
        sub = df_details[df_details["justification_id"] == sel_just_id].sort_values(
            ["combined_confidence", "rank_by_embedding"], ascending=[False, True]
        )
        details_df = sub[[
            "candidate_exception_id",
            "combined_confidence",
            "embedding_similarity",
            "gpt_confidence",
            "gpt_decision",
            "candidate_exception_text",
            "gpt_rationale",
            "gpt_matched_fragment",
            "rank_by_embedding",
        ]]

    status = "\n".join(status_lines) if status_lines else "Computed matches."

    return (
        display_df,
        gr.update(choices=j_options, value=selected),
        details_df,
        df_matches,  # state
        df_details,  # state
        status
    )


def show_details(selected_label: Optional[str], df_matches: Optional[pd.DataFrame], df_details: Optional[pd.DataFrame]) -> pd.DataFrame:
    if not selected_label or df_matches is None or df_details is None or df_matches.empty or df_details.empty:
        return pd.DataFrame()
    try:
        # Reconstruct options to find index
        j_options = [f"{row.justification_id} — {row.justification_text[:60]}" for _, row in df_matches.iterrows()]
        if selected_label not in j_options:
            return pd.DataFrame()
        sel_idx = j_options.index(selected_label)
        sel_just_id = df_matches.iloc[sel_idx]["justification_id"]
        sub = df_details[df_details["justification_id"] == sel_just_id].sort_values(
            ["combined_confidence", "rank_by_embedding"], ascending=[False, True]
        )
        out = sub[[
            "candidate_exception_id",
            "combined_confidence",
            "embedding_similarity",
            "gpt_confidence",
            "gpt_decision",
            "candidate_exception_text",
            "gpt_rationale",
            "gpt_matched_fragment",
            "rank_by_embedding",
        ]]
        return out
    except Exception:
        return pd.DataFrame()


def persist_edits(edited_df: pd.DataFrame, df_matches: Optional[pd.DataFrame]) -> Tuple[Optional[pd.DataFrame], str]:
    """
    Merge review_decision edits from the displayed table back into df_matches (state).
    """
    if df_matches is None or edited_df is None or df_matches.empty or edited_df.empty:
        return df_matches, ""
    try:
        updated = edited_df[["justification_id", "review_decision"]]
        base = df_matches.merge(updated, on="justification_id", how="left", suffixes=("", "_new"))
        # Only update non-null edits
        base["review_decision"] = base["review_decision_new"].fillna(base["review_decision"])
        base = base.drop(columns=["review_decision_new"])
        return base, "Edits saved."
    except Exception as e:
        return df_matches, f"Failed to save edits: {e}"


def export_csv(df_matches: Optional[pd.DataFrame]) -> Tuple[dict, str]:
    if df_matches is None or df_matches.empty:
        return gr.update(value=None), "No data to export."
    try:
        out = df_matches.copy()
        out.rename(columns={
            "justification_id": "justification_id",
            "matched_exception_id": "exception_id",
            "justification_text": "justification",
            "matched_exception_text": "matched_exception",
        }, inplace=True)
        csv_bytes = out.to_csv(index=False).encode("utf-8")
        return gr.update(value=csv_bytes), "Export prepared."
    except Exception as e:
        return gr.update(value=None), f"Export failed: {e}"


def reset_app():
    # Return updates to clear UI components and state
    empty_df = pd.DataFrame()
    return (
        gr.update(value=empty_df),  # matches table
        gr.update(choices=[], value=None),  # details choices
        gr.update(value=empty_df),  # details table
        None,  # state matches
        None,  # state details
        "",  # status
        gr.update(choices=[], value=None),  # dlp text col
        gr.update(choices=[], value=None),  # dlp id col
        gr.update(choices=[], value=None),  # just text col
        gr.update(choices=[], value=None),  # just id col
    )


# -------------- Gradio UI --------------

with gr.Blocks(title="DLP Exception Justification Matcher (Gradio)") as demo:
    gr.Markdown("# DLP Exception Justification Matcher (Gradio)\nUpload your datasets, configure mapping & scoring, compute matches, review/edit decisions, and export results.")

    state_matches = gr.State(None)
    state_details = gr.State(None)

    with gr.Row():
        with gr.Column():
            api_key = gr.Textbox(label="OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
            dlp_file = gr.File(label="DLP Policies & Exceptions (.csv, .xlsx, .xls, .txt, .docx)", file_types=[".csv", ".xlsx", ".xls", ".txt", ".docx"], type="filepath")
            just_file = gr.File(label="Justifications (.csv, .xlsx, .xls, .txt, .docx)", file_types=[".csv", ".xlsx", ".xls", ".txt", ".docx"], type="filepath")

            dlp_text_col = gr.Dropdown(label="DLP: Text column", choices=[], interactive=True)
            dlp_id_col = gr.Dropdown(label="DLP: Optional ID column", choices=[], interactive=True)

            just_text_col = gr.Dropdown(label="Justifications: Text column", choices=[], interactive=True)
            just_id_col = gr.Dropdown(label="Justifications: Optional ID column", choices=[], interactive=True)

            reset_btn = gr.Button("Start over / Upload new datasets", variant="secondary")
        with gr.Column():
            embed_model = gr.Dropdown(
                ["text-embedding-3-small", "text-embedding-3-large"],
                value="text-embedding-3-small",
                label="Embedding model"
            )
            chat_model = gr.Dropdown(
                ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1", "gpt-3.5-turbo"],
                value="gpt-4o-mini",
                label="GPT model for scoring"
            )
            top_k = gr.Slider(1, 10, value=3, step=1, label="Top-K candidates per justification (embedding)")
            gpt_rerank_n = gr.Slider(1, 10, value=3, step=1, label="GPT re-score N best candidates", info="How many of the top-K will be sent to GPT for final scoring.")
            alpha = gr.Slider(0.0, 1.0, value=0.6, step=0.05, label="Weight: GPT vs Embedding", info="Final confidence = alpha * GPT_conf + (1 - alpha) * embedding_similarity")
            temperature = gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="GPT temperature")
            compute_btn = gr.Button("Compute Matches", variant="primary")

    status = gr.Markdown("")

    gr.Markdown("## Review Matches")
    matches_table = gr.Dataframe(
        headers=[
            "justification_id",
            "matched_exception_id",
            "combined_confidence",
            "embedding_similarity",
            "gpt_confidence",
            "suggested_decision",
            "review_decision",
            "justification_text",
            "matched_exception_text",
        ],
        interactive=True,
        wrap=True,
        row_count=(0, "dynamic")
    )

    with gr.Row():
        details_select = gr.Dropdown(choices=[], label="Select a justification to view candidate details")
        export_btn = gr.DownloadButton(label="Download CSV")

    details_table = gr.Dataframe(
        headers=[
            "candidate_exception_id",
            "combined_confidence",
            "embedding_similarity",
            "gpt_confidence",
            "gpt_decision",
            "candidate_exception_text",
            "gpt_rationale",
            "gpt_matched_fragment",
            "rank_by_embedding",
        ],
        interactive=False,
        wrap=True,
        row_count=(0, "dynamic")
    )

    # Events: update mapping dropdowns on upload
    dlp_file.change(
        _update_columns_for_file,
        inputs=[dlp_file],
        outputs=[dlp_text_col, dlp_id_col, status],
    )
    just_file.change(
        _update_columns_for_file,
        inputs=[just_file],
        outputs=[just_text_col, just_id_col, status],
    )

    # Compute matches
    compute_btn.click(
        compute_matches,
        inputs=[
            api_key, embed_model, chat_model, top_k, gpt_rerank_n, alpha, temperature,
            dlp_file, just_file, dlp_text_col, dlp_id_col, just_text_col, just_id_col
        ],
        outputs=[
            matches_table,
            details_select,
            details_table,
            state_matches,
            state_details,
            status
        ],
    )

    # Persist review edits back to state
    def _persist_and_echo(edited_df, cur_state):
        new_state, msg = persist_edits(edited_df, cur_state)
        return new_state, msg

    matches_table.change(
        _persist_and_echo,
        inputs=[matches_table, state_matches],
        outputs=[state_matches, status],
    )

    # Update details table when selection changes
    details_select.change(
        show_details,
        inputs=[details_select, state_matches, state_details],
        outputs=[details_table],
    )

    # Prepare export on click
    def _on_export(cur_state):
        btn, msg = export_csv(cur_state)
        return btn, msg

    export_btn.click(
        _on_export,
        inputs=[state_matches],
        outputs=[export_btn, status],
    )

    # Reset button
    reset_btn.click(
        reset_app,
        inputs=None,
        outputs=[
            matches_table,
            details_select,
            details_table,
            state_matches,
            state_details,
            status,
            dlp_text_col,
            dlp_id_col,
            just_text_col,
            just_id_col,
        ],
    )


if __name__ == "__main__":
    # Run Gradio app with robust host/port handling
    # - Default host 127.0.0.1 (avoids Windows firewall prompts that 0.0.0.0 can trigger)
    # - Default port 7860, but if in use, fall back to auto-assign
    host = os.getenv("GRADIO_HOST", "127.0.0.1")
    port_str = os.getenv("GRADIO_PORT", "7860")
    try:
        port = int(port_str)
    except Exception:
        port = 7860

    print(f"Starting Gradio on {host}:{port} (set GRADIO_HOST/GRADIO_PORT to override)")
    try:
        demo.launch(server_name=host, server_port=port, show_error=True, inbrowser=False, share=False)
    except OSError as e:
        # Common when port is already in use
        print(f"Port {port} unavailable: {e}. Falling back to an available port.")
        demo.launch(server_name=host, server_port=None, show_error=True, inbrowser=False, share=False)
