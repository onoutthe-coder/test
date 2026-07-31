"""
Streamlit Make-Chain Playground

실행:
    pip install streamlit openai numpy pypdf python-docx pandas openpyxl
    streamlit run make_chain_streamlit.py

지원 파일:
    .txt, .md, .py, .json, .csv, .pdf, .docx, .xlsx

주의:
- API 키는 브라우저 세션의 st.session_state에만 보관하며 파일에 저장하지 않습니다.
- 업로드 문서는 메모리에서 청크/임베딩 처리합니다.
- 모델 접근 권한은 OpenAI 계정마다 다를 수 있으므로 화면에서 모델명을 바꿀 수 있습니다.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
import streamlit as st
from openai import OpenAI


# -----------------------------
# 기본 설정
# -----------------------------
st.set_page_config(
    page_title="Make Chain Playground",
    page_icon="⛓️",
    layout="wide",
)

DEFAULT_STEPS = [
    {
        "순서": 1,
        "유형": "에이전트",
        "이름": "분석 에이전트",
        "내용": "사용자의 요청을 정확히 분석하고 핵심 요구사항을 정리하세요.",
        "사용": True,
    },
    {
        "순서": 2,
        "유형": "프롬프트",
        "이름": "형식 지시",
        "내용": "아래 내용을 바탕으로 명확하고 실용적인 최종 답변을 작성하세요.",
        "사용": True,
    },
    {
        "순서": 3,
        "유형": "에이전트",
        "이름": "최종 답변 에이전트",
        "내용": "친절하고 정확한 한국어 도우미입니다. 근거가 부족하면 추측하지 마세요.",
        "사용": True,
    },
]


@dataclass
class DocumentChunk:
    text: str
    source: str
    chunk_id: int


# -----------------------------
# 세션 상태
# -----------------------------
def init_state() -> None:
    defaults: dict[str, Any] = {
        "api_key": "",
        "messages": [],
        "steps": pd.DataFrame(DEFAULT_STEPS),
        "rag_chunks": [],
        "rag_embeddings": None,
        "rag_file_signature": "",
        "rag_status": "업로드된 문서가 없습니다.",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# -----------------------------
# OpenAI 호출
# -----------------------------
def get_client(api_key: str) -> OpenAI:
    if not api_key.strip():
        raise ValueError("OpenAI API 키를 입력해 주세요.")
    return OpenAI(api_key=api_key.strip())


def stream_chat_completion(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_text: str,
    temperature: float,
) -> Iterable[str]:
    """사용자가 제시한 response() 함수와 같은 방식으로 스트리밍합니다."""
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        temperature=temperature,
        stream=True,
    )

    for chunk in stream:
        if not chunk.choices:
            continue
        content = chunk.choices[0].delta.content or ""
        if content:
            yield content


def complete_chat(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_text: str,
    temperature: float,
) -> str:
    return "".join(
        stream_chat_completion(
            client=client,
            model=model,
            system_prompt=system_prompt,
            user_text=user_text,
            temperature=temperature,
        )
    )


# -----------------------------
# 파일 텍스트 추출
# -----------------------------
def read_uploaded_file(uploaded_file: Any) -> str:
    name = uploaded_file.name
    suffix = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    data = uploaded_file.getvalue()

    if suffix in {"txt", "md", "py", "json"}:
        return data.decode("utf-8", errors="replace")

    if suffix == "csv":
        try:
            df = pd.read_csv(io.BytesIO(data))
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(data), encoding="cp949")
        return df.to_csv(index=False)

    if suffix == "pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF 처리를 위해 `pip install pypdf`가 필요합니다.") from exc

        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page_no, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append(f"[페이지 {page_no}]\n{text}")
        return "\n\n".join(pages)

    if suffix == "docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("DOCX 처리를 위해 `pip install python-docx`가 필요합니다.") from exc

        document = Document(io.BytesIO(data))
        parts = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(parts)

    if suffix == "xlsx":
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
        parts = []
        for sheet_name, df in sheets.items():
            parts.append(f"[시트: {sheet_name}]\n{df.to_csv(index=False)}")
        return "\n\n".join(parts)

    raise ValueError(f"지원하지 않는 파일 형식입니다: {name}")


def split_text(
    text: str,
    source: str,
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[DocumentChunk]:
    """문단 경계를 어느 정도 보존하는 단순 문자 기반 청킹."""
    normalized = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not normalized:
        return []

    chunks: list[DocumentChunk] = []
    start = 0
    chunk_id = 0

    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))

        if end < len(normalized):
            paragraph_break = normalized.rfind("\n\n", start, end)
            line_break = normalized.rfind("\n", start, end)
            sentence_break = normalized.rfind(". ", start, end)
            best_break = max(paragraph_break, line_break, sentence_break)
            if best_break > start + chunk_size // 2:
                end = best_break + 1

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(
                DocumentChunk(text=piece, source=source, chunk_id=chunk_id)
            )
            chunk_id += 1

        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)

    return chunks


def file_signature(files: list[Any]) -> str:
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode("utf-8"))
        digest.update(file.getvalue())
    return digest.hexdigest()


# -----------------------------
# RAG
# -----------------------------
def batched(items: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def create_embeddings(
    client: OpenAI,
    texts: list[str],
    embedding_model: str,
) -> np.ndarray:
    vectors: list[list[float]] = []
    for batch in batched(texts, 100):
        result = client.embeddings.create(
            model=embedding_model,
            input=batch,
        )
        vectors.extend(item.embedding for item in result.data)

    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-12, None)


def build_rag_index(
    client: OpenAI,
    files: list[Any],
    embedding_model: str,
    chunk_size: int,
    overlap: int,
) -> tuple[list[DocumentChunk], np.ndarray]:
    chunks: list[DocumentChunk] = []

    for file in files:
        text = read_uploaded_file(file)
        chunks.extend(
            split_text(
                text=text,
                source=file.name,
                chunk_size=chunk_size,
                overlap=overlap,
            )
        )

    if not chunks:
        raise ValueError("업로드 파일에서 읽을 수 있는 텍스트를 찾지 못했습니다.")

    embeddings = create_embeddings(
        client=client,
        texts=[chunk.text for chunk in chunks],
        embedding_model=embedding_model,
    )
    return chunks, embeddings


def retrieve_context(
    client: OpenAI,
    query: str,
    chunks: list[DocumentChunk],
    embeddings: np.ndarray | None,
    embedding_model: str,
    top_k: int,
) -> tuple[str, list[DocumentChunk]]:
    if not chunks or embeddings is None:
        return "", []

    query_embedding = create_embeddings(
        client=client,
        texts=[query],
        embedding_model=embedding_model,
    )[0]

    scores = embeddings @ query_embedding
    count = min(top_k, len(chunks))
    indices = np.argsort(scores)[::-1][:count]

    selected = [chunks[int(i)] for i in indices]
    context_parts = [
        f"[출처: {chunk.source} / 청크 {chunk.chunk_id + 1}]\n{chunk.text}"
        for chunk in selected
    ]
    return "\n\n---\n\n".join(context_parts), selected


# -----------------------------
# 체인 실행
# -----------------------------
def dataframe_to_steps(df: pd.DataFrame) -> list[dict[str, Any]]:
    required = {"순서", "유형", "이름", "내용", "사용"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"체인 편집기에 필요한 열이 없습니다: {', '.join(sorted(missing))}")

    working = df.copy()
    working["순서"] = pd.to_numeric(working["순서"], errors="coerce")
    working = working.dropna(subset=["순서"])
    working = working[working["사용"].fillna(False).astype(bool)]
    working = working.sort_values("순서")

    steps = []
    for _, row in working.iterrows():
        step_type = str(row["유형"]).strip()
        content = str(row["내용"]).strip()

        if step_type not in {"에이전트", "프롬프트"}:
            raise ValueError(f"알 수 없는 단계 유형입니다: {step_type}")
        if not content:
            continue

        steps.append(
            {
                "type": step_type,
                "name": str(row["이름"]).strip() or step_type,
                "content": content,
            }
        )

    if not steps:
        raise ValueError("사용할 체인 단계가 없습니다.")
    return steps


def format_history(messages: list[dict[str, str]], max_messages: int = 8) -> str:
    recent = messages[-max_messages:]
    if not recent:
        return ""

    lines = []
    for message in recent:
        role = "사용자" if message["role"] == "user" else "어시스턴트"
        lines.append(f"{role}: {message['content']}")
    return "\n".join(lines)


def run_chain(
    client: OpenAI,
    user_input: str,
    steps: list[dict[str, Any]],
    model: str,
    temperature: float,
    rag_context: str,
    conversation_history: str,
    use_history: bool,
) -> tuple[str, list[dict[str, str]]]:
    current = user_input
    trace: list[dict[str, str]] = []

    shared_context_parts = []
    if use_history and conversation_history:
        shared_context_parts.append(
            "[이전 대화]\n"
            + conversation_history
            + "\n\n이전 답변을 무조건 따르지 말고, 현재 요청과 충돌하면 현재 요청을 우선하세요."
        )
    if rag_context:
        shared_context_parts.append(
            "[검색된 참고 문서]\n"
            + rag_context
            + "\n\n문서에 없는 사실은 문서에 있다고 꾸며내지 마세요."
        )
    shared_context = "\n\n".join(shared_context_parts)

    for index, step in enumerate(steps, start=1):
        before = current

        if step["type"] == "프롬프트":
            current = f"{step['content']}\n\n{current}"
        else:
            user_payload = current
            if shared_context:
                user_payload = f"{shared_context}\n\n[현재 처리할 내용]\n{current}"

            current = complete_chat(
                client=client,
                model=model,
                system_prompt=step["content"],
                user_text=user_payload,
                temperature=temperature,
            )

        trace.append(
            {
                "단계": f"{index}. {step['name']}",
                "유형": step["type"],
                "입력": before,
                "출력": current,
            }
        )

    return current, trace


# -----------------------------
# UI
# -----------------------------
st.title("⛓️ Make Chain Playground")
st.caption(
    "에이전트와 문자열 프롬프트를 원하는 순서로 연결하고, 업로드 문서를 RAG로 참조하는 채팅형 실험실"
)

with st.sidebar:
    st.header("1. API 및 모델")

    api_key = st.text_input(
        "OpenAI API Key",
        value=st.session_state.api_key,
        type="password",
        placeholder="sk-...",
        help="키는 현재 Streamlit 세션에만 저장되며 파일로 기록하지 않습니다.",
    )
    st.session_state.api_key = api_key

    model = st.text_input(
        "채팅 모델",
        value="gpt-5.6",
        help="계정에서 사용할 수 있는 모델명을 입력하세요.",
    )
    embedding_model = st.text_input(
        "임베딩 모델",
        value="text-embedding-3-small",
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.3,
        step=0.1,
    )
    use_history = st.checkbox("이전 대화 문맥 포함", value=True)

    st.divider()
    st.header("2. RAG 문서")

    uploaded_files = st.file_uploader(
        "참고 파일 업로드",
        type=["txt", "md", "py", "json", "csv", "pdf", "docx", "xlsx"],
        accept_multiple_files=True,
    )

    chunk_size = st.number_input(
        "청크 크기(문자)",
        min_value=300,
        max_value=5000,
        value=1200,
        step=100,
    )
    overlap = st.number_input(
        "청크 겹침(문자)",
        min_value=0,
        max_value=1000,
        value=200,
        step=50,
    )
    top_k = st.slider("검색 청크 수", 1, 10, 4)

    build_index = st.button(
        "문서 인덱스 생성·갱신",
        use_container_width=True,
        type="primary",
    )

    if build_index:
        if not uploaded_files:
            st.warning("먼저 참고 파일을 업로드해 주세요.")
        elif not api_key:
            st.warning("API 키를 입력해 주세요.")
        else:
            try:
                with st.spinner("문서를 읽고 임베딩을 생성하는 중..."):
                    client = get_client(api_key)
                    chunks, embeddings = build_rag_index(
                        client=client,
                        files=uploaded_files,
                        embedding_model=embedding_model,
                        chunk_size=int(chunk_size),
                        overlap=int(overlap),
                    )
                    st.session_state.rag_chunks = chunks
                    st.session_state.rag_embeddings = embeddings
                    st.session_state.rag_file_signature = file_signature(uploaded_files)
                    st.session_state.rag_status = (
                        f"{len(uploaded_files)}개 파일 · {len(chunks)}개 청크 준비 완료"
                    )
                st.success(st.session_state.rag_status)
            except Exception as exc:
                st.error(f"RAG 인덱스 생성 실패: {exc}")

    st.info(st.session_state.rag_status)

    if uploaded_files and st.session_state.rag_file_signature:
        current_signature = file_signature(uploaded_files)
        if current_signature != st.session_state.rag_file_signature:
            st.warning("업로드 파일이 바뀌었습니다. 인덱스를 다시 생성해 주세요.")

    st.divider()
    if st.button("대화 초기화", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


chain_tab, chat_tab = st.tabs(["🧩 체인 편집", "💬 챗봇"])

with chain_tab:
    st.subheader("에이전트 및 프롬프트 편집")
    st.write(
        "`에이전트`는 내용을 LLM에 전달해 변환하고, "
        "`프롬프트`는 현재 내용의 앞에 문자열을 추가합니다. "
        "행을 추가하거나 삭제하고 순서 숫자를 바꾸면 됩니다."
    )

    edited_steps = st.data_editor(
        st.session_state.steps,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "순서": st.column_config.NumberColumn(
                "순서", min_value=1, step=1, required=True
            ),
            "유형": st.column_config.SelectboxColumn(
                "유형",
                options=["에이전트", "프롬프트"],
                required=True,
            ),
            "이름": st.column_config.TextColumn("이름", required=True),
            "내용": st.column_config.TextColumn(
                "시스템 프롬프트 또는 추가 문자열",
                width="large",
                required=True,
            ),
            "사용": st.column_config.CheckboxColumn("사용", default=True),
        },
        key="steps_editor",
    )
    st.session_state.steps = edited_steps

    col1, col2 = st.columns(2)
    with col1:
        if st.button("기본 체인으로 복원"):
            st.session_state.steps = pd.DataFrame(DEFAULT_STEPS)
            st.rerun()
    with col2:
        chain_json = edited_steps.to_json(
            orient="records",
            force_ascii=False,
            indent=2,
        )
        st.download_button(
            "체인 JSON 다운로드",
            data=chain_json,
            file_name="chain_config.json",
            mime="application/json",
            use_container_width=True,
        )

    imported_config = st.file_uploader(
        "체인 JSON 불러오기",
        type=["json"],
        key="chain_json_uploader",
    )
    if imported_config is not None:
        try:
            records = json.loads(imported_config.getvalue().decode("utf-8"))
            imported_df = pd.DataFrame(records)
            if st.button("불러온 체인 적용"):
                dataframe_to_steps(imported_df)
                st.session_state.steps = imported_df
                st.rerun()
        except Exception as exc:
            st.error(f"체인 설정을 읽지 못했습니다: {exc}")


with chat_tab:
    st.subheader("체인 챗봇")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("참조한 문서 청크"):
                    for source in message["sources"]:
                        st.caption(source)
            if message.get("trace"):
                with st.expander("체인 실행 과정"):
                    for item in message["trace"]:
                        st.markdown(f"**{item['단계']} · {item['유형']}**")
                        st.text_area(
                            "출력",
                            value=item["출력"],
                            height=140,
                            disabled=True,
                            key=f"saved_{message.get('id', '')}_{item['단계']}",
                        )

    prompt = st.chat_input("메시지를 입력하세요")

    if prompt:
        st.session_state.messages.append(
            {"role": "user", "content": prompt}
        )
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if not api_key:
                error_text = "왼쪽 사이드바에 OpenAI API 키를 입력해 주세요."
                st.error(error_text)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_text}
                )
            else:
                try:
                    client = get_client(api_key)
                    steps = dataframe_to_steps(st.session_state.steps)

                    rag_context = ""
                    selected_chunks: list[DocumentChunk] = []

                    if (
                        st.session_state.rag_chunks
                        and st.session_state.rag_embeddings is not None
                    ):
                        with st.status("관련 문서를 검색하는 중...", expanded=False):
                            rag_context, selected_chunks = retrieve_context(
                                client=client,
                                query=prompt,
                                chunks=st.session_state.rag_chunks,
                                embeddings=st.session_state.rag_embeddings,
                                embedding_model=embedding_model,
                                top_k=top_k,
                            )

                    history = format_history(
                        st.session_state.messages[:-1],
                        max_messages=8,
                    )

                    with st.status("체인을 실행하는 중...", expanded=False) as status:
                        result, trace = run_chain(
                            client=client,
                            user_input=prompt,
                            steps=steps,
                            model=model,
                            temperature=temperature,
                            rag_context=rag_context,
                            conversation_history=history,
                            use_history=use_history,
                        )
                        status.update(label="체인 실행 완료", state="complete")

                    st.markdown(result)

                    source_labels = [
                        f"{chunk.source} · 청크 {chunk.chunk_id + 1}"
                        for chunk in selected_chunks
                    ]
                    if source_labels:
                        with st.expander("참조한 문서 청크"):
                            for label in source_labels:
                                st.caption(label)

                    with st.expander("체인 실행 과정"):
                        for item in trace:
                            st.markdown(f"**{item['단계']} · {item['유형']}**")
                            st.text_area(
                                "출력",
                                value=item["출력"],
                                height=140,
                                disabled=True,
                                key=f"new_{len(st.session_state.messages)}_{item['단계']}",
                            )

                    st.session_state.messages.append(
                        {
                            "id": len(st.session_state.messages),
                            "role": "assistant",
                            "content": result,
                            "sources": source_labels,
                            "trace": trace,
                        }
                    )

                except Exception as exc:
                    error_text = f"실행 중 오류가 발생했습니다: {exc}"
                    st.error(error_text)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_text}
                    )
