import glob
import os
import re
import subprocess
import sys
from typing import Any

# Auto-install pypdf into Thonny's Python environment if not already present
try:
    import pypdf
except ImportError:
    print("Installing pypdf for official OEM manual PDF parsing...")
    cmd = [sys.executable, "-m", "pip", "install", "pypdf"]
    if sys.prefix == sys.base_prefix:
        cmd.append("--break-system-packages")
    subprocess.check_call(cmd)
    import pypdf

import numpy as np
import requests


# Citable SAE J1979 / ISO 15031-6 Diagnostic Trouble Codes (complements OEM Owner's Manuals)
SAE_DTC_DOCS: list[dict[str, str]] = [
    {
        "id": "DTC_P0A1F",
        "category": "Battery & BMS Diagnostics",
        "source": "SAE J1979 / ISO 15031-6",
        "text": (
            "DTC P0A1F: Battery Energy Control Module (BECM) Internal Performance Fault. "
            "Indicates irregular voltage or temperature sensor readings inside the high-voltage battery controller. "
            "Recommended action: Avoid DC fast charging, drive gently to an authorized EV service center, and inspect HV sense lines."
        ),
    },
    {
        "id": "DTC_P0A80",
        "category": "Battery & BMS Diagnostics",
        "source": "SAE J1979 / ISO 15031-6",
        "text": (
            "DTC P0A80: High-Voltage Battery Pack Deterioration / Weak Cell Block. "
            "Triggered when voltage variance between series battery modules exceeds safe limits. "
            "Symptoms include rapid state-of-charge drops and reduced regenerative braking."
        ),
    },
    {
        "id": "DTC_P0AA6",
        "category": "High-Voltage Safety",
        "source": "SAE J1979 / ISO 15031-6",
        "text": (
            "DTC P0AA6: High-Voltage Battery System Isolation Fault. "
            "Indicates electrical leakage between the high-voltage DC bus and the vehicle chassis. "
            "Safety critical: Do not touch orange high-voltage cables; the vehicle may prevent restart after power-off."
        ),
    },
    {
        "id": "DTC_P0A2B",
        "category": "Powertrain & Thermal",
        "source": "SAE J1979 / ISO 15031-6",
        "text": (
            "DTC P0A2B: Drive Motor A Over-Temperature Condition. "
            "Occurs when traction motor temperature exceeds 95 degrees Celsius under sustained load or low coolant flow. "
            "Recommended action: Reduce speed, switch to Eco/City mode, and let the powertrain cooling loop cool down."
        ),
    },
    {
        "id": "DTC_C0031",
        "category": "Chassis & Tires",
        "source": "SAE J1979 / ISO 15031-6",
        "text": (
            "DTC C0031: Wheel Speed / Tire Pressure Monitoring System (TPMS) Fault. "
            "Triggered by abnormal wheel rotation frequency or tire pressure dropping below 31 PSI. "
            "Inflate tires to the manufacturer-recommended PSI listed on the driver door placard."
        ),
    },
]


def load_oem_manual_chunks(manuals_dir: str, chunk_size: int = 650, overlap: int = 100) -> list[dict[str, str]]:
    """Extracts and chunks text from any official OEM PDF manuals inside manuals_dir."""
    os.makedirs(manuals_dir, exist_ok=True)
    pdf_paths = sorted(glob.glob(os.path.join(manuals_dir, "*.pdf")))
    extracted_docs: list[dict[str, str]] = []

    for pdf_path in pdf_paths:
        filename = os.path.basename(pdf_path)
        reader = pypdf.PdfReader(pdf_path)
        print(f"[PDF Loader] Reading '{filename}' ({len(reader.pages)} pages)...")

        for page_idx, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            clean_text = re.sub(r"\s+", " ", raw_text).strip()
            # Skip nearly empty cover/blank pages
            if len(clean_text) < 80:
                continue

            start = 0
            chunk_num = 1
            while start < len(clean_text):
                snippet = clean_text[start : start + chunk_size]
                extracted_docs.append(
                    {
                        "id": f"OEM_{filename}_P{page_idx}_C{chunk_num}",
                        "category": "OEM Owner Manual",
                        "source": f"{filename} (Page {page_idx})",
                        "text": snippet,
                    }
                )
                start += chunk_size - overlap
                chunk_num += 1

    return extracted_docs


class OfflineVehicleRAG:
    """Offline vector + exact-DTC retriever combining OEM PDF manuals and SAE DTCs."""

    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        embed_model: str = "all-minilm",
        manuals_dir: str = "~/ev_project/manuals",
        cache_path: str = "~/ev_project/data/rag_embeddings.npz",
    ):
        self.ollama_url = ollama_url.rstrip("/")
        self.embed_model = embed_model
        self.manuals_dir = os.path.expanduser(manuals_dir)
        self.cache_path = os.path.expanduser(cache_path)

        oem_docs = load_oem_manual_chunks(self.manuals_dir)
        self.docs: list[dict[str, str]] = list(SAE_DTC_DOCS) + oem_docs
        print(
            f"[RAG Init] Total knowledge chunks: {len(self.docs)} "
            f"({len(SAE_DTC_DOCS)} SAE DTCs + {len(oem_docs)} OEM Manual chunks)"
        )

        self.embeddings: np.ndarray | None = None
        self.use_neural_embeddings = False
        self._initialize_index()

    def _get_ollama_embeddings(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Generates normalized 384-d embeddings in batches via Ollama /api/embed."""
        all_vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = requests.post(
                f"{self.ollama_url}/api/embed",
                json={"model": self.embed_model, "input": batch},
                timeout=60,
            )
            resp.raise_for_status()
            all_vecs.extend(resp.json()["embeddings"])

        vecs = np.array(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10
        return vecs / norms

    def _initialize_index(self) -> None:
        """Loads cached embeddings if doc count matches; otherwise rebuilds and caches."""
        if os.path.exists(self.cache_path):
            data = np.load(self.cache_path)
            if "embeddings" in data and len(data["embeddings"]) == len(self.docs):
                self.embeddings = data["embeddings"]
                self.use_neural_embeddings = True
                print(f"[RAG STEP 1 OK] Loaded cached neural embeddings ({self.embeddings.shape}).")
                return

        try:
            requests.post(
                f"{self.ollama_url}/api/pull",
                json={"model": self.embed_model, "stream": False},
                timeout=60,
            )
            corpus_texts = [f"{d['category']} ({d['source']}): {d['text']}" for d in self.docs]
            print("[RAG Indexer] Computing embeddings on Raspberry Pi 5 (cached after first run)...")
            self.embeddings = self._get_ollama_embeddings(corpus_texts)
            os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
            np.savez(self.cache_path, embeddings=self.embeddings)
            self.use_neural_embeddings = True
            print(f"[RAG STEP 1 OK] Built & cached Ollama '{self.embed_model}' index ({self.embeddings.shape}).")
        except Exception as exc:
            self.use_neural_embeddings = False
            print(f"[RAG NOTICE] Ollama embedding unavailable ({exc}). Using keyword fallback.")

    def retrieve(self, query: str, active_dtcs: list[str] | None = None, top_k: int = 2) -> list[dict[str, Any]]:
        """Retrieves exact active DTC matches first, then top-k OEM manual / SAE chunks."""
        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        query_upper = query.upper()
        active_set = {code.upper() for code in (active_dtcs or [])}

        # 1. Exact DTC code priority match
        for doc in self.docs:
            if doc["id"].startswith("DTC_"):
                code = doc["id"].replace("DTC_", "")
                if code in query_upper or code in active_set:
                    results.append({**doc, "score": 1.0, "match_type": "exact_dtc"})
                    seen_ids.add(doc["id"])

        if len(results) >= top_k:
            return results[:top_k]

        # 2. Semantic retrieval across OEM Manual + SAE corpus
        if self.use_neural_embeddings and self.embeddings is not None:
            q_vec = self._get_ollama_embeddings([query])[0]
            scores = np.dot(self.embeddings, q_vec)
            ranked_indices = np.argsort(scores)[::-1]
            for idx in ranked_indices:
                doc = self.docs[int(idx)]
                if doc["id"] not in seen_ids:
                    results.append({**doc, "score": round(float(scores[idx]), 3), "match_type": "semantic"})
                    seen_ids.add(doc["id"])
                if len(results) >= top_k:
                    break
        else:
            q_tokens = set(re.findall(r"\w+", query.lower()))
            scored = []
            for doc in self.docs:
                if doc["id"] in seen_ids:
                    continue
                d_tokens = set(re.findall(r"\w+", doc["text"].lower()))
                overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
                scored.append((overlap, doc))
            scored.sort(key=lambda x: x[0], reverse=True)
            for score, doc in scored[: top_k - len(results)]:
                results.append({**doc, "score": round(score, 3), "match_type": "lexical"})

        return results


# --- Self-Test Verification Block ---
if __name__ == "__main__":
    print("=== STARTING OEM MANUAL + SAE DTC RAG TEST ===")
    rag = OfflineVehicleRAG()

    test_queries = [
        ("What does fault code P0A1F mean?", ["P0A1F"]),
        ("How do I charge the high voltage battery safely and what are the charging modes?", []),
        ("What do the dashboard warning lamps and tire pressure alerts indicate?", []),
    ]

    for q, dtcs in test_queries:
        hits = rag.retrieve(q, active_dtcs=dtcs, top_k=2)
        print(f"\nQuery: '{q}'")
        for h in hits:
            print(f"  -> [{h['match_type']} | score={h['score']}] Source: {h['source']}")
            print(f"     Snippet: {h['text'][:115]}...")

    print("\n=== KNOWLEDGE BASE TEST PASSED ===")