import os

# Runtime safeguards
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import pandas as pd
import faiss
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from src import config, preprocessing


class NidecModelEngine:
    """
    Read-only inference engine with hybrid strategy
    and deterministic review logic.
    """

    def __init__(self):
        print("[INIT] Loading Model Engine...")

        self.artifacts_path = config.MODELS_DIR
        self.resources_path = config.RESOURCES_DIR

        # Strategy parameters
        self.SEARCH_K = 50
        self.LEXICAL_WEIGHT = 0.1
        self.VENDOR_WEIGHT = 0.1
        self.REVIEW_THRESHOLD = 0.5

        # Load artifacts
        self.pbi_key_map, self.corpus_ids = self._load_artifacts_data()
        self.maps = self._load_maps_weighted()

        # -------------------------------
        # Model loading
        # -------------------------------
        base_path = os.path.join(self.artifacts_path, "v2_e5_base_TSDAE")
        adapter_path = os.path.join(
            self.artifacts_path, "v2_e5_ft_hard_mining_bs16"
        )

        self.model = SentenceTransformer(
            base_path,
            device="cpu",
            tokenizer_kwargs={"clean_up_tokenization_spaces": True}
        )

        if os.path.exists(adapter_path):
            self.model.load_adapter(adapter_path)

        # -------------------------------
        # FAISS
        # -------------------------------
        index_path = os.path.join(self.artifacts_path, "corpus_index.faiss")
        self.group_index = faiss.read_index(index_path)

        print("[INIT] Engine ready.")


    # ======================================================
    # Loaders
    # ======================================================

    def _load_artifacts_data(self):
        ids_path = os.path.join(self.artifacts_path, "corpus_ids.json")
        with open(ids_path, "r", encoding="utf-8") as f:
            corpus_ids = json.load(f)

        pbi_map = {}
        xlsx_path = os.path.join(self.artifacts_path, "PBI_KEYS.xlsx")

        if os.path.exists(xlsx_path):
            df = pd.read_excel(xlsx_path, dtype=str)
            df.columns = [c.strip().upper() for c in df.columns]

            for _, row in df.iterrows():
                grp = preprocessing.normalize_text(row.get("GROUP", ""))
                key = row.get("PBI_KEY") or row.get("PBI KEY")
                if grp:
                    pbi_map[grp] = str(key).strip()

        return pbi_map, corpus_ids


    def _load_maps_weighted(self):
        path = os.path.join(self.resources_path, "maps_weighted.json")
        if not os.path.exists(path):
            return {}

        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        maps = {}

        if "vendor_map_cat" in raw:
            maps["vendor"] = {
                str(v).split(".")[0].strip(): {
                    preprocessing.normalize_text(cat): float(w)
                    for cat, w in cats.items()
                }
                for v, cats in raw["vendor_map_cat"].items()
            }

        if "site_map_grp" in raw:
            maps["site"] = {
                preprocessing.normalize_text(site): {
                    preprocessing.normalize_text(grp)
                    for grp in groups
                }
                for site, groups in raw["site_map_grp"].items()
            }

        return maps


    # ======================================================
    # Prediction
    # ======================================================

    def predict_batch(self, items, batch_size=100):
        results = []

        print(f"[ENGINE] Predicting {len(items)} items...")

        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]

            # --------------------------------------------------
            # 1. Preprocessing + Translation
            # --------------------------------------------------
            queries = []
            
            for x in tqdm(chunk, desc="Translating/Preprocessing"):
                # A. Run translation (and norm)
                processed_desc = preprocessing.prepare_text_for_embedding(
                    x.get("description", "")
                )
                
                # B. Save back to item for internal logic
                x["_processed_desc"] = processed_desc
                
                # C. Build Query
                queries.append(
                    f"query: Vendor: {x.get('vendor', '')} | Desc: {processed_desc}"
                )

            # --------------------------------------------------
            # 2. Embedding & Search
            # --------------------------------------------------
            embeddings = self.model.encode(
                queries,
                normalize_embeddings=True
            )

            distances, indices = self.group_index.search(
                embeddings, self.SEARCH_K
            )

            # --------------------------------------------------
            # 3. Hybrid Reranking & Result Construction
            # --------------------------------------------------
            for j, item in enumerate(chunk):
                candidates = []

                for k in range(self.SEARCH_K):
                    idx = indices[j][k]
                    path = self.corpus_ids[idx]
                    cat, fam, grp = path.split(" > ")

                    candidates.append({
                        "cat": cat,
                        "fam": fam,
                        "grp": grp,
                        "score": float(distances[j][k]),
                        "full": path
                    })

                # Pass TRANSLATED text to strategy
                reranked = self._strategy_hybrid_combo(
                    candidates,
                    item.get("_processed_desc", ""), 
                    item.get("vendor", ""),
                    item.get("site", "")
                )

                best = reranked[0]
                final_score = best["score"]

                review_status = (
                    "REVIEW_REQUIRED"
                    if final_score < self.REVIEW_THRESHOLD
                    else "AUTO_APPROVED"
                )

                # -------------------------------
                # Construct Result (AGORA COM TRADUÇÃO)
                # -------------------------------
                result = {
                    # --- NOVO CAMPO ---
                    # Retorna a descrição traduzida/limpa que foi usada pela IA
                    "material_description": item.get("_processed_desc", ""),
                    
                    "category": best["cat"],
                    "family": best["fam"],
                    "group": best["grp"],
                    "confidence": round(final_score, 4),
                    "pbi_key": self.pbi_key_map.get(
                        preprocessing.normalize_text(best["grp"]), ""
                    ),
                    "review_status": review_status,
                    "strategy": "Hybrid_V3_Translated",

                    "PRED_CAT_2": "", "PRED_FAM_2": "", "PRED_GRP_2": "", "SCORE_2": "",
                    "PRED_CAT_3": "", "PRED_FAM_3": "", "PRED_GRP_3": "", "SCORE_3": ""
                }

                if review_status == "REVIEW_REQUIRED":
                    if len(reranked) > 1:
                        c2 = reranked[1]
                        result.update({
                            "PRED_CAT_2": c2["cat"],
                            "PRED_FAM_2": c2["fam"],
                            "PRED_GRP_2": c2["grp"],
                            "SCORE_2": round(c2["score"], 4)
                        })

                    if len(reranked) > 2:
                        c3 = reranked[2]
                        result.update({
                            "PRED_CAT_3": c3["cat"],
                            "PRED_FAM_3": c3["fam"],
                            "PRED_GRP_3": c3["grp"],
                            "SCORE_3": round(c3["score"], 4)
                        })

                results.append(result)

        return results


    # ======================================================
    # Hybrid Strategy
    # ======================================================

    def _strategy_hybrid_combo(self, candidates, desc_query, vendor_code, site):
        pool = candidates

        norm_site = preprocessing.normalize_text(site)
        site_map = self.maps.get("site", {})

        if norm_site in site_map:
            filtered = [
                c for c in candidates
                if preprocessing.normalize_text(c["grp"]) in site_map[norm_site]
            ]
            if filtered:
                pool = filtered

        vendor_map = self.maps.get("vendor", {})
        v_code = str(vendor_code).split(".")[0].strip()
        cat_weights = vendor_map.get(v_code, {})

        final = []
        for c in pool:
            new_c = c.copy()

            # Uses English description for lexical matching
            lex = preprocessing.calculate_lexical_score(
                desc_query,
                f"{c['cat']} {c['fam']} {c['grp']}"
            )

            vendor_boost = cat_weights.get(
                preprocessing.normalize_text(c["cat"]), 0.0
            )

            new_c["score"] += (
                lex * self.LEXICAL_WEIGHT +
                vendor_boost * self.VENDOR_WEIGHT
            )

            final.append(new_c)

        final.sort(key=lambda x: x["score"], reverse=True)
        return final
    