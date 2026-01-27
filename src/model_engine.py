import os
import sys
import collections
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from src import config
from src.preprocessing import create_input_features

# --- ENV OPTIMIZATIONS ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

class NidecModelEngine:
    def __init__(self):
        print("[INIT] Loading AI Engine (Consensus Beam Search - Top 5 Options)...")
        self.artifacts_path = config.ARTIFACTS_DIR if hasattr(config, 'ARTIFACTS_DIR') else os.path.join(config.BASE_DIR, "src", "model_artifacts")
        
        # 1. LOAD REFERENCE DATA
        self.corpus_ids = self._build_corpus_ids_from_reference()
        
        # 2. LOAD MAPS
        self.maps = self._load_maps()

        # 3. LOAD MODELS
        self.models = {}
        self.indices = {}
        self.layer_map = {'CATEGORY': 'cat', 'FAMILY': 'fam', 'GROUP': 'grp'}
        
        for layer_name in ["CATEGORY", "FAMILY", "GROUP"]:
            short_key = self.layer_map[layer_name]
            self.models[short_key], self.indices[short_key] = self._load_layer(layer_name)

        print("[INIT] Engine Ready.")

    def _build_corpus_ids_from_reference(self):
        try:
            csv_path = os.path.join(self.artifacts_path, "pbi_keys.csv")
            if not os.path.exists(csv_path): raise FileNotFoundError("pbi_keys.csv missing")
            
            df = pd.read_csv(csv_path, sep=';', dtype=str)
            df = df.fillna("").apply(lambda x: x.str.strip().str.upper())
            df.columns = df.columns.str.strip().str.upper()
            if 'PBI KEY' not in df.columns and 'PBI_KEY' in df.columns:
                df.rename(columns={'PBI_KEY': 'PBI KEY'}, inplace=True)
            
            self.db_ref = df
            
            # Preserve insertion order (Critical for FAISS alignment)
            cat_ids = list(dict.fromkeys(df['CATEGORY'].tolist()))
            fam_ids = list(dict.fromkeys(zip(df['CATEGORY'], df['FAMILY'])))
            grp_ids = list(dict.fromkeys(zip(df['CATEGORY'], df['FAMILY'], df['GROUP'])))
            
            print(f"   [INFO] Corpus: {len(cat_ids)} Cats, {len(fam_ids)} Fams, {len(grp_ids)} Grps")
            return {'cat': cat_ids, 'fam': fam_ids, 'grp': grp_ids}
        except Exception as e:
            print(f"[CRITICAL] Corpus Error: {e}"); raise e

    def _load_maps(self):
        try:
            path = os.path.join(self.artifacts_path, "maps.json")
            if os.path.exists(path):
                with open(path, 'r') as f: return __import__("json").load(f)
        except: pass
        return {}

    def _load_layer(self, name):
        print(f" -> Loading {name}...")
        path = os.path.join(self.artifacts_path, f"{name}_model")
        
        if os.path.exists(os.path.join(path, "model.safetensors")):
            enc = SentenceTransformer(path, device='cpu')
        else:
            enc = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
            
        idx = faiss.read_index(os.path.join(path, f"index_{name}.faiss"))
        return enc, idx

    def _run_semantic_search(self, layer, query, candidates, top_k):
        index = self.indices[layer]
        corpus = self.corpus_ids[layer]
        search_k = min(index.ntotal, 500)
        
        if len(query.shape) == 1: query = query.reshape(1, -1)
        D, I = index.search(query, search_k)
        
        results = []
        cand_set = set(candidates)
        
        for i, idx in enumerate(I[0]):
            if idx == -1 or idx >= len(corpus): continue
            real_id = corpus[idx]
            if real_id in cand_set:
                results.append({'id': real_id, 'score': float(D[0][i])})
                if len(results) >= top_k: break
        return results

    def _apply_hard_filters(self, prod_input):
        vendor = str(prod_input.get('vendor_code','') or prod_input.get('VENDOR_NAME','')).strip()
        site = str(prod_input.get('site','') or prod_input.get('SITE_NAME','')).strip()
        uom = str(prod_input.get('uom','') or prod_input.get('UOM','')).strip()

        allowed = []
        if vendor and 'vendor_map_cat' in self.maps and vendor in self.maps['vendor_map_cat']:
            allowed.append(set(self.maps['vendor_map_cat'][vendor]))
        if site and 'site_map_cat' in self.maps and site in self.maps['site_map_cat']:
            allowed.append(set(self.maps['site_map_cat'][site]))
        if uom and 'uom_map_cat' in self.maps and uom in self.maps['uom_map_cat']:
            allowed.append(set(self.maps['uom_map_cat'][uom]))

        if not allowed: return self.corpus_ids['cat']
        final = allowed[0]
        for s in allowed[1:]: final = final.intersection(s)
        return list(final) if final else self.corpus_ids['cat']

    def _predict_consensus(self, vectors, prod_input):
        """
        Consensus Logic:
        1. Expand tree (Beam Search).
        2. Vote to lock Category and Family.
        3. Return Top 5 Groups for the winning Family.
        """
        BEAM_CAT = 5
        BEAM_FAM = 5
        BEAM_GRP = 10 
        
        # 1. CATEGORY EXPANSION
        candidates_cat = self._apply_hard_filters(prod_input)
        res_cat = self._run_semantic_search('cat', vectors['cat'].astype('float32'), candidates_cat, BEAM_CAT)
        
        beams = []
        
        # 2. FAMILY EXPANSION
        for rc in res_cat:
            cat_id = rc['id']
            # Filter families for this category
            cands_fam = [f for f in self.corpus_ids['fam'] if f[0] == cat_id]
            if not cands_fam: continue
            
            res_fam = self._run_semantic_search('fam', vectors['fam'].astype('float32'), cands_fam, BEAM_FAM)
            for rf in res_fam:
                beams.append({
                    'cat': cat_id,
                    'fam_tuple': rf['id'],
                    'cat_score': rc['score'],
                    'fam_score': rf['score'],
                    'partial_score': rc['score'] + rf['score']
                })
                
        if not beams: return None
        
        # Sort by partial score to weight top paths
        beams.sort(key=lambda x: x['partial_score'], reverse=True)
        top_beams = beams[:10]
        
        # VOTE 1: Best Category
        cat_votes = collections.Counter([b['cat'] for b in top_beams])
        winner_cat = cat_votes.most_common(1)[0][0]
        
        # VOTE 2: Best Family (within winning Category)
        fam_votes = collections.Counter([b['fam_tuple'][1] for b in top_beams if b['cat'] == winner_cat])
        if not fam_votes:
             winner_fam_name = top_beams[0]['fam_tuple'][1]
        else:
             winner_fam_name = fam_votes.most_common(1)[0][0]
             
        # 3. GROUP EXPANSION (Only for winning Cat/Fam)
        cands_grp = [g for g in self.corpus_ids['grp'] if g[0] == winner_cat and g[1] == winner_fam_name]
        
        final_groups = []
        if cands_grp:
            res_grp = self._run_semantic_search('grp', vectors['grp'].astype('float32'), cands_grp, BEAM_GRP)
            
            for rg in res_grp:
                final_groups.append({
                    'group': rg['id'][2],
                    'score': rg['score']
                })
        
        if not final_groups: return None
        
        # Top 1 Prediction
        best_group = final_groups[0]['group']
        
        # Top 5 Options
        top_5_options = [g['group'] for g in final_groups[:5]]
        
        # Retrieve PBI Key
        mask = (self.db_ref['CATEGORY'] == winner_cat) & \
               (self.db_ref['FAMILY'] == winner_fam_name) & \
               (self.db_ref['GROUP'] == best_group)
        pbi_key = self.db_ref.loc[mask, 'PBI KEY'].values[0] if mask.any() else None
        
        return {
            'category': winner_cat,
            'family': winner_fam_name,
            'group': best_group,
            'pbi_key': pbi_key,
            'options': top_5_options,
            'method': 'consensus_voting'
        }

    def predict_batch(self, items):
        df = pd.DataFrame(items)
        df.rename(columns={'site': 'SITE_NAME', 'vendor': 'VENDOR_NAME', 'description': 'MATERIAL_DESCRIPTION'}, inplace=True)
        texts = create_input_features(df)
        
        print(f" -> Processing {len(items)} items...")
        vc = self.models['cat'].encode(texts)
        vf = self.models['fam'].encode(texts)
        vg = self.models['grp'].encode(texts)
        
        resp = []
        for i, txt in enumerate(texts):
            vecs = {'cat': np.array([vc[i]]), 'fam': np.array([vf[i]]), 'grp': np.array([vg[i]])}
            inp = items[i] if isinstance(items, list) else items.iloc[i].to_dict()
            
            try:
                res = self._predict_consensus(vecs, inp)
                
                if res:
                    resp.append({
                        "source": "ai_consensus",
                        "category": res['category'],
                        "family": res['family'],
                        "group": res['group'],
                        "pbi_key": res['pbi_key'],
                        "group_options": str(res['options']),
                        "input_used": txt
                    })
                else:
                    resp.append({"category": None, "source": "failed"})
            except Exception as e:
                print(f"Err {i}: {e}")
                resp.append({"category": None, "source": "error"})
        return resp