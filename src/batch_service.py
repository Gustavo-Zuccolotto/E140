import os
import time
import requests
import pandas as pd
from src.data_loader import load_data, save_predictions

# CONFIGURAÇÃO DA API
# Se o seu terminal do servidor diz "Uvicorn running on http://127.0.0.1:8000", use 8000.
# Se diz 8080, mude para 8080 aqui.
API_URL = "http://localhost:8000/predict" 

def run_batch_process():
    print(f"[INFO] Starting Batch Processing: {pd.Timestamp.now()}...")
    
    # 1. Carrega Dados
    df_model, df_history = load_data()
    
    print(f"\n[LOAD REPORT]")
    print(f" -> Total Loaded:      {len(df_model) + len(df_history)}")
    print(f" -> History Matched:   {len(df_history)} (Skipping AI)")
    print(f" -> Model Input:       {len(df_model)} (Sending to AI)")

    if df_model.empty:
        print("[INFO] No new items to predict.")
        # Salva o histórico mesmo que não tenha novos, para garantir consistência
        save_predictions(df_history)
        return

    # 2. Prepara Lotes (Chunks)
    items = []
    for _, row in df_model.iterrows():
        items.append({
            "description": str(row.get("MATERIAL_DESCRIPTION", "")),
            "vendor": str(row.get("VENDOR_NAME", "")),
            "site": str(row.get("SITE_NAME", ""))
        })

    # 3. Envia para a API em pedaços (Batching)
    chunk_size = 5
    print(f"[INFO] Processing {len(items)} items in chunks of {chunk_size}...")
    
    all_predictions = []
    
    for i in range(0, len(items), chunk_size):
        chunk = items[i:i + chunk_size]
        payload = {"items": chunk}
        
        try:
            # AQUI ESTAVA O ERRO PROVAVELMENTE (Timeout ou URL errada)
            response = requests.post(API_URL, json=payload, timeout=10000) # Timeout alto para IA
            
            if response.status_code == 200:
                batch_preds = response.json()
                all_predictions.extend(batch_preds)
                print(f" -> Chunk {i//chunk_size + 1} processed. ({len(batch_preds)} items)")
            else:
                print(f"[ERROR] API returned {response.status_code} - {response.text}")
                # Em caso de erro, adiciona placeholders para não quebrar o index
                all_predictions.extend([{} for _ in chunk])
                
        except Exception as e:
            print(f"[CRITICAL] Connection failed: {e}")
            all_predictions.extend([{} for _ in chunk])

    # 4. Mapeia Resultados de volta para o DataFrame
    print("[INFO] Mapping results to DataFrame...")
    df_preds = pd.DataFrame(all_predictions)
    
    # Converte chaves da API (minúsculas) para colunas do Excel (Maiúsculas)
    # Ex: 'category' -> 'CATEGORY', 'score_1' -> 'SCORE_1'
    df_preds.columns = [c.upper() for c in df_preds.columns]
    
    # Alinha índices
    df_preds.index = df_model.index
    
    # Atualiza colunas no df_model
    for col in df_preds.columns:
        df_model[col] = df_preds[col]

    # Marca a estratégia usada
    df_model["STRATEGY"] = df_model["STRATEGY"].fillna("AI_BATCH_API")

    # 5. Salva Tudo
    df_final = pd.concat([df_model, df_history], ignore_index=True)
    save_predictions(df_final)
    print("[INFO] Batch Process Finished Successfully.")

if __name__ == "__main__":
    run_batch_process()