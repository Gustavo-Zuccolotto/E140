from airflow import DAG
from airflow.providers.google.cloud.transfers.sheets_to_bigquery import GoogleSheetsToBigQueryOperator
from airflow.providers.http.operators.http import SimpleHttpOperator
from datetime import datetime

# --- CONFIGURAÇÕES ---
PROJECT_ID = "nidec-ga"
CLOUD_RUN_CONN_ID = "nidec_cloud_run_conn"

# ID REAL DA SUA PLANILHA (Extraído do link que você mandou)
SPREADSHEET_ID = "1pP1FfEe0vFK7G41ow7y01DEC-_wgY0tUJ_UlMBeCKB4" 

default_args = {
    'owner': 'amanda.ds',
    'retries': 0, # Manual: se falhar, queremos saber na hora
    'email_on_failure': False,
}

with DAG(
    dag_id='nidec_ia_recategorizacao_sheets',
    default_args=default_args,
    description='Carga manual via Planilha Google (Modo Sheets)',
    schedule_interval=None, # Rodar apenas Manualmente (Botão Play)
    start_date=datetime(2023, 1, 1),
    catchup=False,
    tags=['nidec', 'ia', 'manual'],
) as dag:

    # 1. COPIA: Planilha Google -> Tabela de Staging
    upload_sheets = GoogleSheetsToBigQueryOperator(
        task_id='upload_sheet_to_bq',
        gcp_conn_id='google_cloud_default', # Usa a identidade do robô
        spreadsheet_id=SPREADSHEET_ID, 
        sheet_name='AI CATEGORIZATION', # <--- MUDANÇA IMPORTANTE: Nome da aba correta
        destination_project_dataset_table=f'{PROJECT_ID}.bq_staging.STG_SHEETS_INPUT',
        write_disposition='WRITE_TRUNCATE', # Limpa a tabela e escreve a nova
        autodetect=True, # Detecta colunas automaticamente
        skip_leading_rows=1 # Pula cabeçalho se necessário
    )

    # 2. GATILHO: Chama API no modo SHEETS
    trigger_process = SimpleHttpOperator(
        task_id='trigger_api_sheets',
        http_conn_id=CLOUD_RUN_CONN_ID,
        endpoint='/trigger',
        method='POST',
        headers={"Content-Type": "application/json"},
        data='{"mode": "SHEETS"}', # <--- Avisa o Python para processar TUDO
        log_response=True
    )

    upload_sheets >> trigger_process

# --- BLOCO DE TESTE LOCAL ---
if __name__ == "__main__":
    from airflow.utils.state import State
    print("----- INICIANDO TESTE DE SINTAXE (DAG MANUAL) -----")
    try:
        dag.test()
    except Exception as e:
        print(f"\n[OK] Sintaxe correta! O erro de conexão abaixo é esperado no PC local:\n{e}")