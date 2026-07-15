import os
import re
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_KEY=""

client = OpenAI()

def estrai_info_con_openai(testo):
    prompt = f"""Estrai le seguenti informazioni dal testo:
- nome completo
- email
- numero di telefono

Restituisci solo un dizionario JSON nel formato:
{{"nome": "...", "email": "...", "phone": "..."}}

Testo: {testo}
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )
    return response.choices[0].message.content

documents_dir = "ricette"
documents = []
metadatas = []
ids = []
id_counter = 0

print("Fase 1: Lettura dei curriculum e splitting dei testi...")
if not os.path.exists(documents_dir):
    print(f"ATTENZIONE: Crea una cartella chiamata '{documents_dir}' e inserisci i file .txt dei curriculum!")
    os.makedirs(documents_dir)

for filename in os.listdir(documents_dir):
    if filename.endswith(".txt"):
        with open(os.path.join(documents_dir, filename), 'r', encoding='utf-8') as file:
            # Sostituisce i ritorni a capo con i punti e divide il testo ad ogni '### '
            chunks = file.read().replace('\n', '.').split('### ') 
            
            # Estraiamo le informazioni del candidato (solitamente nel primo o secondo chunk)
            info_candidato = chunks[1] if len(chunks) > 1 else chunks[0]
            
            for chunk in chunks:
                if not chunk.isspace() and chunk != "":
                    documents.append(chunk)
                    metadatas.append({
                        "source": filename,
                        "info": info_candidato
                    })
                    ids.append(str(id_counter))
                    id_counter += 1

print(f"Caricati {len(documents)} frammenti di testo da analizzare.")

print("\nFase 2: Inizializzazione del Database Vettoriale (ChromaDB)...")
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=OPENAI_KEY,
    model_name="text-embedding-3-small"
)
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(
    name="CVs",
    embedding_function=openai_ef
)

collection.add(
    documents=documents,
    metadatas=metadatas,
    ids=ids
)
print("Documenti indicizzati con successo!")

user_question = "Vorrei preparare una torta di mele soffice per chi è celiaco, come posso fare?"
print(f"\nDomanda Utente: '{user_question}'")
print("Fase 3: Ricerca del candidato più idoneo nel database...")

results = collection.query(
    query_texts=[user_question],
    n_results=1
)

documento_migliore = results['documents'][0][0]
metadata_migliore = results['metadatas'][0][0]

print("Fase 4: Generazione della risposta finale con GPT-4o-mini...")

context = (
    f"CONTESTO: nome file {metadata_migliore['source']} "
    f"ecco il paragrafo piu' significativo: {documento_migliore} "
    f"ricorda sempre di menzionare il nome del candidato all'inizio e i dati personali alla fine per il contatto, "
    f"ti lascio tutto qui: {metadata_migliore['info']}"
)

prompt = f"""Dato il seguente contesto {context} rispondi alla domanda dell'utente '{user_question}' 
spiegando che nel file individuato c'e' il profilo piu' adatto. 
Argomenta la scelta utilizzando il contenuto del testo individuato nel contesto.
"""

completion = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {
            "role": "developer", 
            "content": "Sei un cuoco stellato, esperto in ricette e intolleranze alimentari" 
        },
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print("\n=== RISPOSTA CHEF STELLATO ===")
print(completion.choices[0].message.content)
print("================ Buon Appetito ================")