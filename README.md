# Progetto_rag_tirocinio

Progetto di tirocinio per realizzare un sistema RAG (Retrieval-Augmented Generation) dedicato alle informazioni logistiche e amministrative dei presidi sanitari.

Il corpus iniziale riguarda:

- Azienda Ospedaliera Ospedali Riuniti Villa Sofia-Cervello, con i presidi Villa Sofia, Vincenzo Cervello e CTO;
- Fondazione Istituto G. Giglio di Cefalù.

Il sistema risponde a domande su indirizzi, accessi, trasporti, parcheggi, CUP, ticket, visite ai degenti, cartelle cliniche, URP, reparti, ambulatori e uffici. Non fornisce diagnosi, terapie o consigli medici personali.

## Fonti e affidabilità

I documenti derivano da siti istituzionali e riportano fonte e data di verifica. Orari, telefoni e modalità di accesso possono cambiare: le risposte devono essere controllate sulle fonti ufficiali prima di organizzare uno spostamento o una visita.

Il registro delle fonti è disponibile in `docs/registro_fonti_ospedali.md`.

## Tecnologie

- Python per la logica applicativa;
- ChromaDB per l'indice vettoriale persistente;
- Qwen tramite Ollama per embedding e generazione;
- FastAPI per le API HTTP;
- PostgreSQL per conversazioni, messaggi e fonti;
- Tavily come provider opzionale per la ricerca web.

## Struttura del progetto

```text
.
├── api.py                 # API FastAPI e contratti HTTP
├── rag_pipeline.py        # retrieval, contesto e generazione strutturata
├── hybrid_retrieval.py    # ricerca lessicale e Reciprocal Rank Fusion
├── indexing.py            # sincronizzazione idempotente di TXT e PDF
├── index_database.py      # sincronizzazione dei documenti PostgreSQL
├── database.py            # persistenza di documenti e conversazioni
├── settings.py            # percorsi e costanti tecniche condivise
├── web_search.py          # adapter del provider di ricerca web
├── web_rag.py             # pipeline web e ibrida
├── documents/             # corpus verificato da indicizzare
├── docs/                  # registro e note sulle fonti
├── static/                # risorse dell'interfaccia
└── tests/                 # test automatici e valutazioni qualitative
```

I moduli non aprono connessioni né modificano l'indice durante l'import. Gli
script operativi espongono una funzione `main()` e possono quindi essere
testati senza usare i dati persistenti del progetto.

## Architettura della pipeline

1. I documenti TXT e PDF vengono suddivisi in chunk e indicizzati nella raccolta Chroma `presidi_sanitari_chunks`.
2. La domanda viene trasformata in embedding con `qwen3-embedding:0.6b`.
3. Il recupero ibrido combina classifica vettoriale e ricerca lessicale tramite Reciprocal Rank Fusion.
4. I due chunk migliori vengono forniti a `qwen3:4b-instruct`.
5. Il modello restituisce un JSON validato da Pydantic con stato e risposta.
6. Nella chat persistente lo scambio e le fonti vengono salvati in PostgreSQL.

## Stati della risposta

- `answered`: il contesto permette di rispondere;
- `missing_information`: il contesto riguarda la struttura richiesta, ma non contiene il dettaglio;
- `not_relevant`: i documenti riguardano strutture o argomenti differenti.

Tutti e tre sono esiti previsti e restituiscono HTTP 200. Un output del modello non conforme allo schema produce HTTP 502.

## Endpoint

- `GET /health`: verifica che l'API risponda;
- `POST /search`: ricerca vettoriale e restituzione dei chunk;
- `POST /ask`: recupero ibrido e risposta strutturata;
- `POST /conversations`: creazione di una conversazione;
- `GET /conversations`: elenco delle conversazioni;
- `GET /conversations/{id}`: messaggi, stati e fonti;
- `POST /conversations/{id}/messages`: esecuzione del RAG e salvataggio dello scambio.

## Preparazione dell'ambiente

Da PowerShell, nella cartella del progetto:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

L'impostazione della execution policy con scope `Process` vale soltanto per la finestra PowerShell corrente.

## Modelli Ollama

Con Ollama installato e attivo:

```powershell
ollama pull qwen3-embedding:0.6b
ollama pull qwen3:4b-instruct
```

L'API locale di Ollama è normalmente disponibile su `http://127.0.0.1:11434`.

## PostgreSQL

Copiare le variabili di `.env.example` in `.env`, impostando credenziali locali valide. Non inserire mai `.env` nel controllo versione.

Avvio del database:

```powershell
docker compose config --quiet
docker compose up -d
docker compose ps
```

PostgreSQL è pubblicato esclusivamente su `127.0.0.1:5433` e usa un volume Docker persistente.

## Formato dei documenti

I file TXT nella cartella `documents` devono iniziare con:

```text
Titolo: Nome descrittivo del documento
Categoria: categoria_del_contenuto

Ente: ...
Presidio: ...
Fonte ufficiale: https://...
Data di verifica: ...

Prima sezione informativa.

Seconda sezione informativa.
```

Le sezioni separate da una riga vuota diventano chunk distinti. I PDF vengono estratti per pagina e suddivisi in finestre di testo sovrapposte.

Non inserire dati personali di pazienti, documenti clinici reali, credenziali o contenuti aziendali riservati.

## Indicizzazione

Per indicizzare TXT e PDF locali:

```powershell
python indexing.py
```

Per indicizzare gli eventuali record della tabella PostgreSQL `documents`:

```powershell
python index_database.py
```

I due percorsi condividono la raccolta `presidi_sanitari_chunks` e rimuovono i chunk superati soltanto per la sorgente di propria competenza.

## Avvio dell'applicazione

```powershell
python -m uvicorn api:app --reload
```

Indirizzi locali:

- interfaccia: `http://127.0.0.1:8000/`;
- documentazione API: `http://127.0.0.1:8000/docs`;
- health check: `http://127.0.0.1:8000/health`.

La modalità `--reload` è destinata allo sviluppo.

## Modalità della chat

- `Documenti`: usa soltanto il corpus locale verificato;
- `Web`: usa i risultati del provider configurato;
- `Ibrida`: combina documenti locali e risultati web.

Per informazioni istituzionali la modalità consigliata è `Documenti`. Le modalità web non devono ricevere dati personali, sanitari o aziendali riservati.

Configurazione opzionale di Tavily:

```env
WEB_SEARCH_PROVIDER=tavily
TAVILY_API_KEY=tvly-inserisci_la_tua_chiave
```

## Test

Test rapidi, senza servizi reali:

```powershell
python -m pytest -q
```

Test d'integrazione con Ollama e indice Chroma:

```powershell
python -m pytest -q -m integration
```

Valutazione del recupero e della generazione:

```powershell
python -m tests.evaluate_retrieval
python -m tests.evaluate_generation
```

La suite rapida verifica API, stati, persistenza simulata, reindicizzazione, ricerca web e funzioni principali. La valutazione reale deve controllare anche che ogni affermazione sia sostenuta dai documenti e che il modello non confonda presidi differenti.

## Manutenzione delle fonti

- orari, telefoni e prenotazioni: revisione mensile;
- reparti, ambulatori e ubicazioni: revisione trimestrale;
- indirizzi e denominazioni dei presidi: revisione semestrale;
- revisione immediata quando una fonte istituzionale comunica una variazione.

La data di verifica nei documenti non sostituisce il controllo sulla pagina ufficiale.
