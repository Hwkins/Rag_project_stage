# Corpus [mock] per il collaudo

I documenti in `documents/demo` descrivono il Presidio Aurora e l’Ospedale
Borgonuovo, due strutture immaginarie. Orari, ubicazioni interne, procedure e
pagamenti sono inventati. Ogni blocco di testo porta il tag `[mock]`. Nessun
pagamento è eseguibile e nessuna sede è destinata alla navigazione reale.

Da PowerShell, con il virtual environment attivo, ferma il server in esecuzione
e avvia la demo così:

```powershell
$env:RAG_CORPUS = "mock"
python indexing.py
python -m uvicorn api:app --reload
```

In una nuova conversazione seleziona **Documentazione**. L’indice mock risiede
in `chroma_db/mock`. La modalità ibrida esclude il corpus mock e continua
a interrogare solo il web durante la demo.

Il file `documents/demo/servizi.json` associa i servizi ai blocchi TXT.
Le etichette sono in ordine di paragrafo, a partire dal primo dopo il titolo
e la categoria. Vengono usate solo dal verificatore, senza modificare
l'indice. Quando un blocco contiene una regola di esclusione per un servizio,
quel blocco deve avere anche l'etichetta del servizio a cui si applica.

Domande di prova:

- «All’Aurora quando apre la cassa ticket il mercoledì pomeriggio?»
- «Posso pagare in contanti al totem dell’Aurora?»
- «Come raggiungo la radiologia entrando dall’ingresso A dell’Aurora?»
- «Dove chiedo un rimborso ticket al Borgonuovo e in quali giorni?»
- «Quali documenti servono per ritirare una cartella clinica all’Aurora?»

Per tornare al corpus ufficiale, ferma il server, esegui
`Remove-Item Env:RAG_CORPUS` e riavvia l’app con lo stesso comando Uvicorn.
