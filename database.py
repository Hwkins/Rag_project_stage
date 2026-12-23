import os
from pathlib import Path

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from dotenv import load_dotenv


PROJECT_DIRECTORY = Path(__file__).resolve().parent

load_dotenv(PROJECT_DIRECTORY / ".env")


class DatabaseConfigurationError(RuntimeError):
    """La configurazione PostgreSQL richiesta non è disponibile."""


def get_connection():
    """Apre una connessione PostgreSQL usando la configurazione locale."""
    required_variables = (
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
    )
    missing_variables = [
        name for name in required_variables if not os.getenv(name)
    ]
    if missing_variables:
        raise DatabaseConfigurationError(
            "Configurazione PostgreSQL incompleta. Variabili mancanti: "
            + ", ".join(missing_variables)
        )

    return psycopg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=int(os.environ["POSTGRES_PORT"]),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        row_factory=dict_row,
        connect_timeout=5,
    )


def load_documents():
    """Legge i documenti originali dal database."""
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, title, content, updated_at
                FROM documents
                ORDER BY id
                """
            )

            return cursor.fetchall()


def initialize_chat_schema():
    """Crea le tabelle della chat senza modificare i documenti già presenti."""
    statements = [
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            title VARCHAR(200) NOT NULL DEFAULT 'Nuova conversazione',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            archived_at TIMESTAMPTZ
        )
        """,
        """
        ALTER TABLE conversations
        ADD COLUMN IF NOT EXISTS archived_at TIMESTAMPTZ
        """,
        """
        ALTER TABLE conversations
        ADD COLUMN IF NOT EXISTS workflow_state JSONB NOT NULL DEFAULT '{}'::JSONB
        """,
        """
        CREATE TABLE IF NOT EXISTS messages (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            conversation_id BIGINT NOT NULL
                REFERENCES conversations(id) ON DELETE CASCADE,
            role VARCHAR(20) NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            status VARCHAR(30) CHECK (
                status IS NULL OR status IN (
                    'answered', 'missing_information', 'not_relevant'
                )
            ),
            is_relevant BOOLEAN,
            best_distance DOUBLE PRECISION,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS message_sources (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            message_id BIGINT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
            label TEXT NOT NULL,
            position INTEGER NOT NULL,
            UNIQUE (message_id, position)
        )
        """,
        """
        ALTER TABLE message_sources
        ADD COLUMN IF NOT EXISTS url TEXT
        """,
        """
        ALTER TABLE message_sources
        ADD COLUMN IF NOT EXISTS source_type VARCHAR(20) NOT NULL DEFAULT 'document'
        """,
        """
        CREATE INDEX IF NOT EXISTS messages_conversation_id_idx
        ON messages (conversation_id, id)
        """,
    ]

    with get_connection() as connection:
        with connection.cursor() as cursor:
            for statement in statements:
                cursor.execute(statement)


def create_conversation(title="Nuova conversazione"):
    """Crea una conversazione e restituisce il record appena inserito."""
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO conversations (title)
                VALUES (%s)
                RETURNING id, title, created_at, updated_at
                """,
                (title,),
            )
            return cursor.fetchone()


def list_conversations():
    """Elenca le conversazioni più recenti con il numero di messaggi."""
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    conversation.id,
                    conversation.title,
                    conversation.created_at,
                    conversation.updated_at,
                    COUNT(message.id) AS message_count
                FROM conversations AS conversation
                LEFT JOIN messages AS message
                    ON message.conversation_id = conversation.id
                WHERE conversation.archived_at IS NULL
                GROUP BY conversation.id
                ORDER BY conversation.updated_at DESC, conversation.id DESC
                """
            )
            return cursor.fetchall()


def get_conversation(conversation_id):
    """Restituisce una conversazione oppure ``None`` se non esiste."""
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, title, created_at, updated_at, workflow_state
                FROM conversations
                WHERE id = %s
                    AND archived_at IS NULL
                """,
                (conversation_id,),
            )
            return cursor.fetchone()

def archive_conversation(conversation_id):
    """Archivia una conversazione attiva senza eliminarne i dati."""
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                UPDATE conversations
                SET
                    archived_at = NOW(),
                    updated_at = NOW()
                WHERE id = %s
                  AND archived_at IS NULL
                RETURNING id
                """,
                (conversation_id,),
            )
            return cursor.fetchone() is not None

def get_conversation_messages(conversation_id):
    """Carica i messaggi e le relative fonti nell'ordine di inserimento."""
    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    message.id,
                    message.conversation_id,
                    message.role,
                    message.content,
                    message.status,
                    message.is_relevant,
                    message.best_distance,
                    message.created_at,
                    COALESCE(
                        JSONB_AGG(
                            JSONB_BUILD_OBJECT(
                                'label', source.label,
                                'url', source.url,
                                'type', source.source_type
                            )
                            ORDER BY source.position
                        ) FILTER (WHERE source.id IS NOT NULL),
                        '[]'::JSONB
                    ) AS sources
                FROM messages AS message
                LEFT JOIN message_sources AS source
                    ON source.message_id = message.id
                WHERE message.conversation_id = %s
                GROUP BY message.id
                ORDER BY message.id
                """,
                (conversation_id,),
            )
            return cursor.fetchall()


def save_chat_exchange(
    conversation_id,
    question,
    rag_result,
    workflow_state=None,
):
    """Salva domanda, risposta e fonti nella stessa transazione."""
    distances = rag_result.get("distances") or []
    best_distance = min(distances) if distances else None
    sources = []

    for source in rag_result["sources"]:
        if isinstance(source, str):
            sources.append({
                "label": source,
                "url": None,
                "type": "document",
            })
        else:
            sources.append({
                "label": source["label"],
                "url": source.get("url"),
                "type": source.get("type", "document"),
            })

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO messages (conversation_id, role, content)
                VALUES (%s, 'user', %s)
                RETURNING id, conversation_id, role, content, status,
                          is_relevant, best_distance, created_at
                """,
                (conversation_id, question),
            )
            user_message = cursor.fetchone()
            user_message["sources"] = []

            cursor.execute(
                """
                INSERT INTO messages (
                    conversation_id, role, content, status,
                    is_relevant, best_distance
                )
                VALUES (%s, 'assistant', %s, %s, %s, %s)
                RETURNING id, conversation_id, role, content, status,
                          is_relevant, best_distance, created_at
                """,
                (
                    conversation_id,
                    rag_result["answer"],
                    rag_result["status"],
                    rag_result["is_relevant"],
                    best_distance,
                ),
            )
            assistant_message = cursor.fetchone()
            assistant_message["sources"] = sources

            for position, source in enumerate(sources, start=1):
                cursor.execute(
                    """
                    INSERT INTO message_sources (
                        message_id, label, url, source_type, position
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        assistant_message["id"],
                        source["label"],
                        source["url"],
                        source["type"],
                        position,
                    ),
                )

            cursor.execute(
                """
                UPDATE conversations
                SET
                    title = CASE
                        WHEN title = 'Nuova conversazione'
                        THEN LEFT(%s, 200)
                        ELSE title
                    END,
                    updated_at = NOW(),
                    workflow_state = COALESCE(%s, workflow_state)
                WHERE id = %s
                """,
                (
                    question,
                    Jsonb(workflow_state)
                    if workflow_state is not None
                    else None,
                    conversation_id,
                ),
            )

    return user_message, assistant_message


