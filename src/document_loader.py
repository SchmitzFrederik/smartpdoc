"""
document_loader.py
Lädt PDF-Dokumente und teilt sie in durchsuchbare Textabschnitte (Chunks) auf.
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os


def load_pdf(file_path: str):
    """
    Lädt ein einzelnes PDF und gibt die rohen Seiten zurück.
    
    Args:
        file_path: Pfad zur PDF-Datei
    
    Returns:
        Liste von Document-Objekten (eine pro Seite)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Datei nicht gefunden: {file_path}")
    
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    return pages


def split_into_chunks(documents, chunk_size: int = 500, chunk_overlap: int = 50):
    """
    Teilt geladene Dokumente in kleinere Textabschnitte auf.
    
    Args:
        documents: Liste von Document-Objekten (von load_pdf)
        chunk_size: Maximale Zeichenanzahl pro Chunk
        chunk_overlap: Überlappung zwischen Chunks (verhindert Kontextverlust)
    
    Returns:
        Liste von aufgeteilten Document-Chunks
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(documents)
    return chunks


def load_and_split_pdf(file_path: str, chunk_size: int = 500, chunk_overlap: int = 50):
    """
    Kombiniert beide Schritte: Laden + Aufteilen in einem Aufruf.
    Das ist die Funktion, die wir später in app.py nutzen werden.
    
    Args:
        file_path: Pfad zur PDF-Datei
        chunk_size: Maximale Zeichenanzahl pro Chunk
        chunk_overlap: Überlappung zwischen Chunks
    
    Returns:
        Liste von Text-Chunks, bereit für die Vektordatenbank
    """
    pages = load_pdf(file_path)
    chunks = split_into_chunks(pages, chunk_size, chunk_overlap)
    return chunks


# Testbereich – läuft nur, wenn diese Datei direkt ausgeführt wird
if __name__ == "__main__":
    test_file = "sample_docs/test.pdf"
    
    try:
        chunks = load_and_split_pdf(test_file)
        print(f"✅ Erfolgreich geladen: {len(chunks)} Chunks erstellt")
        print(f"\nBeispiel (erster Chunk):\n{chunks[0].page_content[:200]}...")
    except FileNotFoundError as e:
        print(f"❌ Fehler: {e}")
        print("Lege eine Test-PDF unter 'sample_docs/test.pdf' ab.")
