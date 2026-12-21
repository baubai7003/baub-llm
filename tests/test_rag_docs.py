import importlib.util
import zipfile
from pathlib import Path

import pytest

import storage

PLUGIN_PATH = Path(__file__).resolve().parent.parent / "plugins" / "rag_docs.py"


@pytest.fixture()
def rag(isolated_storage):
    spec = importlib.util.spec_from_file_location("rag_docs_under_test", PLUGIN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._INDEX = None
    return module


def _docx(path: Path, paragraphs: list[str]) -> None:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = f'<?xml version="1.0"?><w:document xmlns:w="x"><w:body>{body}</w:body></w:document>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", xml)


def _pdf(path: Path, text: str) -> None:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, o in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref)
    path.write_bytes(out)


def test_empty_folder_explains_where_to_put_files(rag):
    out = rag.search_documents({"query": "contrat"})
    assert "Aucun document indexé" in out and str(storage.DOCUMENTS_DIR) in out


def test_search_ranks_relevant_document_and_cites_file(rag):
    docs = storage.DOCUMENTS_DIR
    docs.mkdir(exist_ok=True)
    (docs / "recettes.txt").write_text("La tarte aux pommes demande 200 g de farine et du beurre.", encoding="utf-8")
    (docs / "location.md").write_text(
        "# Contrat de location\n\nLe loyer mensuel est de 750 euros, charges comprises. Le dépôt de garantie vaut un mois.",
        encoding="utf-8",
    )
    out = rag.search_documents({"query": "quel est le loyer ?"})
    assert "location.md" in out
    assert "recettes.txt" not in out or out.index("location.md") < out.index("recettes.txt")
    assert "750 euros" in out and "DONNÉES" in out


def test_accents_and_plurals_are_normalized(rag):
    docs = storage.DOCUMENTS_DIR
    docs.mkdir(exist_ok=True)
    (docs / "compta.txt").write_text("Les factures impayées de l'été doivent être relancées.", encoding="utf-8")
    assert "compta.txt" in rag.search_documents({"query": "facture impayee ete"})


def test_docx_and_pdf_are_read(rag):
    pytest.importorskip("pypdf")
    docs = storage.DOCUMENTS_DIR
    docs.mkdir(exist_ok=True)
    _docx(docs / "note.docx", ["Réunion du lundi", "Budget voyage Lisbonne validé"])
    _pdf(docs / "manuel.pdf", "Procedure de sauvegarde quotidienne")
    assert "note.docx" in rag.search_documents({"query": "lisbonne"})
    out = rag.search_documents({"query": "sauvegarde"})
    assert "manuel.pdf" in out and "page 1" in out


def test_index_follows_file_changes(rag):
    docs = storage.DOCUMENTS_DIR
    docs.mkdir(exist_ok=True)
    f = docs / "a.txt"
    f.write_text("alpha bravo charlie", encoding="utf-8")
    assert "a.txt" in rag.search_documents({"query": "bravo"})
    f.write_text("delta echo foxtrot", encoding="utf-8")
    assert "Aucun passage" in rag.search_documents({"query": "bravo"})
    assert "a.txt" in rag.search_documents({"query": "echo"})
    f.unlink()
    assert "Aucun document" in rag.search_documents({"query": "echo"})


def test_unreadable_files_are_reported(rag):
    docs = storage.DOCUMENTS_DIR
    docs.mkdir(exist_ok=True)
    (docs / "bin.txt").write_bytes(b"\x00\x01\x02binaire")
    out = rag.list_documents({})
    assert "bin.txt" in out and "IGNORÉ" in out


def test_long_paragraph_is_split_without_infinite_loop(rag):
    chunks = rag._chunk("mot " * 2000)
    assert len(chunks) > 3 and all(len(c) <= rag.CHUNK_CHARS + 5 for c in chunks)


def test_index_is_persisted_and_reloaded(rag):
    docs = storage.DOCUMENTS_DIR
    docs.mkdir(exist_ok=True)
    (docs / "p.txt").write_text("persistance de l'index", encoding="utf-8")
    rag.search_documents({"query": "persistance"})
    assert (storage.DATA_DIR / "rag_index.json").exists()
    rag._INDEX = None
    assert "p.txt" in rag.search_documents({"query": "persistance"})
