from pathlib import Path
import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdf(file_path: str | Path) -> list[Document]:
    """Load a PDF file into one LangChain Document per non-empty page."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    documents: list[Document] = []
    with pymupdf.open(path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if not text:
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": path.name,
                        "page": page_num,
                    },
                )
            )
    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Document]:
    """Split Documents into overlapping chunks while preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


if __name__ == "__main__":
    sample_pdf = Path("data") / "PCCOE_IGC_2026_Official_Rulebook-1.pdf"

    pages = load_pdf(sample_pdf)
    print(f"Loaded {len(pages)} pages from {sample_pdf.name}")

    chunks = split_documents(pages)
    print(f"Created {len(chunks)} chunks\n")

    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        preview = chunk.page_content.replace("\n", " ")[:180]
        print(
            f"[Chunk {i}] source={meta['source']} | page={meta['page']} "
            f"| start={meta['start_index']} | len={len(chunk.page_content)}"
        )
        print(f"  {preview}...\n")
