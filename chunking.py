import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

MAX_CHARS = 1100
OVERLAP = 150
MIN_CHARS = 80              
BOILERPLATE_MAX_LEN = 800   

BOILERPLATE = re.compile(
    r"equal opportunity|equal employment|does not discriminate|without regard to|"
    r"affirmative action|protected veteran|arrest and conviction|reasonable accommodation|"
    r"accessibility of our website|e-verify",
    re.I,
)


def strip_boilerplate(description, max_len=BOILERPLATE_MAX_LEN):
    """Remove short paragraphs that are boilerplate
    """
    paragraphs = description.split("\n")
    kept = [p for p in paragraphs if not (len(p) <= max_len and BOILERPLATE.search(p))]
    text = "\n".join(kept)
    return re.sub(r"\n{3,}", "\n\n", text).strip()  


def chunk_text(text, max_chars=MAX_CHARS, overlap=OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
    )

    chunks = (c.strip() for c in splitter.split_text(text))
    return [c for c in chunks if c]


def build_chunk_texts(title, description, min_chars=MIN_CHARS, **kwargs):
    chunks = chunk_text(strip_boilerplate(description), **kwargs)
    return [f"{title}\n{chunk}" for chunk in chunks if len(chunk) >= min_chars]