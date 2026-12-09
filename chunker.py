import re
from loader import load_md_directory

def chunk_text_fast(
    text: str,
    target_size: int = 1000,
    overlap: int = 150,
    min_chunk_size: int = 150,
) -> list[str]:
    if not text or not text.strip():
        return []

    # Split into blocks by blank lines (keeps paragraphs and # headers together)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]

    chunks: list[str] = []
    current = ""

    for block in blocks:
        # If a single block is already larger than target_size, split it cleanly
        if len(block) > target_size:
            if current:
                chunks.append(current)
                current = ""

            start = 0
            while start < len(block):
                end = min(start + target_size, len(block))
                # Try to break at a sentence end or space near the target boundary
                if end < len(block):
                    break_pos = max(
                        block.rfind(". ", start + min_chunk_size, end + 1),
                        block.rfind("! ", start + min_chunk_size, end + 1),
                        block.rfind("? ", start + min_chunk_size, end + 1),
                        block.rfind("\n", start + min_chunk_size, end + 1),
                        block.rfind(" ", start + min_chunk_size, end + 1),
                    )
                    if break_pos != -1:
                        end = break_pos + 1

                piece = block[start:end].strip()
                if piece:
                    chunks.append(piece)

                if end >= len(block):
                    break
                start = max(end - overlap, start + 1)
                # Move forward to a word boundary so the overlap never starts mid-word
                space = block.find(" ", start - 1, end)
                if space != -1:
                    start = space + 1
            continue

        # Normal block: add to current chunk if it fits within target_size
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= target_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # Carry trailing context from the previous chunk as overlap
            tail = current[-overlap:].strip() if (current and overlap > 0) else ""
            # Snap tail forward to the next word boundary so words aren't sliced in half
            if tail and " " in tail:
                tail = tail.split(" ", 1)[1].strip()
            current = f"{tail}\n\n{block}".strip() if tail else block

    if current:
        # Merge tiny trailing fragments into the last chunk if it stays reasonable
        if chunks and len(current) < min_chunk_size and len(chunks[-1]) + len(current) + 2 <= int(target_size * 1.25):
            chunks[-1] = f"{chunks[-1]}\n\n{current}"
        else:
            chunks.append(current)

    return chunks

def split_sections(text: str) -> list[tuple[str, str]]:
    """Return (heading path, body) pairs, e.g. ("Leave Policy > Sick Leave", "...")."""
    sections, path, body = [], {}, []

    def flush():
        content = "\n".join(body).strip()
        if content:
            sections.append((" > ".join(path[k] for k in sorted(path)), content))
        body.clear()

    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.*)", line)
        if match:
            flush()
            level = len(match.group(1))
            path = {k: v for k, v in path.items() if k < level}
            path[level] = match.group(2).strip()
        else:
            body.append(line)
    flush()
    return sections

def build_chunks(documents: list[dict], target_size: int = 1000, overlap: int = 150) -> list[dict]:
    chunks = []
    for doc_idx, doc in enumerate(documents):
        pieces = []
        for heading, body in split_sections(doc["content"]):
            # "Business Travel Policy > 4. Accommodation" -> section "4"
            match = re.match(r"(\d+)\.", heading.split(" > ")[-1])
            section = match.group(1) if match else ""
            for piece in chunk_text_fast(body, target_size=target_size, overlap=overlap):
                text = f"{heading}\n\n{piece}" if heading else piece
                pieces.append((section, text))

        for chunk_idx, (section, chunk_text) in enumerate(pieces):
            chunks.append({
                "chunk_id": f"{doc_idx}_{chunk_idx}",
                "source": doc["source"],
                "filename": doc["filename"],
                "doc_id": doc["filename"].removesuffix(".md"),
                "section": section,
                "text": chunk_text,
            })
    return chunks

# Usage:

if __name__ == "__main__":
    documents = load_md_directory("./policies")
    chunks = build_chunks(documents, target_size=1000, overlap=150)

    lengths = [len(c["text"]) for c in chunks]
    print(f"Docs: {len(documents)} | Chunks: {len(chunks)}")
    if lengths:
        print(f"Lengths -> min: {min(lengths)}, avg: {sum(lengths)//len(lengths)}, max: {max(lengths)}")
        print("\nSample chunk 0:\n", chunks[0]["text"][:400])