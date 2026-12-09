from pathlib import Path
import re

def clean_markdown(text: str) -> str:
    # 1. Remove YAML frontmatter (--- ... --- at the top of the file)
    text = re.sub(r'^---\s*\n.*?\n---\s*\n', '', text, flags=re.DOTALL)
    # Drop the repeated disclaimer line
    text = re.sub(r'^.*FICTIONAL DOCUMENT.*$', '', text, flags=re.MULTILINE)
    # 2. Remove HTML comments and tags (a tag starts with a letter, so "< 5 days" is safe)
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    text = re.sub(r'</?[A-Za-z][^<>]*>', '', text)
    # 3. Remove images ![alt](url) -> keep nothing or alt text
    text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', '', text)
    # 4. Convert links [text](url) -> keep only 'text'
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    # 5. Remove fenced code block markers (```python ... ```) while keeping code, or strip entire block
    text = re.sub(r'```[\w]*\n', '', text)
    text = text.replace('```', '')
    # 6. Remove only formatting markers. Keep headings, underscores, # and >
    text = re.sub(r'~~|`', '', text)
    text = re.sub(r'^>[ \t]?', '', text, flags=re.MULTILINE)  # blockquote marker
    # 7. Collapse excessive newlines and whitespace
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    return text

def load_md_directory(directory_path: str) -> list[dict]:
    docs = []
    # rglob("*.md") searches the folder and all nested subdirectories
    for file_path in sorted(Path(directory_path).rglob("*.md")):
        raw_text = file_path.read_text(encoding="utf-8")
        cleaned_text = clean_markdown(raw_text)
        
        if cleaned_text:  # Skip empty files
            docs.append({
                "source": str(file_path),
                "filename": file_path.name,
                "content": cleaned_text
            })
    return docs

if __name__ == "__main__":
    documents = load_md_directory("./policies")
    print(f"Loaded {len(documents)} files.")