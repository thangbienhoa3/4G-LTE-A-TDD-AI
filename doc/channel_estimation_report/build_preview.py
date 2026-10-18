"""Expand this modular report for the single-file Codex LaTeX editor.

The master continues to use IEEEtran/BibTeX; this preview uses numbered,
IEEE-style entries formatted from the same bibliography fields.
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def braced(text, start):
    assert text[start] == "{"
    depth = 1
    end = start + 1
    while depth:
        if end >= len(text):
            raise ValueError("Unbalanced bibliography braces")
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
        end += 1
    return text[start + 1:end - 1], end


def bibliography():
    raw = (ROOT / "references.bib").read_text(encoding="utf-8")
    entries = {}
    for match in re.finditer(r"@\w+\{([^,]+),", raw):
        body, _ = braced(raw, match.start() + match.group().index("{"))
        fields = {}
        cursor = body.index(",") + 1
        while cursor < len(body):
            field = re.search(r"(\w+)\s*=\s*", body[cursor:])
            if not field:
                break
            name = field.group(1)
            cursor += field.end()
            if body[cursor] == "{":
                value, cursor = braced(body, cursor)
            else:
                end = body.find(",", cursor)
                if end < 0:
                    end = len(body)
                value, cursor = body[cursor:end].strip(), end
            fields[name] = value
        entries[match.group(1)] = fields
    return entries


def expand(text):
    return re.sub(r"\\input\{([^}]+)\}",
                  lambda m: expand((ROOT / (m[1] + ".tex")).read_text(encoding="utf-8")),
                  text)


def main():
    text = expand((ROOT / "main.tex").read_text(encoding="utf-8"))
    entries = bibliography()
    keys = list(dict.fromkeys(key for group in re.findall(r"\\cite(?:\[[^\]]*\])*\{([^}]+)\}", text)
                              for key in group.split(",")))
    missing = set(keys) - entries.keys()
    if missing:
        raise ValueError(f"Missing citations: {missing}")
    labels = re.findall(r"\\label\{([^}]+)\}", text)
    refs = re.findall(r"\\ref\{([^}]+)\}", text)
    assert len(labels) == len(set(labels)), "Duplicate labels"
    assert not (set(refs) - set(labels)), "Missing reference labels"
    items = []
    for key in keys:
        f = entries[key]
        author = f["author"].replace("{", "").replace("}", "")
        author = author.replace("Hao Ye and Geoffrey Ye Li and Biing-Hwang Fred Juang",
                                "H. Ye, G. Y. Li, and B.-H. F. Juang")
        author = author.replace("Geoffrey Hinton and Oriol Vinyals and Jeff Dean",
                                "G. Hinton, O. Vinyals, and J. Dean")
        sentence = author + ', ``' + f["title"] + ",'' "
        if "journal" in f:
            sentence += (r"\emph{" + f["journal"] + "}, vol. " + f["volume"]
                         + ", no. " + f["number"] + ", pp. " + f["pages"] + ", " + f["year"])
        elif "booktitle" in f:
            sentence += "in " + f["booktitle"] + ", " + f["year"]
            if "pages" in f:
                sentence += ", pp. " + f["pages"]
        elif "publisher" in f:
            sentence += f["publisher"] + ", " + f["year"]
        elif "institution" in f:
            sentence += f["institution"] + ", " + f["number"] + ", " + f["year"]
        else:
            sentence += f.get("howpublished", "")
            if "year" in f:
                sentence += ", " + f["year"]
        sentence += ". "
        if "note" in f:
            sentence += f["note"] + ". "
        if "doi" in f:
            sentence += "doi: " + f["doi"] + ". "
        sentence += r"[Online]. Available: \url{" + f["url"] + "}."
        items.append(r"\bibitem{" + key + "} " + sentence)
    embedded = "\n".join([r"\begin{thebibliography}{99}", *items, r"\end{thebibliography}"])
    text = text.replace(r"\bibliographystyle{IEEEtran}", "")
    text = text.replace(r"\bibliography{references}", embedded)
    # Ignore comments and escaped brace characters when checking source balance.
    clean = re.sub(r"(?<!\\)%[^\n]*", "", text)
    clean = re.sub(r"\\[{}]", "", clean)
    depth = 0
    for char in clean:
        depth += (char == "{") - (char == "}")
        assert depth >= 0, "Unexpected closing brace"
    assert depth == 0, "Unbalanced source braces"
    (ROOT / "preview.tex").write_text(text, encoding="utf-8")
    print(f"Preview built; {len(keys)} citations, {len(labels)} labels, {len(refs)} references checked.")


if __name__ == "__main__":
    main()
