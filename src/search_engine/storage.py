"""Version 2 disk format shared by indexing and retrieval.

Each fixed-size posting stores doc ID, raw TF, weighted TF, tag bits, TF-IDF,
position-file byte offset, and position count. Positions are little-endian
uint32 values in a separate file. The sorted TSV lexicon stores term, posting
offset, document frequency, and IDF. Only every 128th lexicon entry is retained
in RAM; lookups scan at most one block on disk.
"""
from bisect import bisect_right
from pathlib import Path
from struct import Struct

INDEX_FILE = "index.bin"
POSITIONS_FILE = "positions.bin"
LOOKUP_FILE = "lookup.tsv"
DOCS_FILE = "docs.json"
SOURCES_FILE = "sources.jsonl"
HITS_FILE = "hits.json"
NGRAM_INDEX_FILE = "ngrams.bin"
NGRAM_LOOKUP_FILE = "ngrams.tsv"
NGRAM_DOC_ID = Struct("<I")
FORMAT_FILE = "format.json"
FORMAT_VERSION = 2
POSTING = Struct("<IIfIfQI")
POSITION = Struct("<I")


class DiskLookup:
    """Sparse in-memory directory over a sorted, disk-resident vocabulary."""

    def __init__(self, path: Path):
        self.file = open(path, "rb")
        self.terms: list[str] = []
        self.offsets: list[int] = []
        self.count = 0
        offset = 0
        for line in self.file:
            if self.count % 128 == 0:
                self.terms.append(line.split(b"\t", 1)[0].decode("utf-8"))
                self.offsets.append(offset)
            self.count += 1
            offset += len(line)

    def get(self, term: str):
        block = bisect_right(self.terms, term) - 1
        if block < 0:
            return None
        self.file.seek(self.offsets[block])
        for _ in range(128):
            line = self.file.readline()
            if not line:
                return None
            word, offset, df, idf = line.decode("utf-8").rstrip("\n").split("\t")
            if word == term:
                return int(offset), int(df), float(idf)
            if word > term:
                return None
        return None

    def close(self):
        self.file.close()
