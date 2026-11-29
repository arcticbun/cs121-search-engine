"""Build sorted 2-gram and 3-gram postings with bounded runs on disk."""
import heapq
from contextlib import ExitStack
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

from .config import MAX_PARTIAL_POSTINGS
from .storage import NGRAM_DOC_ID, NGRAM_INDEX_FILE, NGRAM_LOOKUP_FILE

MERGE_FAN_IN = 32


def _grams(terms):
    previous = pair = None
    for term in terms:
        if pair is not None:
            yield pair + " " + term
        if previous is not None:
            pair = previous + " " + term
            yield pair
        previous = term


def _rows(file):
    for row in file:
        gram, doc_ids = row.split("\t", 1)
        yield gram, doc_ids


def _merge_rows(paths):
    # Runs are in corpus order. Stable merging preserves document order.
    with ExitStack() as files:
        readers = [files.enter_context(path.open(encoding="utf-8")) for path in paths]
        yield from heapq.merge(*(_rows(reader) for reader in readers), key=itemgetter(0))


def _flush(run_dir, runs, postings):
    path = run_dir / f"run_{len(runs)}.tsv"
    with path.open("w", encoding="utf-8") as out:
        for gram in sorted(postings):
            out.write(f"{gram}\t{','.join(map(str, postings[gram]))}\n")
    runs.append(path)
    postings.clear()


def _write_index(index_dir, rows):
    with (index_dir / NGRAM_INDEX_FILE).open("wb") as postings, \
         (index_dir / NGRAM_LOOKUP_FILE).open("w", encoding="utf-8") as lookup:
        offset = 0
        for gram, group in groupby(rows, key=itemgetter(0)):
            df = 0
            previous = -1
            for _, doc_ids in group:
                for doc_id in map(int, doc_ids.split(",")):
                    # A page can straddle runs, so drop repeated IDs here too.
                    if doc_id != previous:
                        postings.write(NGRAM_DOC_ID.pack(doc_id))
                        previous = doc_id
                        df += 1
            # Reuse the disk lookup format. Phrase matches don't use IDF.
            lookup.write(f"{gram}\t{offset}\t{df}\t0\n")
            offset += df * NGRAM_DOC_ID.size


def build_ngram_index(documents, index_dir, partial_dir):
    """Index a stream of (doc_id, stem iterator) pairs in document order."""
    with TemporaryDirectory(dir=partial_dir) as work_dir:
        run_dir = Path(work_dir)
        runs = []
        postings = {}
        count = 0
        for doc_id, terms in documents:
            for gram in _grams(terms):
                doc_ids = postings.setdefault(gram, [])
                if doc_ids and doc_ids[-1] == doc_id:
                    continue
                doc_ids.append(doc_id)
                count += 1
                if count >= MAX_PARTIAL_POSTINGS:
                    _flush(run_dir, runs, postings)
                    count = 0
        if postings:
            _flush(run_dir, runs, postings)

        print(f"  merging {len(runs)} n-gram partials")
        generation = 0
        while len(runs) > MERGE_FAN_IN:
            merged = []
            for start in range(0, len(runs), MERGE_FAN_IN):
                batch = runs[start:start + MERGE_FAN_IN]
                path = run_dir / f"merge_{generation}_{start}.tsv"
                with path.open("w", encoding="utf-8") as out:
                    for gram, doc_ids in _merge_rows(batch):
                        out.write(f"{gram}\t{doc_ids}")
                merged.append(path)
                for part in batch:
                    part.unlink()
            runs = merged
            generation += 1
        _write_index(index_dir, _merge_rows(runs))
