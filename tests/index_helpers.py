"""Decode physical index files for semantic indexing assertions."""
from search_engine.storage import INDEX_FILE, LOOKUP_FILE, POSITIONS_FILE, POSTING, POSITION


def read_postings(index_dir, term):
    # Scan independently of the search engine's sparse lookup implementation.
    with (index_dir / LOOKUP_FILE).open() as f:
        entry = next(line.rstrip().split("\t") for line in f if line.split("\t", 1)[0] == term)
    _, offset, df, _ = entry
    rows = []
    with (index_dir / INDEX_FILE).open("rb") as f, (index_dir / POSITIONS_FILE).open("rb") as positions:
        f.seek(int(offset))
        for doc, tf, wtf, tags, score, pos_offset, count in POSTING.iter_unpack(f.read(int(df) * POSTING.size)):
            positions.seek(pos_offset)
            values = [str(p[0]) for p in POSITION.iter_unpack(positions.read(count * POSITION.size))]
            rows.append([str(doc), str(tf), str(wtf), str(tags), str(score), ";".join(values)])
    return int(df), rows
