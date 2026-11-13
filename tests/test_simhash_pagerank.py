import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.pagerank import pagerank, scale_ranks  # noqa: E402
from search_engine.simhash import NearDuplicateIndex, compute_simhash_64, hamming_distance  # noqa: E402


def test_simhash_similar_vs_different():
    base = [f"word{i}" for i in range(300)]
    similar = base[:-2] + ["changed", "words"]
    different = [f"other{i}" for i in range(300)]
    a, b, c = (compute_simhash_64(w) for w in (base, similar, different))
    assert hamming_distance(a, b) <= 3
    assert hamming_distance(a, c) > 10
    assert compute_simhash_64([]) == 0


def test_near_duplicate_index_finds_every_close_fingerprint():
    # Pigeonhole banding must never miss a fingerprint within max_distance bits.
    rng = random.Random(0)
    idx = NearDuplicateIndex(max_distance=3)
    stored = []
    for doc_id in range(200):
        fp = rng.getrandbits(64)
        idx.add(fp, doc_id)
        stored.append(fp)
    for doc_id, fp in enumerate(stored):
        flipped = fp
        for bit in rng.sample(range(64), 3):
            flipped ^= 1 << bit
        assert idx.find(flipped) == doc_id
    assert idx.find(stored[0] ^ 0b1111) in (None,)   # 4 bits away: not a near-dup of doc 0


def test_pagerank_hub_ranks_highest():
    # Pages 1, 2, 3 all link to page 0; page 0 links to 1; page 4 links nowhere.
    out_links = [[1], [0], [0], [0], []]
    ranks, iterations = pagerank(out_links)
    assert abs(sum(ranks) - 1.0) < 1e-6
    assert max(range(5), key=ranks.__getitem__) == 0
    assert iterations > 1
    scaled = scale_ranks(ranks)
    assert max(scaled) == 1.0 and all(0 <= s <= 1 for s in scaled)
