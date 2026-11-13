---
title: "CS 121 Assignment 3 — Milestone 2: Search and Retrieval"
subtitle: "Developer Track"
author: "Teddy Dong, Vathsan Sankaranarayanan"
date: "November 12, 2026"
geometry: margin=1in
fontsize: 11pt
header-includes:
  - \usepackage{xurl}
---

# Top 5 URLs per Query

Results from our console search interface (`scripts/search_cli.py`) over
the full developer corpus. Query times exclude the one-time index load (0.45 s).

**1. cristina lopes** (5.1 ms)

1. <https://www.informatics.uci.edu/explore/faculty-profiles/cristina-lopes/>
2. <https://www.informatics.uci.edu/explore/facts-figures/>
3. <https://www.ics.uci.edu/community/news/view_news.php?id=1207>
4. <https://www.informatics.uci.edu/impact/community-engagement/>
5. <https://www.informatics.uci.edu/lopes-honored-with-2017-aito-test-of-time-award/>

**2. machine learning** (21.6 ms)

1. <https://cbcl.ics.uci.edu/doku.php/start?rev=1485305125>
2. <http://archive.ics.uci.edu/ml/contact.html>
3. <https://cml.ics.uci.edu/?page=events&subPage=mlrg>
4. <http://archive.ics.uci.edu/ml/machine-learning-databases/page-blocks/>
5. <http://archive.ics.uci.edu/ml/machine-learning-databases/meta-data/>

**3. ACM** (8.4 ms)

1. <https://isg.ics.uci.edu/news/prof-chen-li-became-an-acm-distinguished-member/>
2. <https://ngs.ics.uci.edu/professionalsocial/recognitions/>
3. <https://ngs.ics.uci.edu/professionalsocial/services/>
4. <https://www.ics.uci.edu/~tujohnso/acm-fall-2016.html>
5. <https://ngs.ics.uci.edu/professionalsocial/interviews/>

**4. master of software engineering** (32.0 ms)

1. <https://www.informatics.uci.edu/grad/mswe/>
2. <https://www.informatics.uci.edu/grad/mhcid/>
3. <https://www.ics.uci.edu/grad/degrees/index>
4. <https://www.informatics.uci.edu/very-top-footer-menu-items/site-map/>
5. <https://mswe.ics.uci.edu/program/>

\newpage

# Search Interface

![Console search interface running the four required queries.](ms2_screenshot.png){ width=62% }

# How Retrieval Works

- **Boolean AND.** Each query is tokenized and Porter-stemmed the same way as
  the pages. A result must contain every query term. Search starts from the
  rarest term's postings and keeps only pages that contain every other term.
- **Reads from disk.** Only a term-to-byte-offset lookup table and page
  metadata are kept in memory. Each term's postings are read with a single
  `seek()` into the index file.
- **Ranking.** Matches are scored by cosine similarity of tf-idf vectors.
  Terms in titles, headings, and bold text, and words in links pointing at a
  page, have extra weight. The top 100 then get bonuses for the query
  appearing as an exact phrase, for its words appearing close together, and
  for PageRank.
- **Duplicates and error pages removed.** Exact and near-duplicate pages
  (SimHash) and "soft 404" error pages (pages that only say the requested
  page doesn't exist) are not indexed, so they don't crowd out real results.
  40,846 of 55,393 pages are indexed.
