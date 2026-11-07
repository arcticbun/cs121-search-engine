---
title: "CS 121 Assignment 3 — Milestone 1: Index Construction"
subtitle: "Developer Track"
author: "Teddy Dong, Vathsan Sankaranarayanan"
date: "November 6, 2026"
geometry: margin=1in
fontsize: 11pt
---

# Index Analytics

| Metric | Value |
|:-------------------------------------------|----------------:|
| Number of indexed documents                | 55,393          |
| Number of unique tokens (stemmed)          | 1,066,436       |
| Total size of index on disk                | 630,246.2 KB    |

# Why the Index Is Larger Than a Basic Index

The index is about 615 MB (1 KB = 1,024 bytes) because each posting stores more
than a document ID and term frequency. We stored the extra fields now so that
search in Milestones 2 and 3 can read them from disk without rebuilding the index:

- **Token positions**, used for phrase and proximity search. This is the
  largest extra cost, since a term that occurs *n* times in a page adds *n*
  positions to that page's posting.
- **Precomputed tf-idf weights**, plus a weighted term frequency that boosts
  terms appearing in titles, headings, and bold text.
- **A bitmask of the important HTML tags** each term appeared in.

The postings file (`index.txt`, 596,000.7 KB) accounts for most of the total.
Most of the rest is a term-to-byte-offset lookup table (`lookup.json`, 25,237.1 KB).
It lets search seek straight to one term's postings instead of loading the
whole index into memory. Document metadata (`docs.json`, 9,008.4 KB) holds each
page's URL, title, length, and vector norm.
