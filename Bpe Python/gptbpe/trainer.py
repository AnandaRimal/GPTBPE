import heapq

from collections import Counter, defaultdict
from tqdm.auto import tqdm

from .core import (
    get_stats,
    merge,
    split_text,
    gpt2_pattern
)

# ==========================================
# 1. Count unique chunks
# ==========================================

def count_chunks(documents, pattern=gpt2_pattern):

    if isinstance(documents, str):

        documents = [documents]

    chunk_freq = Counter()

    for text in documents:

        text_chunks = split_text(text, pattern)

        chunk_freq.update(
            chunk.encode("utf-8")
            for chunk in text_chunks
        )

    return chunk_freq


# ==========================================
# 2. Train BPE tokenizer
# ==========================================

def train(
    documents,
    vocab_size=50257,
    pattern=gpt2_pattern,
    verbose=True
):

    if vocab_size < 257:

        raise ValueError("Vocabulary size must be at least 257")

    # Reserve 256 bytes and one special token

    num_merges = vocab_size - 257

    # ======================================
    # Count unique chunks and frequencies
    # ======================================

    chunk_freq = count_chunks(documents, pattern)

    tokens = [
        list(chunk)
        for chunk in chunk_freq
    ]

    weights = list(chunk_freq.values())

    del chunk_freq

    # ======================================
    # Initial pair frequencies
    # ======================================

    counts = Counter()

    pair_to_chunks = defaultdict(set)

    for j, chunk_ids in enumerate(tokens):

        stats = get_stats(chunk_ids)

        for pair, freq in stats.items():

            counts[pair] += freq * weights[j]

            pair_to_chunks[pair].add(j)

    # ======================================
    # Create priority queue
    # ======================================

    heap = [
        (-freq, pair)
        for pair, freq in counts.items()
    ]

    heapq.heapify(heap)

    merges = {}

    # ======================================
    # BPE training loop
    # ======================================

    for i in tqdm(
        range(num_merges),
        desc="Training BPE",
        disable=not verbose
    ):

        # Find the most frequent valid pair

        while heap:

            neg_freq, pair = heapq.heappop(heap)

            if counts.get(pair, 0) == -neg_freq:

                break

        else:

            break

        # Assign a new token ID

        idx = 256 + i

        # Find chunks containing the selected pair

        affected = list(pair_to_chunks[pair])

        changes = Counter()

        # Merge only affected chunks

        for j in affected:

            old_ids = tokens[j]

            new_ids = merge(old_ids, pair, idx)

            old_stats = get_stats(old_ids)

            new_stats = get_stats(new_ids)

            # Calculate pair frequency changes

            for p in old_stats.keys() | new_stats.keys():

                before = old_stats.get(p, 0)

                after = new_stats.get(p, 0)

                changes[p] += (
                    (after - before) * weights[j]
                )

                # Remove obsolete index entries

                if before and not after:

                    pair_to_chunks[p].remove(j)

                    if not pair_to_chunks[p]:

                        del pair_to_chunks[p]

                # Add newly formed pairs

                elif after and not before:

                    pair_to_chunks[p].add(j)

            tokens[j] = new_ids

        # ==================================
        # Update global pair frequencies
        # ==================================

        for p, delta in changes.items():

            if delta == 0:

                continue

            counts[p] += delta

            if counts[p] > 0:

                heapq.heappush(
                    heap,
                    (-counts[p], p)
                )

            else:

                del counts[p]

        # Save learned merge rule

        merges[pair] = idx

        # Remove excessive stale heap entries

        if len(heap) > 3 * len(counts) + 1000:

            heap = [
                (-freq, p)
                for p, freq in counts.items()
            ]

            heapq.heapify(heap)

    return merges