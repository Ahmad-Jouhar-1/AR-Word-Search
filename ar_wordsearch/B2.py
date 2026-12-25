"""Free-path word search (B2)."""


def build_trie(words):
    trie = {}
    for word in words:
        if not word:
            continue
        node = trie
        for letter in word:
            node = node.setdefault(letter, {})
        node["_word"] = word
    return trie


def search_free_path(candidates, words, cell_map, max_mismatches=2, max_score_gap=0.07):
    matches = {word: [] for word in words}
    allowed = {}
    # 1. Prepare allowed candidates
    for pos, entries in candidates.items():
        allowed[pos] = []
        for rank, entry in enumerate(entries, 1):
            gap = entries[0]["score"] - entry["score"]
            if gap <= max_score_gap:
                allowed[pos].append({
                    "letter": entry["letter"],
                    "predicted": entries[0]["letter"],
                    "rank": rank,
                    "score": entry["score"],
                    "score_gap": gap,
                    "mismatch": int(rank > 1)
                })
    # 2. Search using Trie + Backtracking
    def search(target_words, limit):
        trie = build_trie(target_words)
        path = []
        visited = set()
        corrections = []
        def dfs(pos, node):
            for entry in allowed.get(pos, []):
                letter = entry["letter"]
                child = node.get(letter)
                # Prefix pruning
                if child is None:
                    continue
                # Limit candidate substitutions
                if len(corrections) + entry["mismatch"] > limit:
                    continue
                # Visit current cell
                path.append(pos)
                visited.add(pos)
                if entry["mismatch"]:
                    corrections.append({ "position": pos, **entry })
                # Check if a complete word was found
                word = child.get("_word")
                if word is not None:
                    matches[word].append({
                        "word": word,
                        "start": path[0],
                        "end": path[-1],
                        "direction": None,
                        "path": path.copy(),
                        "mismatches": len(corrections),
                        "corrections": corrections.copy(),
                        "match_type":
                            "Tolerant" if corrections else "Exact",
                        "display_status":
                            "Found with Doubt" if corrections else "Found"
                    })
                # Continue only when Trie contains more letters
                if len(child) > int(word is not None):
                    for neighbor in cell_map[pos]["neighbors"]:
                        if neighbor not in visited:
                            dfs(neighbor, child)
                # Backtracking
                if entry["mismatch"]:
                    corrections.pop()
                visited.remove(pos)
                path.pop()
        # Start from every cell
        for pos in cell_map:
            dfs(pos, trie)
    # 3. Exact search
    search(words, 0)
    # 4. Tolerant search for missing words only
    missing = [
        word for word in words
        if not matches[word]
    ]
    if max_mismatches > 0 and missing:
        search(missing, max_mismatches)
    # 5. Format results and remove duplicates
    results = {}
    for word, found in matches.items():
        found.sort( key=lambda m: ( m["mismatches"], sum(c["score_gap"] for c in m["corrections"]) ) )
        unique = {}
        for match in found:
            path = tuple(match["path"])
            if word == word[::-1]:
                key = min(path, path[::-1])
            else:
                key = path
            unique.setdefault(key, match)
        found = list(unique.values())
        results[word] = {
            "status": "Found" if found else "Not Found",
            "count": len(found),
            "matches": found,
            "display_status": (
                found[0]["display_status"]
                if found else "Not Found"
            )
        }
    return results
