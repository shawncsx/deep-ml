def merge_once(tokens):
    # tokens: a list of symbols, like ["h", "u", "g", "_", "p", "u", "g"]
    # glue ONE kind of neighbour pair into a new symbol, everywhere it fits
    # return the new list of symbols
    pairs = []
    for i in range(len(tokens) - 1):
        pair = (tokens[i], tokens[i + 1])
        if pair not in pairs:
            pairs.append(pair)

    best_pair = None
    best_count = 0
    for pair in pairs:
        count = 0
        j = 0
        while j < len(tokens) - 1:
            if (tokens[j], tokens[j + 1]) == pair:
                count += 1
                j += 2
            else:
                j += 1
        if count > best_count:
            best_pair = pair
            best_count = count

    if best_pair is None:
        return list(tokens)

    merged_symbol = best_pair[0] + best_pair[1]
    result = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == best_pair:
            result.append(merged_symbol)
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return result
