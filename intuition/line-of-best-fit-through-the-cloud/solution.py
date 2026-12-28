def best_slope(xs, ys):
    return sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
