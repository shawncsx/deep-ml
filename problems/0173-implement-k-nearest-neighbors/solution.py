import numpy as np

def k_nearest_neighbors(points, query_point, k):
    """
    Find k nearest neighbors to a query point
    
    Args:
        points: List of tuples representing points [(x1, y1), (x2, y2), ...]
        query_point: Tuple representing query point (x, y)
        k: Number of nearest neighbors to return
    
    Returns:
        List of k nearest neighbor points as tuples
        When distances are tied, points appearing earlier in the input list come first.
    """
    query_point = np.array(query_point)
    distance = []
    for _ in points:
       point = np.array(_) 
       d = np.linalg.norm(point - query_point)
       distance.append(d)
    nearest = [p for _, p in sorted(zip(distance, points), key=lambda x: x[0])[:k]]
    return nearest