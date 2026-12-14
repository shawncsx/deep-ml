def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    
    # Helper function to calculate Euclidean distance between two points
    def euclidean_distance(p1, p2):
        return sum((a - b) ** 2 for a, b in zip(p1, p2)) ** 0.5

    # Initialize centroids
    centroids = [list(c) for c in initial_centroids]
    
    for _ in range(max_iterations):
        # Step 1: Assign points to the closest centroid
        clusters = [[] for _ in range(k)]
        for point in points:
            distances = [euclidean_distance(point, centroid) for centroid in centroids]
            closest_cluster_idx = distances.index(min(distances))
            clusters[closest_cluster_idx].append(point)
            
        # Step 2: Update centroids by calculating the mean of assigned points
        new_centroids = []
        for i in range(k):
            if len(clusters[i]) > 0:
                num_dims = len(points[0])
                # Calculate the mean for each dimension
                new_centroid = [
                    sum(point[d] for point in clusters[i]) / len(clusters[i]) 
                    for d in range(num_dims)
                ]
                new_centroids.append(new_centroid)
            else:
                # If a cluster is empty, retain its previous centroid
                new_centroids.append(centroids[i])
                
        # Step 3: Check for convergence (if centroids stop moving)
        converged = True
        for old_c, new_c in zip(centroids, new_centroids):
            if euclidean_distance(old_c, new_c) > 1e-9:
                converged = False
                break
                
        centroids = new_centroids
        
        if converged:
            break
            
    # Format the output by rounding each coordinate to 4 decimal places
    final_centroids = [tuple(round(val, 4) for val in c) for c in centroids]
    
    return final_centroids